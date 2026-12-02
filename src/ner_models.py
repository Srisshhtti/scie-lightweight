"""NER models. All share one interface:

    model.fit(train_records)                 -> self
    model.predict(list_of_token_lists)       -> per sentence [(start, end, type, confidence)]

A/B/D classify candidate spans (with a NOT-ENTITY class) and decode greedily
(highest confidence first, no overlapping spans). C is a token-level BIO CRF.
"""
from __future__ import annotations

import random
from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from .config import NEG_PER_POS, NOT_ENTITY, SEED
from .features import (EmbeddingEncoder, SpanFeaturizer, crf_sentence_features,
                       generate_candidates, span_context_text)


def greedy_decode(scored: list[tuple[int, int, str, float]]) -> list[tuple[int, int, str, float]]:
    """Keep the most confident non-overlapping spans."""
    kept = []
    for s, e, lab, conf in sorted(scored, key=lambda x: (-x[3], x[0], x[1])):
        if all(e <= ks or s >= ke for ks, ke, _, _ in kept):
            kept.append((s, e, lab, conf))
    return sorted(kept)


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    ez = np.exp(z)
    return ez / ez.sum(axis=1, keepdims=True)


class SpanNER:
    """Candidate-span classifier. kind in {"tfidf_lr", "tfidf_svm", "emb_lr"}."""

    def __init__(self, kind: str = "tfidf_lr", use_noun_chunks: bool = True,
                 neg_per_pos: int = NEG_PER_POS, C: float = 1.0, encoder: EmbeddingEncoder | None = None):
        if kind not in ("tfidf_lr", "tfidf_svm", "emb_lr"):
            raise ValueError(kind)
        self.kind = kind
        self.name = {"tfidf_lr": "A_tfidf_lr", "tfidf_svm": "B_tfidf_svm", "emb_lr": "D_emb_lr"}[kind]
        self.use_noun_chunks = use_noun_chunks
        self.neg_per_pos = neg_per_pos
        self.C = C
        self.encoder = encoder if kind == "emb_lr" else None
        if kind == "emb_lr" and self.encoder is None:
            self.encoder = EmbeddingEncoder()
        self.featurizer = None if kind == "emb_lr" else SpanFeaturizer()
        self.clf = None
        self.train_info: dict = {}
        self.predict_info: dict = {}

    # -- features
    def _X(self, items, fit=False):
        if self.kind == "emb_lr":
            return self.encoder.encode([span_context_text(t, s, e) for t, s, e, _ in items])
        return self.featurizer.fit_transform(items) if fit else self.featurizer.transform(items)

    def fit(self, records: list[dict]):
        rng = random.Random(SEED)
        cands = generate_candidates([r["tokens"] for r in records], self.use_noun_chunks)
        pos, neg = [], []
        for r, cs in zip(records, cands):
            gold = {}
            for s, e, t in r["entities"]:
                gold.setdefault((s, e), t)
            nps = {(s, e) for s, e, is_np in cs if is_np}
            for (s, e), t in gold.items():           # every gold span is a positive
                pos.append(((r["tokens"], s, e, (s, e) in nps), t))
            for s, e, is_np in cs:
                if (s, e) not in gold:
                    neg.append(((r["tokens"], s, e, is_np), NOT_ENTITY))
        n_neg = min(len(neg), self.neg_per_pos * max(1, len(pos)))
        neg = rng.sample(neg, n_neg)
        data = pos + neg
        rng.shuffle(data)
        items, labels = [d[0] for d in data], [d[1] for d in data]
        if len(set(labels)) < 2:
            raise ValueError("Need at least two classes to train the NER model")
        X = self._X(items, fit=True)
        if self.kind == "tfidf_svm":
            self.clf = LinearSVC(C=self.C, random_state=SEED, max_iter=5000)
        elif self.kind == "emb_lr":
            self.clf = LogisticRegression(C=self.C, class_weight="balanced", max_iter=2000,
                                          random_state=SEED)
        else:
            self.clf = LogisticRegression(C=self.C, max_iter=2000, random_state=SEED)
        self.clf.fit(X, labels)
        self.train_info = {"positives": len(pos), "negatives_kept": n_neg,
                           "negative_candidates_available": len(neg),
                           "class_counts": dict(Counter(labels)),
                           "n_features": int(X.shape[1])}
        return self

    def _scores(self, X) -> np.ndarray:
        if self.kind == "tfidf_svm":
            # LinearSVC has no probabilities: softmax over margins = uncalibrated confidence
            return _softmax(self.clf.decision_function(X))
        return self.clf.predict_proba(X)

    def predict(self, token_lists: list[list[str]], candidates=None):
        if self.clf is None:
            raise RuntimeError("model is not trained")
        if candidates is None:
            candidates = generate_candidates(token_lists, self.use_noun_chunks)
        items, owner = [], []
        for i, (toks, cs) in enumerate(zip(token_lists, candidates)):
            for s, e, is_np in cs:
                items.append((toks, s, e, is_np))
                owner.append(i)
        out = [[] for _ in token_lists]
        if not items:
            return out
        probs = self._scores(self._X(items))
        classes = list(self.clf.classes_)
        best = probs.argmax(axis=1)
        scored = [[] for _ in token_lists]
        predicted_counts = Counter()
        for (toks, s, e, _), i, k, row in zip(items, owner, best, probs):
            predicted_counts[str(classes[k])] += 1
            if classes[k] != NOT_ENTITY:
                scored[i].append((s, e, str(classes[k]), float(row[k])))
        decoded = [greedy_decode(sc) for sc in scored]
        entity_indices = [i for i, label in enumerate(classes) if label != NOT_ENTITY]
        not_entity_index = classes.index(NOT_ENTITY)
        self.predict_info = {
            "candidates": len(items),
            "argmax_class_counts": dict(predicted_counts),
            "decoded_entities": sum(map(len, decoded)),
            "mean_not_entity_probability": float(probs[:, not_entity_index].mean()),
            "mean_max_entity_probability": float(probs[:, entity_indices].max(axis=1).mean()),
        }
        return decoded


# ------------------------------------------------------------------ CRF
def to_bio(n_tokens: int, entities) -> tuple[list[str], int]:
    """BIO tags; overlapping/nested entities cannot be encoded. The longer (outer)
    span wins and the rest are counted as dropped."""
    tags = ["O"] * n_tokens
    dropped = 0
    for s, e, t in sorted(entities, key=lambda x: (-(x[1] - x[0]), x[0])):
        if any(tags[i] != "O" for i in range(s, e)):
            dropped += 1
            continue
        tags[s] = "B-" + t
        for i in range(s + 1, e):
            tags[i] = "I-" + t
    return tags, dropped


def from_bio(tags: list[str], marginals=None) -> list[tuple[int, int, str, float]]:
    spans, start, typ = [], None, None

    def close(end):
        if start is not None:
            conf = 1.0
            if marginals is not None:
                conf = float(np.mean([marginals[i].get(tags[i], 0.0) for i in range(start, end)]))
            spans.append((start, end, typ, conf))

    for i, tag in enumerate(tags + ["O"]):
        if tag == "O" or tag.startswith("B-") or (tag.startswith("I-") and tag[2:] != typ):
            close(i)
            start, typ = (i, tag[2:]) if tag != "O" else (None, None)
    return spans


class CRFNER:
    name = "C_crf"

    def __init__(self, c1: float = 0.1, c2: float = 0.1, max_iterations: int = 100):
        self.params = dict(c1=c1, c2=c2, max_iterations=max_iterations)
        self.crf = None
        self.train_info: dict = {}

    def fit(self, records: list[dict]):
        import sklearn_crfsuite
        X, y, dropped, total = [], [], 0, 0
        for r in records:
            tags, d = to_bio(len(r["tokens"]), r["entities"])
            dropped += d
            total += len(r["entities"])
            X.append(crf_sentence_features(r["tokens"]))
            y.append(tags)
        self.crf = sklearn_crfsuite.CRF(algorithm="lbfgs", all_possible_transitions=True,
                                        **self.params)
        self.crf.fit(X, y)
        self.train_info = {"entities": total, "nested_or_overlapping_dropped": dropped}
        return self

    def predict(self, token_lists: list[list[str]], candidates=None):
        if self.crf is None:
            raise RuntimeError("model is not trained")
        out = []
        for toks in token_lists:
            if not toks:
                out.append([])
                continue
            feats = crf_sentence_features(toks)
            tags = self.crf.predict_single(feats)
            marg = self.crf.predict_marginals_single(feats)
            out.append(from_bio(list(tags), marg))
        return out


def build_ner(name: str):
    return {"A_tfidf_lr": lambda: SpanNER("tfidf_lr"),
            "B_tfidf_svm": lambda: SpanNER("tfidf_svm"),
            "C_crf": lambda: CRFNER(),
            "D_emb_lr": lambda: SpanNER("emb_lr")}[name]()


NER_MODEL_NAMES = ["A_tfidf_lr", "B_tfidf_svm", "C_crf", "D_emb_lr"]
