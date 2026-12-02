"""Relation extraction as pair classification with a NONE class.

For every ordered pair of distinct entities in a sentence, classify the
relation (7 SciERC labels or NONE). Training always uses GOLD entities.
At test time the entities come either from gold annotations (setting 1) or
from an NER model (setting 2, end-to-end) — the caller decides.

    model.fit(train_records)
    model.predict(token_lists, entity_lists) -> per sentence
        [(h_start, h_end, t_start, t_end, label, confidence)]
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from .config import NO_RELATION, SEED
from .features import EmbeddingEncoder, PairFeaturizer, marked_sentence, pair_parts

MAX_ENTITIES_PER_SENTENCE = 40   # upper bound -> at most 1560 ordered pairs per sentence


def sentence_pairs(tokens, entities):
    """Ordered pairs of distinct entities: [((hs,he,ht), (ts,te,tt)), ...]."""
    ents = sorted({(s, e, t) for s, e, t, *_ in entities})[:MAX_ENTITIES_PER_SENTENCE]
    pairs = []
    for a in ents:
        for b in ents:
            if (a[0], a[1]) != (b[0], b[1]):
                pairs.append((a, b))
    return pairs


def _between_count(ents, a, b):
    lo, hi = min(a[1], b[1]), max(a[0], b[0])
    return sum(1 for s, e, *_ in ents if s >= lo and e <= hi)


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    ez = np.exp(z)
    return ez / ez.sum(axis=1, keepdims=True)


class RelationModel:
    def __init__(self, kind: str = "tfidf_lr", C: float = 1.0, encoder: EmbeddingEncoder | None = None):
        if kind not in ("tfidf_lr", "tfidf_svm", "emb_lr"):
            raise ValueError(kind)
        self.kind = kind
        self.name = {"tfidf_lr": "RE_tfidf_lr", "tfidf_svm": "RE_tfidf_svm",
                     "emb_lr": "RE_emb_lr"}[kind]
        self.C = C
        self.encoder = (encoder or EmbeddingEncoder()) if kind == "emb_lr" else None
        self.featurizer = None if kind == "emb_lr" else PairFeaturizer()
        self.clf = None
        self.train_info: dict = {}

    def _pairs(self, token_lists, entity_lists):
        parts, index = [], []
        for i, (toks, ents) in enumerate(zip(token_lists, entity_lists)):
            for a, b in sentence_pairs(toks, ents):
                index.append((i, a, b))
                if self.kind == "emb_lr":
                    parts.append(marked_sentence(toks, a[:2], b[:2]))
                else:
                    parts.append(pair_parts(toks, a[:2], b[:2], a[2], b[2],
                                            _between_count(ents, a, b)))
        return parts, index

    def _X(self, parts, fit=False):
        if self.kind == "emb_lr":
            return self.encoder.encode(parts)
        return self.featurizer.fit_transform(parts) if fit else self.featurizer.transform(parts)

    def fit(self, records: list[dict]):
        toks = [r["tokens"] for r in records]
        ents = [r["entities"] for r in records]
        parts, index = self._pairs(toks, ents)
        gold = [{((hs, he), (ts, te)): lab for hs, he, ts, te, lab in r["relations"]}
                for r in records]
        labels = [gold[i].get((a[:2], b[:2]), NO_RELATION) for i, a, b in index]
        if len(set(labels)) < 2:
            raise ValueError("Need at least two relation classes to train")
        X = self._X(parts, fit=True)
        if self.kind == "tfidf_svm":
            self.clf = LinearSVC(C=self.C, class_weight="balanced", random_state=SEED, max_iter=5000)
        else:
            self.clf = LogisticRegression(C=self.C, class_weight="balanced", max_iter=2000,
                                          random_state=SEED)
        self.clf.fit(X, labels)
        n_pos = sum(lab != NO_RELATION for lab in labels)
        self.train_info = {"pairs": len(labels), "positive_pairs": n_pos,
                           "gold_relations": sum(len(r["relations"]) for r in records)}
        return self

    def predict(self, token_lists, entity_lists):
        if self.clf is None:
            raise RuntimeError("model is not trained")
        out = [[] for _ in token_lists]
        parts, index = self._pairs(token_lists, entity_lists)
        if not parts:
            return out
        X = self._X(parts)
        probs = (_softmax(self.clf.decision_function(X)) if self.kind == "tfidf_svm"
                 else self.clf.predict_proba(X))
        classes = list(self.clf.classes_)
        for (i, a, b), row in zip(index, probs):
            k = int(row.argmax())
            if classes[k] != NO_RELATION:
                out[i].append((a[0], a[1], b[0], b[1], str(classes[k]), float(row[k])))
        return out


RE_MODEL_NAMES = ["RE_tfidf_lr", "RE_tfidf_svm", "RE_emb_lr"]


def build_re(name: str) -> RelationModel:
    return RelationModel({"RE_tfidf_lr": "tfidf_lr", "RE_tfidf_svm": "tfidf_svm",
                          "RE_emb_lr": "emb_lr"}[name])
