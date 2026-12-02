"""Feature extraction shared by the NER and RE models.

- candidate span generation (spaCy noun chunks + 1..MAX_WINDOW token windows)
- sparse span features (word / char n-grams of span text, left/right context)
- CRF token features (BIO tagging)
- relation pair features (entity-marked sentence, types, distance)
- optional cached sentence-embedding encoder (all-MiniLM-L6-v2)
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer

from .config import MAX_SPAN_TOKENS, MAX_WINDOW, MODELS_DIR

_ALNUM = re.compile(r"[A-Za-z0-9]")

# ------------------------------------------------------------------ spaCy
_NLP = None
_NLP_TRIED = False


def get_nlp():
    """Load en_core_web_sm once; return None if unavailable (window-only fallback)."""
    global _NLP, _NLP_TRIED
    if not _NLP_TRIED:
        _NLP_TRIED = True
        try:
            import spacy
            _NLP = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
        except Exception as exc:  # model not installed / incompatible
            print(f"[features] spaCy model unavailable ({exc.__class__.__name__}); "
                  "using token windows only")
            _NLP = None
    return _NLP


def noun_chunks_for(sentences: list[list[str]], batch_size: int = 64) -> list[set[tuple[int, int]]]:
    """Noun-chunk spans (exclusive end) for pre-tokenized sentences.

    Adds a variant without a leading determiner/possessive ("the parser" -> "parser").
    Returns empty sets when spaCy is unavailable.
    """
    nlp = get_nlp()
    if nlp is None:
        return [set() for _ in sentences]
    from spacy.tokens import Doc
    docs = (Doc(nlp.vocab, words=list(toks)) for toks in sentences)
    out = []
    for doc in nlp.pipe(docs, batch_size=batch_size):
        spans = set()
        for nc in doc.noun_chunks:
            s, e = nc.start, nc.end
            spans.add((s, e))
            while s < e - 1 and doc[s].pos_ in ("DET", "PRON") and doc[s].dep_ in ("det", "poss"):
                s += 1
                spans.add((s, e))
        out.append(spans)
    return out


# --------------------------------------------------------------- candidates
def _ok_boundary(tok: str) -> bool:
    return bool(_ALNUM.search(tok))


def window_candidates(tokens: list[str], max_window: int = MAX_WINDOW) -> set[tuple[int, int]]:
    n = len(tokens)
    cands = set()
    for s in range(n):
        if not _ok_boundary(tokens[s]):
            continue
        for e in range(s + 1, min(n, s + max_window) + 1):
            if _ok_boundary(tokens[e - 1]):
                cands.add((s, e))
    return cands


def generate_candidates(sentences: list[list[str]], use_noun_chunks: bool = True,
                        max_window: int = MAX_WINDOW) -> list[list[tuple[int, int, bool]]]:
    """Per sentence: sorted list of (start, end, is_noun_chunk)."""
    chunks = noun_chunks_for(sentences) if use_noun_chunks else [set() for _ in sentences]
    out = []
    for toks, nps in zip(sentences, chunks):
        spans = window_candidates(toks, max_window)
        spans |= {sp for sp in nps if sp[1] - sp[0] <= MAX_SPAN_TOKENS}
        out.append(sorted((s, e, (s, e) in nps) for s, e in spans))
    return out


# ------------------------------------------------------------ span features
def _span_parts(tokens, s, e, is_np, ctx=3):
    span = " ".join(tokens[s:e])
    left = tokens[max(0, s - ctx):s]
    right = tokens[e:e + ctx]
    context = " ".join([f"L{len(left) - i}_{w.lower()}" for i, w in enumerate(left)] +
                       [f"R{i + 1}_{w.lower()}" for i, w in enumerate(right)])
    if not context:
        context = "NO_CONTEXT"
    first, last = tokens[s], tokens[e - 1]
    feats = {
        "len=" + str(min(e - s, 8)): 1,
        "is_np": int(is_np),
        "first=" + first.lower(): 1,
        "last=" + last.lower(): 1,
        "first_title": int(first[:1].isupper()),
        "has_upper_inside": int(any(c.isupper() for c in span[1:])),
        "all_caps": int(span.isupper()),
        "has_digit": int(any(c.isdigit() for c in span)),
        "has_hyphen": int("-" in span),
        "sent_start": int(s == 0),
        "left_is_det": int(s > 0 and tokens[s - 1].lower() in ("a", "an", "the")),
    }
    return span.lower(), span, context, feats


class SpanFeaturizer:
    """Sparse features for (tokens, start, end, is_np) candidates."""

    def __init__(self, max_features: int = 50000):
        self.word = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=max_features,
                                    token_pattern=r"\S+", sublinear_tf=True)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2,
                                    max_features=max_features, sublinear_tf=True)
        self.ctx = TfidfVectorizer(token_pattern=r"\S+", min_df=1, max_features=max_features,
                                   sublinear_tf=True)
        self.dict = DictVectorizer()

    def _parts(self, items):
        parts = [_span_parts(t, s, e, np_) for t, s, e, np_ in items]
        return list(zip(*parts)) if parts else ([], [], [], [])

    def fit_transform(self, items):
        lower, raw, ctx, feats = self._parts(items)
        return sparse.hstack([self.word.fit_transform(lower), self.char.fit_transform(raw),
                              self.ctx.fit_transform(ctx), self.dict.fit_transform(feats)]).tocsr()

    def transform(self, items):
        lower, raw, ctx, feats = self._parts(items)
        return sparse.hstack([self.word.transform(lower), self.char.transform(raw),
                              self.ctx.transform(ctx), self.dict.transform(feats)]).tocsr()


def span_context_text(tokens, s, e, ctx: int = 5) -> str:
    """Text fed to the sentence-embedding model for one candidate span."""
    left = " ".join(tokens[max(0, s - ctx):s])
    right = " ".join(tokens[e:e + ctx])
    return f"{' '.join(tokens[s:e])} | {left} [SPAN] {right}"


# ------------------------------------------------------------- CRF features
def _shape(w: str) -> str:
    w = re.sub(r"[A-Z]", "X", w)
    w = re.sub(r"[a-z]", "x", w)
    w = re.sub(r"[0-9]", "d", w)
    return re.sub(r"(.)\1+", r"\1", w)


def crf_token_features(tokens: list[str], i: int) -> dict:
    w = tokens[i]
    f = {
        "bias": 1.0, "w": w.lower(), "suf3": w[-3:].lower(), "suf2": w[-2:].lower(),
        "pre3": w[:3].lower(), "shape": _shape(w), "is_title": w.istitle(),
        "is_upper": w.isupper(), "has_digit": any(c.isdigit() for c in w),
        "has_hyphen": "-" in w, "is_punct": not _ok_boundary(w),
    }
    for d in (-2, -1, 1, 2):
        j = i + d
        if 0 <= j < len(tokens):
            f[f"{d}:w"] = tokens[j].lower()
            f[f"{d}:shape"] = _shape(tokens[j])
        else:
            f[f"{d}:pad"] = True
    return f


def crf_sentence_features(tokens):
    return [crf_token_features(tokens, i) for i in range(len(tokens))]


# -------------------------------------------------------- relation features
E1, E1_END, E2, E2_END = "[E1]", "[/E1]", "[E2]", "[/E2]"


def marked_sentence(tokens, head, tail) -> str:
    """Insert entity markers. head/tail = (start, end) with exclusive end."""
    out = []
    for i, tok in enumerate(tokens):
        if i == head[0]:
            out.append(E1)
        if i == tail[0]:
            out.append(E2)
        out.append(tok)
        if i == head[1] - 1:
            out.append(E1_END)
        if i == tail[1] - 1:
            out.append(E2_END)
    return " ".join(out)


def _dist_bucket(d: int) -> str:
    for b in (0, 1, 2, 4, 8, 16):
        if d <= b:
            return str(b)
    return "16+"


def pair_parts(tokens, head, tail, head_type, tail_type, n_between_ents: int = 0):
    """head/tail = (start, end) exclusive."""
    lo, hi = sorted([head, tail])
    between = tokens[lo[1]:hi[0]]
    gap = max(0, hi[0] - lo[1])
    feats = {
        "types=" + f"{head_type}|{tail_type}": 1,
        "head_type=" + head_type: 1,
        "tail_type=" + tail_type: 1,
        "head_first": int(head[0] < tail[0]),
        "dist=" + _dist_bucket(gap): 1,
        "ents_between=" + str(min(n_between_ents, 3)): 1,
        "head_last=" + tokens[head[1] - 1].lower(): 1,
        "tail_last=" + tokens[tail[1] - 1].lower(): 1,
        "nested": int(head[0] < tail[1] and tail[0] < head[1]),
    }
    return (marked_sentence(tokens, head, tail).lower(),
            " ".join(between).lower() or "NO_BETWEEN", feats)


class PairFeaturizer:
    def __init__(self, max_features: int = 50000):
        self.marked = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"\S+",
                                      max_features=max_features, sublinear_tf=True)
        self.between = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"\S+",
                                       max_features=max_features, sublinear_tf=True)
        self.dict = DictVectorizer()

    def fit_transform(self, parts):
        m, b, f = zip(*parts)
        return sparse.hstack([self.marked.fit_transform(m), self.between.fit_transform(b),
                              self.dict.fit_transform(f)]).tocsr()

    def transform(self, parts):
        m, b, f = zip(*parts)
        return sparse.hstack([self.marked.transform(m), self.between.transform(b),
                              self.dict.transform(f)]).tocsr()


# ------------------------------------------------------- embedding encoder
class EmbeddingUnavailable(RuntimeError):
    """sentence-transformers or the model weights could not be loaded."""


class EmbeddingEncoder:
    """Lazy wrapper around sentence-transformers with an on-disk .npy cache."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 cache_dir: Path | str = MODELS_DIR / "cache", batch_size: int = 64):
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.batch_size = batch_size
        self._model = None

    def __getstate__(self):  # never pickle the loaded transformer weights
        state = self.__dict__.copy()
        state["_model"] = None
        return state

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name, device="cpu")
            except Exception as exc:
                raise EmbeddingUnavailable(
                    f"Cannot load {self.model_name}: {exc.__class__.__name__}: {exc}") from exc
        return self._model

    def encode(self, texts: list[str], cache: bool = True) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        key = hashlib.sha1(("\n".join(texts) + self.model_name).encode()).hexdigest()[:16]
        path = self.cache_dir / f"emb_{key}.npy"
        if cache and path.exists():
            return np.load(path)
        vecs = self._load().encode(texts, batch_size=self.batch_size, show_progress_bar=False,
                                   convert_to_numpy=True, normalize_embeddings=True)
        vecs = vecs.astype(np.float32)
        if cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            np.save(path, vecs)
        return vecs
