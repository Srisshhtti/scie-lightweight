"""Model-level tests on the SYNTHETIC fixture (code checks only, not results)."""
import hashlib

import numpy as np
import pytest

from src.data import load_all
from src.features import generate_candidates, marked_sentence, span_context_text, window_candidates
from src.ner_models import SpanNER, build_ner, from_bio, greedy_decode, to_bio
from src.re_models import RelationModel, build_re


@pytest.fixture(scope="module")
def data(fixture_dir):
    return load_all(fixture_dir)


def test_window_candidates_bounds_and_punct():
    c = window_candidates(["a", "b", ",", "c"], max_window=2)
    assert (0, 2) in c and (2, 3) not in c and (1, 3) not in c
    assert all(e - s <= 2 for s, e in c)


def test_noun_chunk_candidates_present():
    cands = generate_candidates([["We", "propose", "the", "graph-based", "parser", "."]])[0]
    spans = {(s, e) for s, e, _ in cands}
    assert (3, 5) in spans


def test_bio_roundtrip_and_nesting():
    tags, dropped = to_bio(6, [(0, 3, "Task"), (1, 2, "Method"), (4, 6, "Metric")])
    assert dropped == 1
    assert [s[:3] for s in from_bio(tags)] == [(0, 3, "Task"), (4, 6, "Metric")]


def test_from_bio_stray_inside_tag():
    assert [s[:3] for s in from_bio(["O", "I-Task", "I-Task"])] == [(1, 3, "Task")]


def test_greedy_decode_removes_overlap():
    out = greedy_decode([(0, 2, "Task", 0.9), (1, 3, "Method", 0.8), (3, 4, "Metric", 0.5)])
    assert out == [(0, 2, "Task", 0.9), (3, 4, "Metric", 0.5)]


def test_marked_sentence():
    s = marked_sentence(["a", "b", "c", "d"], (0, 1), (2, 4))
    assert s == "[E1] a [/E1] b [E2] c d [/E2]"


@pytest.mark.parametrize("name", ["A_tfidf_lr", "B_tfidf_svm", "C_crf"])
def test_ner_models_train_and_predict(data, name):
    model = build_ner(name).fit(data["train"])
    preds = model.predict([r["tokens"] for r in data["dev"]])
    assert len(preds) == len(data["dev"])
    for toks, sent in zip([r["tokens"] for r in data["dev"]], preds):
        for s, e, typ, conf in sent:
            assert 0 <= s < e <= len(toks) and 0.0 <= conf <= 1.0 and isinstance(typ, str)


@pytest.mark.parametrize("name", ["RE_tfidf_lr", "RE_tfidf_svm"])
def test_re_models(data, name):
    model = build_re(name).fit(data["train"])
    preds = model.predict([r["tokens"] for r in data["dev"]], [r["entities"] for r in data["dev"]])
    assert len(preds) == len(data["dev"])
    assert all(len(p) == 6 for sent in preds for p in sent)


def test_predict_handles_empty_sentence(data):
    model = build_ner("A_tfidf_lr").fit(data["train"])
    assert model.predict([[]]) == [[]]
    re_model = build_re("RE_tfidf_lr").fit(data["train"])
    assert re_model.predict([["x"]], [[]]) == [[]]


class StubEncoder:
    """Deterministic fake embeddings so the embedding code path can be tested
    without downloading all-MiniLM-L6-v2. Not a real model."""

    def encode(self, texts, cache=True):
        vecs = [np.frombuffer(hashlib.sha256(t.encode()).digest(), dtype=np.uint8)[:32]
                for t in texts]
        return np.asarray(vecs, dtype=np.float32) / 255.0


def test_embedding_code_path_with_stub(data):
    ner = SpanNER("emb_lr", encoder=StubEncoder()).fit(data["train"])
    assert ner.clf.class_weight == "balanced"
    assert ner.train_info["negatives_kept"] <= ner.train_info["negative_candidates_available"]
    assert ner.train_info["class_counts"]["NOT-ENTITY"] >= ner.train_info["positives"]
    assert len(ner.predict([data["dev"][0]["tokens"]])) == 1
    assert ner.predict_info["candidates"] > 0
    assert "decoded_entities" in ner.predict_info
    re_model = RelationModel("emb_lr", encoder=StubEncoder()).fit(data["train"])
    out = re_model.predict([data["dev"][0]["tokens"]], [data["dev"][0]["entities"]])
    assert len(out) == 1


def test_span_context_text_varies_by_candidate():
    tokens = ["We", "propose", "a", "graph", "parser", "for", "science", "."]
    first = span_context_text(tokens, 1, 2)
    second = span_context_text(tokens, 3, 5)
    assert first != second
    assert "propose" in first and "graph parser" in second
