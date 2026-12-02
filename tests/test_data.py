"""Tests for SciERC loading and span conversion (src/data.py)."""
import json

import pytest

from src.data import (DataFormatError, DatasetMissingError, convert_document,
                      detect_index_mode, load_split, span_text)

# Hand-made document with DOCUMENT-LEVEL, INCLUSIVE indices (the SciERC convention).
# Sentence 0 has 6 tokens (offsets 0-5); sentence 1 starts at token 6.
DOC_LEVEL = {
    "doc_key": "toy",
    "sentences": [
        ["We", "propose", "a", "graph", "parser", "."],
        ["It", "improves", "dependency", "parsing", "accuracy", "."],
    ],
    "ner": [
        [[3, 4, "Method"]],
        [[6, 6, "Generic"], [8, 9, "Task"], [10, 10, "Metric"]],
    ],
    "relations": [
        [],
        [[6, 6, 8, 9, "USED-FOR"], [10, 10, 8, 9, "EVALUATE-FOR"]],
    ],
}


def sentence_level_copy(doc):
    """Same annotations, but expressed relative to each sentence."""
    out = json.loads(json.dumps(doc))
    off = 0
    for i, sent in enumerate(doc["sentences"]):
        out["ner"][i] = [[s - off, e - off, t] for s, e, t in doc["ner"][i]]
        out["relations"][i] = [[a - off, b - off, c - off, d - off, r]
                               for a, b, c, d, r in doc["relations"][i]]
        off += len(sent)
    return out


def test_detects_document_level():
    assert detect_index_mode([DOC_LEVEL]) == "document"


def test_detects_sentence_level():
    assert detect_index_mode([sentence_level_copy(DOC_LEVEL)]) == "sentence"


def test_document_level_conversion_gives_correct_text():
    recs, issues = convert_document(DOC_LEVEL, "document")
    assert not issues
    s0, s1 = recs
    assert s0["entities"] == [(3, 5, "Method")]
    assert span_text(s0["tokens"], 3, 5) == "graph parser"
    texts = {t: span_text(s1["tokens"], s, e) for s, e, t in s1["entities"]}
    assert texts == {"Generic": "It", "Task": "dependency parsing", "Metric": "accuracy"}
    assert (0, 1, 2, 4, "USED-FOR") in s1["relations"]
    assert (4, 5, 2, 4, "EVALUATE-FOR") in s1["relations"]


def test_both_modes_give_identical_records():
    a, _ = convert_document(DOC_LEVEL, "document")
    b, _ = convert_document(sentence_level_copy(DOC_LEVEL), "sentence")
    assert a == b


def test_exclusive_end_and_bounds():
    recs, _ = convert_document(DOC_LEVEL, "document")
    for r in recs:
        for s, e, _ in r["entities"]:
            assert 0 <= s < e <= len(r["tokens"])


def test_unknown_labels_are_dropped_and_counted():
    bad = json.loads(json.dumps(DOC_LEVEL))
    bad["ner"][0].append([0, 0, "Person"])
    _, issues = convert_document(bad, "document")
    assert issues["unknown_entity_type:Person"] == 1


def test_out_of_range_spans_rejected():
    bad = json.loads(json.dumps(DOC_LEVEL))
    bad["ner"][1].append([50, 51, "Task"])
    with pytest.raises(DataFormatError):
        detect_index_mode([bad])


def test_mixed_modes_rejected():
    with pytest.raises(DataFormatError):
        detect_index_mode([DOC_LEVEL, sentence_level_copy(DOC_LEVEL)])


def test_missing_dataset_gives_setup_message(tmp_path):
    with pytest.raises(DatasetMissingError) as exc:
        load_split("train", tmp_path)
    assert "train.json" in str(exc.value)


def test_load_split_from_file(tmp_path):
    (tmp_path / "train.json").write_text(json.dumps(DOC_LEVEL) + "\n")
    recs = load_split("train", tmp_path)
    assert len(recs) == 2 and recs[1]["doc_key"] == "toy"


def test_fixture_loads(fixture_dir):
    recs = load_split("train", fixture_dir)
    assert recs and all(r["entities"] or r["tokens"] for r in recs)
