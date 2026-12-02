"""Tests for src/evaluate.py — every number here is computed by hand."""
import pytest

from src.evaluate import candidate_recall, entity_scores, prf, relation_scores


def test_prf_basic():
    s = prf(tp=2, n_pred=4, n_gold=5)
    assert s["precision"] == 0.5 and s["recall"] == 0.4
    assert s["f1"] == pytest.approx(2 * 0.5 * 0.4 / 0.9)


def test_prf_zero_division():
    assert prf(0, 0, 0)["f1"] == 0.0
    assert prf(0, 3, 0)["precision"] == 0.0


def test_entity_exact_match_requires_type_and_boundaries():
    gold = [[(0, 2, "Method"), (3, 4, "Task")]]
    pred = [[(0, 2, "Method"),   # correct
             (3, 4, "Metric"),   # wrong type
             (3, 5, "Task")]]    # wrong boundary
    s = entity_scores(gold, pred)
    assert s["micro"]["tp"] == 1
    assert s["micro"]["precision"] == pytest.approx(1 / 3)
    assert s["micro"]["recall"] == pytest.approx(1 / 2)
    assert s["per_label"]["Method"]["f1"] == 1.0
    assert s["per_label"]["Task"]["recall"] == 0.0


def test_entity_scores_across_sentences():
    gold = [[(0, 1, "Task")], [(2, 3, "Task")]]
    pred = [[(0, 1, "Task")], []]
    assert entity_scores(gold, pred)["micro"]["recall"] == 0.5


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        entity_scores([[]], [[], []])


def test_relation_scores_micro_macro():
    gold = [[(0, 1, 2, 3, "USED-FOR"), (4, 5, 6, 7, "COMPARE")]]
    pred = [[(0, 1, 2, 3, "USED-FOR"), (6, 7, 4, 5, "COMPARE")]]  # 2nd has wrong direction
    s = relation_scores(gold, pred)
    assert s["micro"]["f1"] == 0.5
    # macro over gold labels: USED-FOR F1=1, COMPARE F1=0
    assert s["macro_f1"] == 0.5


def test_candidate_recall_ignores_type():
    gold = [[(0, 2, "Method"), (5, 9, "Task")]]
    cands = [[(0, 2, True), (1, 2, False)]]
    r = candidate_recall(gold, cands)
    assert r["candidate_recall"] == 0.5 and r["candidates"] == 2
