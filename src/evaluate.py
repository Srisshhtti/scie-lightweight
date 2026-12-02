"""Exact-match evaluation for spans and relations.

Entities:   a prediction is correct iff (start, end, type) matches a gold entity exactly.
Relations:  correct iff head span, tail span (boundaries) and relation label match
            (SciERC-style "boundaries" evaluation; entity types are not required).
"""
from __future__ import annotations

from collections import Counter


def prf(tp: int, n_pred: int, n_gold: int) -> dict:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "n_pred": n_pred, "n_gold": n_gold}


def _score(gold: list, pred: list, label_of) -> dict:
    """gold/pred: per-sentence iterables of tuples whose last element is the label."""
    if len(gold) != len(pred):
        raise ValueError(f"gold has {len(gold)} sentences, pred has {len(pred)}")
    tp, np_, ng = Counter(), Counter(), Counter()
    for g, p in zip(gold, pred):
        g, p = set(map(tuple, g)), set(map(tuple, p))
        for x in g:
            ng[label_of(x)] += 1
        for x in p:
            np_[label_of(x)] += 1
        for x in g & p:
            tp[label_of(x)] += 1
    labels = sorted(set(ng) | set(np_))
    per_label = {lab: prf(tp[lab], np_[lab], ng[lab]) for lab in labels}
    micro = prf(sum(tp.values()), sum(np_.values()), sum(ng.values()))
    gold_labels = [lab for lab in labels if ng[lab]]
    macro_f1 = (sum(per_label[lab]["f1"] for lab in gold_labels) / len(gold_labels)
                if gold_labels else 0.0)
    return {"micro": micro, "macro_f1": macro_f1, "per_label": per_label}


def entity_scores(gold: list, pred: list) -> dict:
    """gold/pred: per sentence, collections of (start, end, type)."""
    return _score(gold, pred, lambda x: x[2])


def relation_scores(gold: list, pred: list) -> dict:
    """gold/pred: per sentence, collections of (h_s, h_e, t_s, t_e, label)."""
    return _score(gold, pred, lambda x: x[4])


def candidate_recall(gold: list, candidates: list) -> dict:
    """Share of gold entity spans (ignoring type) present in the candidate set."""
    hit = total = n_cand = 0
    for g, c in zip(gold, candidates):
        spans = {(x[0], x[1]) for x in c}
        n_cand += len(spans)
        for s, e, *_ in g:
            total += 1
            hit += (s, e) in spans
    return {"candidate_recall": hit / total if total else 0.0, "gold_spans": total,
            "covered": hit, "candidates": n_cand}


def format_scores(name: str, scores: dict) -> str:
    m = scores["micro"]
    lines = [f"{name}: P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} "
             f"macroF1={scores['macro_f1']:.3f}"]
    for lab, s in scores["per_label"].items():
        lines.append(f"   {lab:<20} P={s['precision']:.3f} R={s['recall']:.3f} "
                     f"F1={s['f1']:.3f} (gold={s['n_gold']})")
    return "\n".join(lines)
