"""Generate a tiny SYNTHETIC dataset in SciERC's DyGIE JSON format.

THIS IS NOT SciERC. It is template text written for this project so the code
can be unit-tested and smoke-tested end to end without the real dataset.
Never report numbers computed on it as results.

Indices are written document-level with inclusive ends, like the processed
SciERC release. Run:  python tests/fixtures/make_fixture.py
"""
import json
import random
from pathlib import Path

OUT = Path(__file__).parent / "mini_scierc"

METHODS = ["support vector machine", "graph-based parser", "neural network", "CRF model",
           "beam search", "logistic regression", "decision tree", "transformer encoder"]
TASKS = ["machine translation", "dependency parsing", "speech recognition",
         "question answering", "image segmentation", "text classification"]
METRICS = ["F1 score", "BLEU", "accuracy", "word error rate", "precision"]
MATERIALS = ["Penn Treebank", "WMT corpus", "ImageNet", "TIMIT", "SQuAD"]
OSTS = ["word embeddings", "syntactic features", "attention weights", "feature vectors",
        "lexical cues"]

# (template, [(slot, type)], [(head_slot, tail_slot, relation)])
TEMPLATES = [
    ("We propose a {m} for {t} .", [("m", "Method"), ("t", "Task")], [("m", "t", "USED-FOR")]),
    ("The {m} is evaluated on {d} using {x} .", [("m", "Method"), ("d", "Material"), ("x", "Metric")],
     [("x", "m", "EVALUATE-FOR"), ("d", "m", "EVALUATE-FOR")]),
    ("{o} of the {m} improve {t} .", [("o", "OtherScientificTerm"), ("m", "Method"), ("t", "Task")],
     [("o", "m", "FEATURE-OF")]),
    ("Our {m} outperforms the {m2} .", [("m", "Method"), ("m2", "Method")], [("m", "m2", "COMPARE")]),
    ("We combine {o} and {o2} in this {g} .", [("o", "OtherScientificTerm"),
     ("o2", "OtherScientificTerm"), ("g", "Generic")], [("o", "o2", "CONJUNCTION")]),
    ("A {m} is a kind of {g} .", [("m", "Method"), ("g", "Generic")], [("m", "g", "HYPONYM-OF")]),
    ("The {o} are part of the {m} .", [("o", "OtherScientificTerm"), ("m", "Method")],
     [("o", "m", "PART-OF")]),
    ("Results are reported in Table 2 .", [], []),
]
GENERIC_WORDS = ["approach", "method", "system", "model"]


def fill(rng, slot):
    pools = {"m": METHODS, "m2": METHODS, "t": TASKS, "x": METRICS, "d": MATERIALS,
             "o": OSTS, "o2": OSTS, "g": GENERIC_WORDS}
    return rng.choice(pools[slot])


def make_sentence(rng):
    template, slots, rels = rng.choice(TEMPLATES)
    values = {}
    for slot, _ in slots:
        v = fill(rng, slot)
        while v in values.values():
            v = fill(rng, slot)
        values[slot] = v
    tokens, spans = [], {}
    for piece in template.split():
        if piece.startswith("{") and piece.endswith("}"):
            words = values[piece[1:-1]].split()
            spans[piece[1:-1]] = (len(tokens), len(tokens) + len(words) - 1)
            tokens.extend(words)
        else:
            tokens.append(piece)
    types = dict(slots)
    ents = [(spans[s][0], spans[s][1], types[s]) for s in spans]
    rel_list = [(*spans[h], *spans[t], r) for h, t, r in rels]
    return tokens, ents, rel_list


def make_doc(rng, key):
    sentences, ner, relations, offset = [], [], [], 0
    for _ in range(rng.randint(2, 3)):
        toks, ents, rels = make_sentence(rng)
        sentences.append(toks)
        ner.append([[s + offset, e + offset, t] for s, e, t in ents])
        relations.append([[a + offset, b + offset, c + offset, d + offset, r] for a, b, c, d, r in rels])
        offset += len(toks)
    return {"doc_key": key, "sentences": sentences, "ner": ner, "relations": relations,
            "clusters": []}


def main():
    rng = random.Random(7)
    OUT.mkdir(parents=True, exist_ok=True)
    for split, n in (("train", 60), ("dev", 12), ("test", 12)):
        with open(OUT / f"{split}.json", "w") as fh:
            for i in range(n):
                fh.write(json.dumps(make_doc(rng, f"SYNTH_{split}_{i}")) + "\n")
    (OUT / "README.md").write_text(
        "SYNTHETIC template data in SciERC/DyGIE format for tests only. NOT SciERC.\n"
        "Never report metrics computed on these files.\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
