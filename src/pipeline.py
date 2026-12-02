"""End-to-end inference: raw text -> entities + relations, using the models
chosen on DEV by src/benchmark.py (recorded in models/pipeline.json).

    python -m src.pipeline "We propose a graph-based parser for dependency parsing."
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import joblib

from .config import MAX_INPUT_CHARS, MAX_SENTENCES, MAX_TOKENS_PER_SENTENCE, MODELS_DIR
from .features import get_nlp


class ModelsMissingError(FileNotFoundError):
    pass


class InputError(ValueError):
    pass


TRAIN_FIRST = ("No trained models found in {d}. Train the models first:\n"
               "    python -m src.benchmark\n"
               "(this needs the SciERC files in data/scierc/ - see data/README.md)")

_TOKEN_RE = re.compile(r"\w+(?:[-'.]\w+)*|[^\w\s]")
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")


def merge_hyphens(toks: list[tuple[str, int]]) -> list[tuple[str, int]]:
    """spaCy splits "graph-based" into 3 tokens; SciERC keeps it as one. Re-join
    word-hyphen-word sequences that have no whitespace between them."""
    out = []
    for tok, off in toks:
        if out and len(out) >= 2 and out[-1][0] == "-" and \
                out[-2][1] + len(out[-2][0]) == out[-1][1] and out[-1][1] + 1 == off:
            hy = out.pop()
            prev, poff = out.pop()
            out.append((prev + hy[0] + tok, poff))
        else:
            out.append((tok, off))
    return out


def tokenize(text: str) -> list[list[tuple[str, int]]]:
    """Sentences of (token, char_offset). spaCy if available, else regex fallback."""
    nlp = get_nlp()
    sents = []
    if nlp is not None:
        doc = nlp(text)
        for sent in doc.sents:
            toks = merge_hyphens([(t.text, t.idx) for t in sent if not t.is_space])
            if toks:
                sents.append(toks)
    else:
        pos = 0
        for chunk in _SENT_RE.split(text):
            start = text.find(chunk, pos)
            pos = start + len(chunk)
            toks = [(m.group(), start + m.start()) for m in _TOKEN_RE.finditer(chunk)]
            if toks:
                sents.append(toks)
    # hard upper bound on sentence length: split very long sentences into chunks
    out = []
    for s in sents:
        for i in range(0, len(s), MAX_TOKENS_PER_SENTENCE):
            out.append(s[i:i + MAX_TOKENS_PER_SENTENCE])
    return out


def validate_text(text) -> str:
    if not isinstance(text, str):
        raise InputError("'text' must be a string")
    text = text.strip()
    if not text:
        raise InputError("Please enter some text")
    if len(text) > MAX_INPUT_CHARS:
        raise InputError(f"Text is too long ({len(text)} characters); the limit is {MAX_INPUT_CHARS}")
    return text


class Pipeline:
    def __init__(self, ner, re_model, meta: dict):
        self.ner, self.re, self.meta = ner, re_model, meta

    @classmethod
    def load(cls, models_dir: Path | str = MODELS_DIR) -> "Pipeline":
        models_dir = Path(models_dir)
        cfg_path = models_dir / "pipeline.json"
        if not cfg_path.is_file():
            raise ModelsMissingError(TRAIN_FIRST.format(d=models_dir))
        cfg = json.loads(cfg_path.read_text())
        ner_path = models_dir / f"ner_{cfg['ner']}.joblib"
        re_path = models_dir / f"re_{cfg['re']}.joblib"
        for p in (ner_path, re_path):
            if not p.is_file():
                raise ModelsMissingError(TRAIN_FIRST.format(d=models_dir) + f"\nmissing: {p.name}")
        return cls(joblib.load(ner_path), joblib.load(re_path), cfg)

    def extract(self, text) -> dict:
        t0 = time.perf_counter()
        text = validate_text(text)
        sents = tokenize(text)
        if len(sents) > MAX_SENTENCES:
            raise InputError(f"Too many sentences ({len(sents)}); the limit is {MAX_SENTENCES}")
        token_lists = [[t for t, _ in s] for s in sents]
        ner_out = self.ner.predict(token_lists)
        rel_out = self.re.predict(token_lists, [[e[:3] for e in ents] for ents in ner_out])

        entities, ids = [], {}
        for si, (sent, ents) in enumerate(zip(sents, ner_out)):
            for s, e, typ, conf in ents:
                start_char = sent[s][1]
                end_char = sent[e - 1][1] + len(sent[e - 1][0])
                ent_id = f"T{len(entities) + 1}"
                ids[(si, s, e)] = ent_id
                entities.append({"id": ent_id, "text": text[start_char:end_char], "type": typ,
                                 "confidence": round(conf, 4), "start_char": start_char,
                                 "end_char": end_char, "sentence": si, "token_span": [s, e]})
        by_id = {x["id"]: x for x in entities}
        relations = []
        for si, rels in enumerate(rel_out):
            for hs, he, ts, te, label, conf in rels:
                h, t = ids[(si, hs, he)], ids[(si, ts, te)]
                relations.append({"head": h, "head_text": by_id[h]["text"], "tail": t,
                                  "tail_text": by_id[t]["text"], "label": label,
                                  "confidence": round(conf, 4), "sentence": si})
        relations.sort(key=lambda r: -r["confidence"])
        return {"entities": entities, "relations": relations,
                "meta": {"ner_model": self.meta.get("ner"), "re_model": self.meta.get("re"),
                         "synthetic_fixture": bool(self.meta.get("synthetic_fixture")),
                         "sentences": len(sents),
                         "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}}


if __name__ == "__main__":
    try:
        pipe = Pipeline.load()
        print(json.dumps(pipe.extract(" ".join(sys.argv[1:]) or
                                      "We propose a graph-based parser for dependency parsing."),
                         indent=2))
    except (ModelsMissingError, InputError) as exc:
        raise SystemExit(str(exc))
