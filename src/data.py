"""SciERC loader.

Input format (DyGIE-style JSON lines, one document per line):
    {"doc_key": "...", "sentences": [[tok, ...], ...],
     "ner": [[[start, end, "Type"], ...], ...],              # one list per sentence
     "relations": [[[s1, e1, s2, e2, "LABEL"], ...], ...],   # one list per sentence
     "clusters": [...]}                                       # coreference, ignored here

Span indices in the source files use an INCLUSIVE end. They may be
document-level (counted over the whole abstract) or sentence-level; the loader
detects which per file and refuses to guess when the evidence is contradictory.

Output: a flat list of sentence records with SENTENCE-LEVEL indices and an
EXCLUSIVE end, so ``tokens[start:end]`` is the span text:
    {"doc_key", "sent_idx", "tokens",
     "entities":  [(start, end, type), ...],
     "relations": [(h_start, h_end, t_start, t_end, label), ...]}
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .config import DATA_DIR, ENTITY_TYPES, RELATION_TYPES, SPLITS

SETUP_MESSAGE = """
SciERC dataset not found.

1. Download the processed data from https://nlp.cs.washington.edu/sciIE/
   (file: sciERC_processed.tar.gz), then extract it:
       tar -xzf sciERC_processed.tar.gz
2. Copy the three JSON files from processed_data/json/ into:
       {data_dir}/train.json
       {data_dir}/dev.json
       {data_dir}/test.json
3. Check them with:   python -m src.data --inspect
""".strip()


class DatasetMissingError(FileNotFoundError):
    """Raised when the SciERC files are not where the loader expects them."""


class DataFormatError(ValueError):
    """Raised when a file does not look like DyGIE-style SciERC JSON."""


# ---------------------------------------------------------------- file access
def split_path(split: str, data_dir: Path | str = DATA_DIR) -> Path:
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {SPLITS}")
    data_dir = Path(data_dir)
    for ext in (".json", ".jsonl"):
        p = data_dir / f"{split}{ext}"
        if p.is_file():
            return p
    raise DatasetMissingError(SETUP_MESSAGE.format(data_dir=data_dir))


def read_documents(path: Path | str) -> list[dict]:
    docs = []
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                doc = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DataFormatError(f"{path}:{line_no}: not valid JSON ({exc})") from exc
            for key in ("sentences", "ner"):
                if key not in doc:
                    raise DataFormatError(f"{path}:{line_no}: missing key {key!r}")
            n = len(doc["sentences"])
            doc.setdefault("relations", [[] for _ in range(n)])
            doc.setdefault("doc_key", f"{Path(path).stem}-{line_no}")
            if len(doc["ner"]) != n or len(doc["relations"]) != n:
                raise DataFormatError(
                    f"{path}:{line_no}: ner/relations must have one list per sentence"
                )
            docs.append(doc)
    if not docs:
        raise DataFormatError(f"{path}: file is empty")
    return docs


# ------------------------------------------------------- index-mode detection
def _sentence_offsets(sentences: list[list[str]]) -> list[int]:
    offsets, total = [], 0
    for sent in sentences:
        offsets.append(total)
        total += len(sent)
    return offsets


def _doc_fits(doc: dict, mode: str) -> bool:
    """True if every entity/relation span fits its own sentence under `mode`."""
    offsets = _sentence_offsets(doc["sentences"])
    for i, sent in enumerate(doc["sentences"]):
        lo = offsets[i] if mode == "document" else 0
        hi = lo + len(sent) - 1  # inclusive
        spans = [(s, e) for s, e, *_ in doc["ner"][i]]
        for r in doc["relations"][i]:
            spans += [(r[0], r[1]), (r[2], r[3])]
        if any(not (lo <= s <= e <= hi) for s, e in spans):
            return False
    return True


def detect_index_mode(docs: list[dict]) -> str:
    """Return "document" or "sentence" for a whole file.

    A document is only informative if exactly one mode fits it (when all spans
    sit in the first sentence, both modes coincide and the doc is ignored).
    """
    votes = Counter()
    for doc in docs:
        d_ok, s_ok = _doc_fits(doc, "document"), _doc_fits(doc, "sentence")
        if d_ok and not s_ok:
            votes["document"] += 1
        elif s_ok and not d_ok:
            votes["sentence"] += 1
        elif not d_ok and not s_ok:
            votes["invalid"] += 1
    if votes["invalid"]:
        raise DataFormatError(f"{votes['invalid']} document(s) have spans outside every sentence")
    if votes["document"] and votes["sentence"]:
        raise DataFormatError(f"Mixed index modes in one file: {dict(votes)}")
    return "sentence" if votes["sentence"] else "document"


# ------------------------------------------------------------- conversion
def convert_document(doc: dict, mode: str) -> tuple[list[dict], Counter]:
    """Convert one document to sentence records (sentence-level, exclusive end)."""
    if mode not in ("document", "sentence"):
        raise ValueError(mode)
    issues = Counter()
    offsets = _sentence_offsets(doc["sentences"])
    records = []
    for i, tokens in enumerate(doc["sentences"]):
        off = offsets[i] if mode == "document" else 0
        ents = []
        for s, e, label in doc["ner"][i]:
            if label not in ENTITY_TYPES:
                issues[f"unknown_entity_type:{label}"] += 1
                continue
            ents.append((s - off, e - off + 1, label))
        ent_spans = {(s, e) for s, e, _ in ents}
        rels = []
        for s1, e1, s2, e2, label in doc["relations"][i]:
            if label not in RELATION_TYPES:
                issues[f"unknown_relation_type:{label}"] += 1
                continue
            head, tail = (s1 - off, e1 - off + 1), (s2 - off, e2 - off + 1)
            if head not in ent_spans or tail not in ent_spans:
                issues["relation_arg_not_an_entity"] += 1
            rels.append((*head, *tail, label))
        records.append({
            "doc_key": doc["doc_key"],
            "sent_idx": i,
            "tokens": list(tokens),
            "entities": sorted(set(ents)),
            "relations": sorted(set(rels)),
        })
    return records, issues


def load_split(split: str, data_dir: Path | str = DATA_DIR, verbose: bool = False) -> list[dict]:
    path = split_path(split, data_dir)
    docs = read_documents(path)
    mode = detect_index_mode(docs)
    records, issues = [], Counter()
    for doc in docs:
        recs, iss = convert_document(doc, mode)
        records.extend(recs)
        issues.update(iss)
    if verbose:
        print(f"[{split}] {path.name}: {len(docs)} docs, {len(records)} sentences, "
              f"index mode = {mode}, issues = {dict(issues) or 'none'}")
    return records


def load_all(data_dir: Path | str = DATA_DIR, verbose: bool = False) -> dict[str, list[dict]]:
    return {s: load_split(s, data_dir, verbose) for s in SPLITS}


def span_text(tokens: list[str], start: int, end: int) -> str:
    return " ".join(tokens[start:end])


# ------------------------------------------------------------- CLI
def inspect(data_dir: Path | str = DATA_DIR) -> None:
    for split in SPLITS:
        path = split_path(split, data_dir)
        docs = read_documents(path)
        print(f"\n== {split}: {path}")
        print("keys of first doc:", sorted(docs[0].keys()))
        print("index mode:", detect_index_mode(docs))
        recs = load_split(split, data_dir, verbose=True)
        ex = next((r for r in recs if r["entities"]), None)
        if ex:
            print("example:", " ".join(ex["tokens"]))
            for s, e, t in ex["entities"][:5]:
                print(f"   {t:<20} {span_text(ex['tokens'], s, e)}")
        n_ent = sum(len(r["entities"]) for r in recs)
        n_rel = sum(len(r["relations"]) for r in recs)
        print(f"entities={n_ent} relations={n_rel}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Load / inspect SciERC")
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--inspect", action="store_true")
    args = ap.parse_args()
    try:
        if args.inspect:
            inspect(args.data_dir)
        else:
            load_all(args.data_dir, verbose=True)
    except DatasetMissingError as exc:
        raise SystemExit(str(exc))
