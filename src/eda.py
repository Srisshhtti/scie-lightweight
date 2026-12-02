"""Stage 2 - exploratory data analysis. Saves plots + summary to results/eda/.

    python -m src.eda                 # real SciERC in data/scierc/
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .config import DATA_DIR, ENTITY_TYPES, MAX_WINDOW, RELATION_TYPES, RESULTS_DIR, SPLITS  # noqa: E402
from .data import DatasetMissingError, load_all, read_documents, split_path  # noqa: E402


def overlapping_pairs(entities) -> int:
    n = 0
    for i, (s1, e1, _) in enumerate(entities):
        for s2, e2, _ in entities[i + 1:]:
            if s1 < e2 and s2 < e1:
                n += 1
    return n


def summarize(data: dict, data_dir) -> dict:
    summary = {}
    for split, recs in data.items():
        ents = [e for r in recs for e in r["entities"]]
        lens = [e[1] - e[0] for e in ents]
        summary[split] = {
            "documents": len(read_documents(split_path(split, data_dir))),
            "sentences": len(recs),
            "tokens": sum(len(r["tokens"]) for r in recs),
            "entities": len(ents),
            "relations": sum(len(r["relations"]) for r in recs),
            "entity_labels": dict(Counter(e[2] for e in ents)),
            "relation_labels": dict(Counter(x[4] for r in recs for x in r["relations"])),
            "overlapping_entity_pairs": sum(overlapping_pairs(r["entities"]) for r in recs),
            f"entities_longer_than_{MAX_WINDOW}_tokens": sum(n > MAX_WINDOW for n in lens),
            "max_entity_tokens": max(lens) if lens else 0,
            "max_sentence_tokens": max((len(r["tokens"]) for r in recs), default=0),
        }
    return summary


def _bar_by_split(ax, labels, counts_by_split, title):
    width = 0.8 / len(counts_by_split)
    for k, (split, counts) in enumerate(counts_by_split.items()):
        xs = [i + k * width for i in range(len(labels))]
        ax.bar(xs, [counts.get(lab, 0) for lab in labels], width, label=split)
    ax.set_xticks([i + width * (len(counts_by_split) - 1) / 2 for i in range(len(labels))])
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_title(title)
    ax.set_ylabel("count")
    ax.legend()


def make_plots(data: dict, summary: dict, out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    saved = []

    def save(fig, name):
        fig.tight_layout()
        p = out / name
        fig.savefig(p, dpi=120)
        plt.close(fig)
        saved.append(p)

    fig, ax = plt.subplots(figsize=(7, 4))
    keys = ["documents", "sentences", "entities", "relations"]
    _bar_by_split(ax, keys, {s: summary[s] for s in data}, "Split sizes")
    save(fig, "split_sizes.png")

    fig, ax = plt.subplots(figsize=(8, 4))
    _bar_by_split(ax, ENTITY_TYPES, {s: summary[s]["entity_labels"] for s in data}, "Entity labels")
    save(fig, "entity_labels.png")

    fig, ax = plt.subplots(figsize=(8, 4))
    _bar_by_split(ax, RELATION_TYPES, {s: summary[s]["relation_labels"] for s in data},
                  "Relation labels")
    save(fig, "relation_labels.png")

    for name, fn, title, xlabel in [
        ("sentence_lengths.png", lambda r: [len(r["tokens"])], "Sentence length", "tokens"),
        ("entities_per_sentence.png", lambda r: [len(r["entities"])], "Entities per sentence", "entities"),
        ("entity_span_lengths.png", lambda r: [e[1] - e[0] for e in r["entities"]],
         "Entity span length", "tokens"),
    ]:
        fig, ax = plt.subplots(figsize=(7, 4))
        for split, recs in data.items():
            vals = [v for r in recs for v in fn(r)]
            ax.hist(vals, bins=range(0, max(vals + [1]) + 2), alpha=0.5, label=split, density=True)
        ax.set_title(title + " (normalised per split)")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("share")
        ax.legend()
        save(fig, name)
    return saved


def write_markdown(summary: dict, path: Path, note: str = ""):
    keys = ["documents", "sentences", "tokens", "entities", "relations",
            "overlapping_entity_pairs", f"entities_longer_than_{MAX_WINDOW}_tokens",
            "max_entity_tokens", "max_sentence_tokens"]
    lines = [f"# EDA summary\n", note, "", "| statistic | " + " | ".join(summary) + " |",
             "|---|" + "---|" * len(summary)]
    for k in keys:
        lines.append(f"| {k} | " + " | ".join(str(summary[s][k]) for s in summary) + " |")
    path.write_text("\n".join(lines) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--out-dir", default=str(RESULTS_DIR / "eda"))
    args = ap.parse_args(argv)
    try:
        data = load_all(args.data_dir, verbose=True)
    except DatasetMissingError as exc:
        print(exc)
        return 2
    summary = summarize(data, args.data_dir)
    out = Path(args.out_dir)
    plots = make_plots(data, summary, out)
    note = f"Data directory: `{args.data_dir}`"
    if "fixtures" in str(args.data_dir):
        note += "  \n**SYNTHETIC TEST FIXTURE - NOT SciERC. Do not report these numbers.**"
    (out / "eda_summary.json").write_text(json.dumps(summary, indent=2))
    write_markdown(summary, out / "eda_summary.md", note)
    print(f"saved {len(plots)} plots + summary to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
