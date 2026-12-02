"""Stages 3-5: train every NER and RE model, evaluate, measure cost, save results.

    python -m src.benchmark                       # all models, real SciERC
    python -m src.benchmark --ner A_tfidf_lr C_crf --re RE_tfidf_lr
    python -m src.benchmark --max-train-sentences 800   # documented subset for slow machines

Model selection uses the DEV split only. Test scores are reported, never used
for any choice. Anything that fails is recorded as BLOCKED with its reason.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import random
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np

try:
    import resource
except ImportError:  # Windows
    resource = None

from .config import MODELS_DIR, RESULTS_DIR, SEED, DATA_DIR
from .data import DatasetMissingError, load_all
from .evaluate import candidate_recall, entity_scores, format_scores, relation_scores
from .features import EmbeddingUnavailable, generate_candidates
from .ner_models import NER_MODEL_NAMES, build_ner
from .re_models import RE_MODEL_NAMES, build_re

SYNTH_BANNER = "SYNTHETIC TEST FIXTURE - NOT SciERC. These numbers only prove the code runs."


# ------------------------------------------------------------------ helpers
def seed_everything(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)


def strip_conf(preds):
    return [[tuple(x[:-1]) for x in sent] for sent in preds]


def timed_predict(fn, n_sentences: int, warmup_fn=None):
    """Warm call first, then time the full call. Returns (result, ms per sentence)."""
    if warmup_fn is not None:
        warmup_fn()
    t0 = time.perf_counter()
    out = fn()
    ms = (time.perf_counter() - t0) * 1000 / max(1, n_sentences)
    return out, ms


def save_model(model, path: Path) -> tuple[float, float]:
    """Dump with joblib; return (size_mb, load_seconds)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=3)
    size_mb = path.stat().st_size / 1e6
    t0 = time.perf_counter()
    joblib.load(path)
    return size_mb, time.perf_counter() - t0


def peak_rss_mb() -> float:
    if resource is None:
        return None
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if sys.platform == "darwin" else r / 1e3


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def md_table(rows: list[dict], cols: list[str]) -> str:
    def fmt(v):
        if isinstance(v, float):
            return f"{v:.3f}" if abs(v) < 1000 else f"{v:.0f}"
        return "" if v is None else str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(r.get(c)) for c in cols) + " |" for r in rows]
    return "\n".join(lines)


# ------------------------------------------------------------------ stages
def run_ner(name, data, cands, models_dir, log):
    tr, dev, test = data["train"], data["dev"], data["test"]
    row = {"model": name, "status": "OK"}
    try:
        model = build_ner(name)
        t0 = time.perf_counter()
        model.fit(tr)
        row["train_time_s"] = time.perf_counter() - t0
        row.update({f"train_{k}": v for k, v in model.train_info.items()})
        if name == "D_emb_lr":
            log(f"  {name} training diagnostics: "
                f"class_counts={model.train_info['class_counts']}, "
                f"negative_candidates_available="
                f"{model.train_info['negative_candidates_available']}, "
                f"negatives_kept={model.train_info['negatives_kept']}")
        dev_tok = [r["tokens"] for r in dev]
        test_tok = [r["tokens"] for r in test]
        dev_pred = model.predict(dev_tok, cands["dev"])
        dev_diagnostics = dict(model.predict_info) if name == "D_emb_lr" else None
        # warm-up then timed run on test; candidate generation is included in the timing
        test_pred, ms = timed_predict(lambda: model.predict(test_tok), len(test_tok),
                                      warmup_fn=lambda: model.predict(test_tok[:20]))
        if name == "D_emb_lr":
            log(f"  {name} dev prediction diagnostics: {dev_diagnostics}")
            log(f"  {name} test prediction diagnostics: {model.predict_info}")
        row["infer_ms_per_sentence"] = ms
        row["model_size_mb"], row["load_time_s"] = save_model(model, models_dir / f"ner_{name}.joblib")
        scores = {}
        for split, recs, pred in (("dev", dev, dev_pred), ("test", test, test_pred)):
            s = entity_scores([r["entities"] for r in recs], strip_conf(pred))
            scores[split] = s
            row[f"{split}_P"], row[f"{split}_R"], row[f"{split}_F1"] = (
                s["micro"]["precision"], s["micro"]["recall"], s["micro"]["f1"])
            row[f"{split}_macroF1"] = s["macro_f1"]
            log(format_scores(f"  {name} [{split}]", s))
        return row, scores, {"dev": dev_pred, "test": test_pred}
    except EmbeddingUnavailable as exc:
        row.update(status="BLOCKED", reason=str(exc)[:300])
    except Exception as exc:  # keep going with the other models
        row.update(status="BLOCKED", reason=f"{exc.__class__.__name__}: {exc}"[:300])
        log(traceback.format_exc())
    log(f"  {name}: BLOCKED - {row['reason']}")
    return row, None, None


def run_re(name, data, ner_preds, best_ner, models_dir, log):
    tr, dev, test = data["train"], data["dev"], data["test"]
    rows, per_rel = [], []
    base = {"model": name}
    try:
        model = build_re(name)
        t0 = time.perf_counter()
        model.fit(tr)
        train_time = time.perf_counter() - t0
        size_mb, load_s = save_model(model, models_dir / f"re_{name}.joblib")
        test_tok = [r["tokens"] for r in test]
        gold_test_ents = [r["entities"] for r in test]
        _, ms = timed_predict(lambda: model.predict(test_tok, gold_test_ents), len(test_tok),
                              warmup_fn=lambda: model.predict(test_tok[:20], gold_test_ents[:20]))
        cost = {"train_time_s": train_time, "infer_ms_per_sentence": ms, "model_size_mb": size_mb,
                "load_time_s": load_s, **{f"train_{k}": v for k, v in model.train_info.items()}}
        settings = [("gold_entities", {s: [r["entities"] for r in data[s]] for s in ("dev", "test")})]
        if ner_preds is not None:
            settings.append((f"predicted_entities({best_ner})",
                             {s: strip_conf(ner_preds[s]) for s in ("dev", "test")}))
        else:
            rows.append({**base, "setting": "predicted_entities", "status": "BLOCKED",
                         "reason": "no NER model finished"})
        for setting, ents in settings:
            row = {**base, "setting": setting, "status": "OK", **cost}
            for split, recs in (("dev", dev), ("test", test)):
                pred = model.predict([r["tokens"] for r in recs], ents[split])
                s = relation_scores([r["relations"] for r in recs], strip_conf(pred))
                row[f"{split}_P"], row[f"{split}_R"] = s["micro"]["precision"], s["micro"]["recall"]
                row[f"{split}_microF1"], row[f"{split}_macroF1"] = s["micro"]["f1"], s["macro_f1"]
                for lab, v in s["per_label"].items():
                    per_rel.append({"model": name, "setting": setting, "split": split,
                                    "relation": lab, "P": v["precision"], "R": v["recall"],
                                    "F1": v["f1"], "gold": v["n_gold"], "pred": v["n_pred"]})
                log(format_scores(f"  {name} [{setting}][{split}]", s))
            rows.append(row)
    except EmbeddingUnavailable as exc:
        rows.append({**base, "setting": "all", "status": "BLOCKED", "reason": str(exc)[:300]})
    except Exception as exc:
        rows.append({**base, "setting": "all", "status": "BLOCKED",
                     "reason": f"{exc.__class__.__name__}: {exc}"[:300]})
        log(traceback.format_exc())
    return rows, per_rel


# ------------------------------------------------------------------ main
def run(data_dir=DATA_DIR, models_dir=MODELS_DIR, out_dir=RESULTS_DIR,
        ner_names=None, re_names=None, max_train_sentences=None) -> int:
    seed_everything()
    data_dir, models_dir, out_dir = Path(data_dir), Path(models_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_lines = []

    def log(msg):
        print(msg, flush=True)
        log_lines.append(msg)

    synthetic = "fixtures" in str(data_dir)
    status = {"started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "data_dir": str(data_dir), "synthetic_fixture": synthetic,
              "python": platform.python_version(), "machine": platform.platform(),
              "seed": SEED, "stages": {}}
    try:
        data = load_all(data_dir, verbose=True)
    except DatasetMissingError as exc:
        status["stages"] = {s: "BLOCKED: SciERC files missing" for s in ("ner", "re", "benchmark")}
        (out_dir / "run_status.json").write_text(json.dumps(status, indent=2))
        print(exc)
        return 2

    if max_train_sentences:
        rng = random.Random(SEED)
        data["train"] = rng.sample(data["train"], min(max_train_sentences, len(data["train"])))
        status["train_subset_sentences"] = len(data["train"])
        log(f"Using a seeded subset of {len(data['train'])} training sentences")
    if synthetic:
        log("!! " + SYNTH_BANNER)

    # ---- candidate recall (separate from model quality)
    cands, cand_rows = {}, []
    for split in ("dev", "test"):
        toks = [r["tokens"] for r in data[split]]
        gold = [r["entities"] for r in data[split]]
        cands[split] = generate_candidates(toks, use_noun_chunks=True)
        windows_only = generate_candidates(toks, use_noun_chunks=False)
        for setting, c in (("noun_chunks+windows", cands[split]), ("windows_only", windows_only)):
            cand_rows.append({"split": split, "generator": setting, **candidate_recall(gold, c)})
    write_csv(out_dir / "candidate_recall.csv", cand_rows)
    log(md_table(cand_rows, ["split", "generator", "candidate_recall", "covered", "gold_spans",
                             "candidates"]))

    # ---- Stage 3: NER
    ner_rows, ner_type_rows, ner_preds = [], [], {}
    for name in ner_names or NER_MODEL_NAMES:
        log(f"\n== NER {name}")
        row, scores, preds = run_ner(name, data, cands, models_dir, log)
        ner_rows.append(row)
        if scores:
            ner_preds[name] = preds
            for split, s in scores.items():
                for lab, v in s["per_label"].items():
                    ner_type_rows.append({"model": name, "split": split, "type": lab,
                                          "P": v["precision"], "R": v["recall"], "F1": v["f1"],
                                          "gold": v["n_gold"], "pred": v["n_pred"]})
    ok_ner = [r for r in ner_rows if r["status"] == "OK"]
    best_ner = max(ok_ner, key=lambda r: r["dev_F1"])["model"] if ok_ner else None
    status["stages"]["ner"] = "OK" if ok_ner else "BLOCKED"
    status["best_ner_by_dev_F1"] = best_ner
    write_csv(out_dir / "ner_results.csv", ner_rows)
    write_csv(out_dir / "ner_per_type.csv", ner_type_rows)

    # ---- Stage 4: RE
    re_rows, re_rel_rows = [], []
    d_ok = any(r["model"] == "D_emb_lr" and r["status"] == "OK" for r in ner_rows)
    for name in re_names or RE_MODEL_NAMES:
        log(f"\n== RE {name}")
        if name == "RE_emb_lr" and not d_ok:
            re_rows.append({"model": name, "setting": "all", "status": "BLOCKED",
                            "reason": "embedding model unavailable (NER model D did not run)"})
            log("  BLOCKED - depends on D")
            continue
        rows, per_rel = run_re(name, data, ner_preds.get(best_ner), best_ner, models_dir, log)
        re_rows += rows
        re_rel_rows += per_rel
    ok_e2e = [r for r in re_rows if r["status"] == "OK" and r["setting"].startswith("predicted")]
    best_re = max(ok_e2e, key=lambda r: r["dev_microF1"])["model"] if ok_e2e else None
    status["stages"]["re"] = "OK" if any(r["status"] == "OK" for r in re_rows) else "BLOCKED"
    status["best_re_by_dev_end_to_end_F1"] = best_re
    write_csv(out_dir / "re_results.csv", re_rows)
    write_csv(out_dir / "re_per_relation.csv", re_rel_rows)

    # ---- Stage 5: benchmark table + plot
    bench = []
    for r in ner_rows:
        bench.append({"task": "NER", "model": r["model"], "status": r["status"],
                      "train_time_s": r.get("train_time_s"),
                      "infer_ms_per_sentence": r.get("infer_ms_per_sentence"),
                      "model_size_mb": r.get("model_size_mb"), "load_time_s": r.get("load_time_s"),
                      "dev_F1": r.get("dev_F1"), "test_P": r.get("test_P"), "test_R": r.get("test_R"),
                      "test_F1": r.get("test_F1"), "peak_ram_mb": "not measured",
                      "note": r.get("reason", "")})
    for r in re_rows:
        bench.append({"task": f"RE [{r.get('setting')}]", "model": r["model"], "status": r["status"],
                      "train_time_s": r.get("train_time_s"),
                      "infer_ms_per_sentence": r.get("infer_ms_per_sentence"),
                      "model_size_mb": r.get("model_size_mb"), "load_time_s": r.get("load_time_s"),
                      "dev_F1": r.get("dev_microF1"), "test_P": r.get("test_P"),
                      "test_R": r.get("test_R"), "test_F1": r.get("test_microF1"),
                      "peak_ram_mb": "not measured", "note": r.get("reason", "")})
    write_csv(out_dir / "benchmark.csv", bench)
    plot_tradeoff(bench, out_dir / "f1_vs_inference.png", synthetic)
    status["stages"]["benchmark"] = "OK"
    peak_rss = peak_rss_mb()
    status["process_peak_rss_mb_whole_run"] = (
        round(peak_rss, 1) if peak_rss is not None else "unavailable on this platform")

    if best_ner and best_re:
        (models_dir / "pipeline.json").write_text(json.dumps({
            "ner": best_ner, "re": best_re, "selected_on": "dev",
            "trained_on": str(data_dir), "synthetic_fixture": synthetic,
            "created": status["started"]}, indent=2))
    write_report(out_dir, status, ner_rows, re_rows, bench, cand_rows, synthetic)
    (out_dir / "run_status.json").write_text(json.dumps(status, indent=2))
    (out_dir / "train_log.txt").write_text("\n".join(log_lines) + "\n")
    log(f"\nresults written to {out_dir}")
    return 0


def plot_tradeoff(bench, path: Path, synthetic: bool):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pts = [b for b in bench if b["status"] == "OK" and b["test_F1"] is not None]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for b in pts:
        marker = "o" if b["task"] == "NER" else ("s" if "gold" in b["task"] else "^")
        ax.scatter(b["infer_ms_per_sentence"], b["test_F1"], marker=marker, s=60)
        label = b["model"] + ("" if b["task"] == "NER" else (" (gold ents)" if "gold" in b["task"]
                                                              else " (end-to-end)"))
        ax.annotate(label, (b["infer_ms_per_sentence"], b["test_F1"]), fontsize=8,
                    xytext=(4, 4), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("inference time per sentence (ms, warm, log scale)")
    ax.set_ylabel("test micro F1")
    title = "Quality vs inference cost (o = NER, s = RE gold entities, ^ = RE end-to-end)"
    ax.set_title(("[SYNTHETIC FIXTURE] " if synthetic else "") + title, fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_report(out_dir, status, ner_rows, re_rows, bench, cand_rows, synthetic):
    parts = ["# Results\n"]
    if synthetic:
        parts.append(f"> **{SYNTH_BANNER}**\n")
    parts.append(f"Data: `{status['data_dir']}` | seed {status['seed']} | Python {status['python']} "
                 f"| {status['machine']}\n")
    if status.get("train_subset_sentences"):
        parts.append(f"Training subset: {status['train_subset_sentences']} sentences (seeded).\n")
    parts.append("## Candidate recall (gold spans covered by the candidate generator)\n")
    parts.append(md_table(cand_rows, ["split", "generator", "candidate_recall", "covered",
                                      "gold_spans"]) + "\n")
    parts.append("## NER (exact span + type match, micro)\n")
    parts.append(md_table(ner_rows, ["model", "status", "dev_P", "dev_R", "dev_F1", "test_P",
                                     "test_R", "test_F1", "test_macroF1", "reason"]) + "\n")
    parts.append(f"Best NER on dev: **{status.get('best_ner_by_dev_F1')}**. "
                 "Per-type scores: `ner_per_type.csv`.\n")
    parts.append("## Relation extraction\n")
    parts.append("Setting `gold_entities` is NOT end-to-end: it assumes perfect NER. "
                 "Only `predicted_entities(...)` rows are end-to-end.\n")
    parts.append(md_table(re_rows, ["model", "setting", "status", "dev_microF1", "test_P",
                                    "test_R", "test_microF1", "test_macroF1", "reason"]) + "\n")
    parts.append("Per-relation scores: `re_per_relation.csv`.\n")
    parts.append("## Cost benchmark\n")
    parts.append(md_table(bench, ["task", "model", "status", "train_time_s",
                                  "infer_ms_per_sentence", "model_size_mb", "load_time_s",
                                  "test_F1", "peak_ram_mb"]) + "\n")
    parts.append("`infer_ms_per_sentence`: warm, single process, test split; NER timing includes "
                 "candidate generation (spaCy parse). RE timing is measured once, with gold "
                 "entities, and repeated on its end-to-end row; end-to-end cost per sentence = "
                 "NER time + RE time. `load_time_s`: joblib load of the saved "
                 "model (cold-start proxy). Peak RAM per model: not measured; whole-run process "
                 f"peak RSS = {status.get('process_peak_rss_mb_whole_run')} MB.\n")
    (out_dir / "results.md").write_text("\n".join(parts))
    (out_dir / "benchmark.md").write_text(parts[0] + ("\n" + parts[1] if synthetic else "") +
                                          "\n" + "\n".join(parts[-3:]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--models-dir", default=str(MODELS_DIR))
    ap.add_argument("--out-dir", default=str(RESULTS_DIR))
    ap.add_argument("--ner", nargs="*", choices=NER_MODEL_NAMES)
    ap.add_argument("--re", nargs="*", choices=RE_MODEL_NAMES)
    ap.add_argument("--max-train-sentences", type=int, default=None)
    a = ap.parse_args(argv)
    if a.max_train_sentences is not None and a.max_train_sentences < 10:
        ap.error("--max-train-sentences must be >= 10")
    return run(a.data_dir, a.models_dir, a.out_dir, a.ner, a.re, a.max_train_sentences)


if __name__ == "__main__":
    raise SystemExit(main())
