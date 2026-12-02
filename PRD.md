# PRD — Lightweight Scientific Entity and Relation Extraction

## Goal
A CPU-only prototype that extracts scientific entities and relations from abstracts,
plus a benchmark comparing lightweight models on quality **and** cost.

## Users
Student researcher (project owner), project evaluators, anyone who wants a quick
extractor without a GPU.

## Requirements
| ID | Requirement | Where |
|---|---|---|
| R1 | Load official SciERC splits; verify span index mode; unit-tested conversion | `src/data.py`, `tests/test_data.py` |
| R2 | EDA plots: entity labels, relation labels, sentence lengths, entities/sentence, split sizes | `src/eda.py` → `results/eda/` |
| R3 | NER models A–D, exact-match micro P/R/F1, per-type F1, candidate recall | `src/ner_models.py`, `src/benchmark.py` |
| R4 | RE with NONE class + class weighting; gold-entity and predicted-entity settings reported separately; micro/macro/per-relation | `src/re_models.py`, `src/benchmark.py` |
| R5 | Cost: train time, warm ms/sentence, model size, load time; CSV + Markdown + F1-vs-latency plot | `src/benchmark.py` → `results/` |
| R6 | Flask demo: `POST /extract` JSON, Bootstrap UI, loading/empty/error states, input limits, models loaded once, clear "train first" state | `app/` |
| R7 | Never fabricate data or metrics; failures recorded as BLOCKED | everywhere |

## Non-goals
Neural network training, GPU use, paid APIs, coreference, cross-sentence relations,
semantic routing.

## Constraints
Python 3.10/3.11, CPU only, fixed seed (42), no tuning on test.

## Acceptance
- `pytest` passes.
- `python -m src.benchmark` on real SciERC writes `results/results.md` with every
  model either scored or marked BLOCKED with a reason.
- The demo returns real model output or an explicit "train the models first" error.
