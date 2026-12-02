# Lightweight Scientific Entity and Relation Extraction using NLP

CPU-only prototype that compares lightweight ML approaches for scientific named
entity recognition (NER) and relation extraction (RE) on **SciERC**, measuring both
**quality** (P/R/F1) and **cost** (training time, inference time, model size), and
serves the best pipeline through a small Flask + Bootstrap demo.

> **Status at delivery: code complete and tested; SciERC results BLOCKED.**
> The SciERC files were not available in the build environment (not attached, and
> the official host and Hugging Face were unreachable). No SciERC numbers are
> reported anywhere in this project. Run the commands below on your machine to
> produce them.

---

## 1. Architecture

```
SciERC JSON ──► src/data.py ──► sentence records (sentence-level spans, exclusive end)
                                   │
          ┌────────────────────────┼─────────────────────────┐
          ▼                        ▼                         ▼
     src/eda.py           NER (src/ner_models.py)      RE (src/re_models.py)
   plots + stats     A/B/D: candidate spans            ordered entity pairs
                       (noun chunks + 1-6 token        → [E1]..[/E1]..[E2]..[/E2]
                        windows) → classifier with       TF-IDF + type/distance
                        NOT-ENTITY → greedy decode       features → LR / LinearSVC
                     C: BIO CRF                          with NONE class (balanced)
                                   │                         │
                                   └──────► src/benchmark.py ◄┘
                          train · evaluate (dev + test) · time · size · pick best on DEV
                                   │
                    results/*.csv, *.md, f1_vs_inference.png ; models/*.joblib + pipeline.json
                                   │
                         src/pipeline.py ──► app/app.py (Flask: GET /, POST /extract)
```

| File | Role |
|---|---|
| `src/config.py` | seed, paths, label sets, limits |
| `src/data.py` | loader, index-mode detection, conversion, `--inspect` |
| `src/features.py` | candidates, span/CRF/pair features, cached embedding encoder |
| `src/ner_models.py` | NER A (TF-IDF+LR), B (TF-IDF+LinearSVC), C (CRF), D (MiniLM+LR) |
| `src/re_models.py` | pair classifier: RE_tfidf_lr, RE_tfidf_svm, RE_emb_lr |
| `src/evaluate.py` | exact-match micro/macro/per-label P/R/F1, candidate recall |
| `src/benchmark.py` | Stages 3–5 runner, writes all results |
| `src/pipeline.py` | raw text → entities + relations (char offsets, confidences) |
| `src/eda.py` | Stage 2 plots + summary |
| `app/` | Flask demo |
| `tests/` | unit + integration tests (synthetic fixture only) |

**Evaluation protocol**
- NER: entity correct iff start, end **and** type match exactly. Micro P/R/F1 plus per-type F1.
- Candidate recall (share of gold spans the candidate generator proposes) is reported
  **separately**; it is an upper bound on recall for A/B/D.
- RE: relation correct iff head span, tail span and label match (direction matters;
  entity types not required). Micro F1, macro F1 over relation types, per-relation.
- RE is reported in two settings that must not be mixed up:
  1. `gold_entities` — assumes perfect NER (**not end-to-end**),
  2. `predicted_entities(<best NER>)` — end-to-end.
- Best NER = highest **dev** F1; best RE = highest **dev** end-to-end F1. Test is only reported.

---

## 2. Dataset setup

See `data/README.md`. In short:

```bash
# from https://nlp.cs.washington.edu/sciIE/  →  sciERC_processed.tar.gz
tar -xzf sciERC_processed.tar.gz
cp processed_data/json/{train,dev,test}.json data/scierc/
python -m src.data --inspect
```

If the files are missing, every script stops with a message saying exactly which
files to put where. The dataset is not bundled.

---

## 3. Install (macOS / Apple silicon, CPU only)

```bash
cd sciie-lightweight
python3.11 -m venv .venv          # 3.10 also supported; install via `brew install python@3.11` if needed
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt   # includes the spaCy model en_core_web_sm 3.8.0
python -c "import spacy; spacy.load('en_core_web_sm'); print('spaCy OK')"

# optional, for model D and RE_emb_lr (downloads all-MiniLM-L6-v2 on first use, ~90 MB)
pip install -r requirements-embeddings.txt
```

Linux/Windows: same commands (`.venv\Scripts\activate` on Windows).
If the spaCy model can't be installed, the code falls back to token windows only
(candidate recall will drop; the README results should say so).

---

## 4. Commands for each stage

| Stage | Command | Output |
|---|---|---|
| 1 Data + tests | `python -m src.data --inspect` and `pytest tests/test_data.py` | console |
| 2 EDA | `python -m src.eda` | `results/eda/*.png`, `eda_summary.{json,md}` |
| 3–5 NER, RE, benchmark | `python -m src.benchmark` | `results/results.md`, `benchmark.{csv,md}`, `ner_results.csv`, `ner_per_type.csv`, `re_results.csv`, `re_per_relation.csv`, `candidate_recall.csv`, `f1_vs_inference.png`, `run_status.json`, `train_log.txt`; `models/*.joblib`, `models/pipeline.json` |
| subset (slow machine) | `python -m src.benchmark --max-train-sentences 800` | same, flagged in `results.md` |
| only some models | `python -m src.benchmark --ner A_tfidf_lr C_crf --re RE_tfidf_lr` | same |
| CLI inference | `python -m src.pipeline "We propose ..."` | JSON |
| 6 Demo | `python -m app.app` → http://127.0.0.1:5001 | web page |
| 7 Tests | `pytest -q` | |

Port 5001 is used because macOS reserves 5000 for AirPlay. Override with `PORT=8000 python -m app.app`.

**API**

```bash
curl -X POST http://127.0.0.1:5001/extract -H 'Content-Type: application/json' \
     -d '{"text": "We propose a graph-based parser for dependency parsing."}'
```

Returns `{"entities": [{id, text, type, confidence, start_char, end_char, sentence, token_span}],
"relations": [{head, head_text, tail, tail_text, label, confidence, sentence}], "meta": {...}}`.
Errors: 400 bad input, 413 text > 5000 chars / body > 64 KB, 503 models not trained.

---

## 5. Results (real)

**BLOCKED — SciERC was not available in the build environment.** No numbers are
filled in, by design. After running `python -m src.benchmark` on your machine,
copy the tables from `results/results.md` here.

| Model | Task | dev F1 | test P | test R | test F1 | train s | ms/sentence | size MB |
|---|---|---|---|---|---|---|---|---|
| A TF-IDF + LR | NER | BLOCKED | | | | | | |
| B TF-IDF + LinearSVC | NER | BLOCKED | | | | | | |
| C CRF | NER | BLOCKED | | | | | | |
| D MiniLM + LR | NER | BLOCKED (also no model download here) | | | | | | |
| RE TF-IDF + LR | RE, gold entities | BLOCKED | | | | | | |
| RE TF-IDF + LR | RE, end-to-end | BLOCKED | | | | | | |
| RE TF-IDF + LinearSVC | RE, gold / end-to-end | BLOCKED | | | | | | |
| RE MiniLM + LR | RE | BLOCKED (depends on D) | | | | | | |

Runtime expectation (not a result): a SciERC-*sized* synthetic run (≈1.85k train
sentences of ≈24 tokens) took about 1 minute end to end on a 2-vCPU Linux container
with ~0.7 GB peak RAM. Real SciERC has a much larger vocabulary, so expect several
minutes; an 8 GB M2 should be fine. Use `--max-train-sentences` if it is too slow.

---

## 6. Completed vs BLOCKED

| Part | Status | Notes |
|---|---|---|
| Stage 1 structure, loader, conversion tests | ✅ done | index-mode detection tested on hand-made docs in both modes |
| Stage 2 EDA script | ✅ code done and run on fixture · ⛔ SciERC plots BLOCKED | needs data |
| Stage 3 NER A, B, C | ✅ code done and run on fixture · ⛔ SciERC scores BLOCKED | needs data |
| Stage 3 NER D (MiniLM) | ⛔ BLOCKED | code shipped; `sentence-transformers` + model download unavailable here; code path tested with a stub encoder |
| Stage 4 RE (LR, LinearSVC; gold + predicted) | ✅ code done and run on fixture · ⛔ SciERC scores BLOCKED | |
| Stage 4 RE embedding | ⛔ BLOCKED | depends on D |
| Stage 5 benchmark | ✅ code done and run on fixture · ⛔ SciERC numbers BLOCKED | peak RAM per model: not measured |
| Stage 6 Flask demo | ✅ done | shows "train the models first" until real models exist |
| Stage 7 docs + tests | ✅ done | see below |
| Notebook | not added | spec: only after everything else is done |
| Semantic routing | skipped | spec: only after Stages 1–8 are fully done |

`results/run_status.json` records the BLOCKED state from running `python -m src.benchmark`
without data. The synthetic fixture was only ever run into a scratch folder; no
fixture output is in `results/` or `models/`.

## 7. Tests

`pytest -q` → **43 passed** in the build environment (Python 3.11.17, Linux, CPU).

- `test_data.py` (11): index-mode detection, document→sentence conversion, exclusive ends,
  unknown labels, bad spans, missing-data message.
- `test_evaluate.py` (7): hand-computed P/R/F1, exact match, macro F1, candidate recall.
- `test_models.py` (13): candidates, BIO round-trip and nesting, greedy decode, markers,
  every NER/RE model trains and predicts, empty input, embedding path via stub encoder.
- `test_app.py` (12): missing-model page/503, validation (400/413), schema, and a full
  train→serve run on the synthetic fixture.

All model tests use `tests/fixtures/mini_scierc/`, a **synthetic** template dataset.
They check that the code runs, not how well it works.

---

## 8. Limitations

- **No SciERC results yet** (see above).
- Candidate spans are capped at 6-token windows plus spaCy noun chunks (≤15 tokens);
  longer gold entities cannot be found. Candidate recall quantifies this.
- Training keeps all gold spans but only 10 NOT-ENTITY candidates per gold span
  (seeded) to keep CPU training fast; this shifts the classifier's prior.
- Greedy decoding forbids overlapping predictions, so nested SciERC entities can't
  all be predicted by A/B/D.
- CRF (C) uses flat BIO tags: overlapping/nested gold entities are dropped from its
  training labels (count in `train_log.txt`, field `nested_or_overlapping_dropped`).
- RE only considers pairs inside one sentence (SciERC relations are intra-sentence),
  caps at 40 entities per sentence, and ignores coreference.
- No hyperparameter tuning (defaults, C = 1.0). Tuning, if added, must use dev.
- LinearSVC "confidence" is a softmax over margins, not a calibrated probability.
- The demo uses spaCy tokenisation (hyphenated words re-joined); SciERC uses a
  different tokeniser, so demo output can differ slightly from benchmark behaviour.
- Peak RAM per model is not measured (only whole-run process peak).

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `SciERC dataset not found` | put `train.json`, `dev.json`, `test.json` in `data/scierc/` |
| `OverflowError: Python int too large to convert to C ssize_t` when loading spaCy | `pip install preshed==3.0.10 murmurhash==1.0.13` (pinned in requirements) |
| `Can't find model 'en_core_web_sm'` | `pip install -r requirements.txt` again, or `python -m spacy download en_core_web_sm` |
| `python-crfsuite` fails to build on Mac | `xcode-select --install`, then reinstall; or use Python 3.11 (wheels available) |
| Page says "Train the models first" | run `python -m src.benchmark`, then restart the app |
| Port in use | `PORT=8000 python -m app.app` |
| Training too slow | `--max-train-sentences 800` and/or `--ner A_tfidf_lr C_crf` |
| D is BLOCKED on your machine | `pip install -r requirements-embeddings.txt` and allow the ~90 MB model download |
| `ConvergenceWarning` from LinearSVC | harmless for a prototype; noted in log |

## 10. Viva questions

1. **Why classify candidate spans instead of tagging tokens for A/B/D?**
   Span classification can score any span, including ones that overlap, and features
   can use the whole span (char n-grams, length, noun-chunk flag). The cost is that
   recall is capped by the candidate generator, which is why candidate recall is
   reported separately from model recall.

2. **Why is there a NOT-ENTITY / NONE class, and why subsample or weight it?**
   Most candidate spans and entity pairs are not entities/relations. Without an
   explicit negative class the model would have to label everything. Because
   negatives dominate, NER subsamples them (10 per gold span) and RE uses
   `class_weight="balanced"` so minority relations aren't ignored.

3. **What is the difference between the gold-entity and predicted-entity RE scores?**
   Gold-entity RE assumes perfect NER, so it measures only the relation classifier.
   Predicted-entity RE uses the best NER's output, so NER errors propagate; only this
   one describes the end-to-end system.

4. **Why choose models on dev and not on test?**
   Choosing on test leaks test information into the model choice, so the reported
   test score becomes optimistic. Dev is for decisions; test is for the final report.

5. **What does exact-match micro F1 mean and why does it penalise near misses?**
   Every predicted entity is a TP only if its start, end and type all equal a gold
   entity; counts are pooled across all types, then P = TP/pred, R = TP/gold,
   F1 = 2PR/(P+R). Predicting "parser" when gold is "graph-based parser" counts as
   one false positive and one false negative.
