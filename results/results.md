# Results

Data: `C:\Users\Hasdeep Singh\OneDrive\Desktop\sciie-lightweight\data\scierc` | seed 42 | Python 3.14.2 | Windows-11-10.0.26200-SP0

## Candidate recall (gold spans covered by the candidate generator)

| split | generator | candidate_recall | covered | gold_spans |
|---|---|---|---|---|
| dev | noun_chunks+windows | 0.962 | 780 | 811 |
| dev | windows_only | 0.962 | 780 | 811 |
| test | noun_chunks+windows | 0.974 | 1641 | 1685 |
| test | windows_only | 0.974 | 1641 | 1685 |

## NER (exact span + type match, micro)

| model | status | dev_P | dev_R | dev_F1 | test_P | test_R | test_F1 | test_macroF1 | reason |
|---|---|---|---|---|---|---|---|---|---|
| A_tfidf_lr | OK | 0.609 | 0.448 | 0.516 | 0.561 | 0.418 | 0.479 | 0.471 |  |
| B_tfidf_svm | OK | 0.523 | 0.481 | 0.501 | 0.507 | 0.456 | 0.480 | 0.481 |  |
| C_crf | OK | 0.561 | 0.477 | 0.516 | 0.541 | 0.443 | 0.487 | 0.493 |  |
| D_emb_lr | OK | 0.065 | 0.189 | 0.097 | 0.057 | 0.165 | 0.085 | 0.078 |  |

Best NER on dev: **A_tfidf_lr**. Per-type scores: `ner_per_type.csv`.

## Relation extraction

Setting `gold_entities` is NOT end-to-end: it assumes perfect NER. Only `predicted_entities(...)` rows are end-to-end.

| model | setting | status | dev_microF1 | test_P | test_R | test_microF1 | test_macroF1 | reason |
|---|---|---|---|---|---|---|---|---|
| RE_tfidf_lr | gold_entities | OK | 0.417 | 0.340 | 0.630 | 0.442 | 0.411 |  |
| RE_tfidf_lr | predicted_entities(A_tfidf_lr) | OK | 0.160 | 0.140 | 0.143 | 0.141 | 0.138 |  |
| RE_tfidf_svm | gold_entities | OK | 0.447 | 0.485 | 0.463 | 0.474 | 0.452 |  |
| RE_tfidf_svm | predicted_entities(A_tfidf_lr) | OK | 0.173 | 0.204 | 0.103 | 0.137 | 0.142 |  |
| RE_emb_lr | gold_entities | OK | 0.110 | 0.068 | 0.319 | 0.113 | 0.098 |  |
| RE_emb_lr | predicted_entities(A_tfidf_lr) | OK | 0.053 | 0.031 | 0.077 | 0.044 | 0.036 |  |

Per-relation scores: `re_per_relation.csv`.

## Cost benchmark

| task | model | status | train_time_s | infer_ms_per_sentence | model_size_mb | load_time_s | test_F1 | peak_ram_mb |
|---|---|---|---|---|---|---|---|---|
| NER | A_tfidf_lr | OK | 13.259 | 5.019 | 5.174 | 0.305 | 0.479 | not measured |
| NER | B_tfidf_svm | OK | 7.709 | 5.191 | 2.430 | 0.309 | 0.480 | not measured |
| NER | C_crf | OK | 6.697 | 0.718 | 0.738 | 0.015 | 0.487 | not measured |
| NER | D_emb_lr | OK | 395.385 | 291.888 | 0.011 | 0.010 | 0.085 | not measured |
| RE [gold_entities] | RE_tfidf_lr | OK | 5.540 | 0.518 | 3.547 | 0.243 | 0.442 | not measured |
| RE [predicted_entities(A_tfidf_lr)] | RE_tfidf_lr | OK | 5.540 | 0.518 | 3.547 | 0.243 | 0.141 | not measured |
| RE [gold_entities] | RE_tfidf_svm | OK | 4.204 | 0.534 | 2.408 | 0.243 | 0.474 | not measured |
| RE [predicted_entities(A_tfidf_lr)] | RE_tfidf_svm | OK | 4.204 | 0.534 | 2.408 | 0.243 | 0.137 | not measured |
| RE [gold_entities] | RE_emb_lr | OK | 126.817 | 51.647 | 0.013 | 0.018 | 0.113 | not measured |
| RE [predicted_entities(A_tfidf_lr)] | RE_emb_lr | OK | 126.817 | 51.647 | 0.013 | 0.018 | 0.044 | not measured |

`infer_ms_per_sentence`: warm, single process, test split; NER timing includes candidate generation (spaCy parse). RE timing is measured once, with gold entities, and repeated on its end-to-end row; end-to-end cost per sentence = NER time + RE time. `load_time_s`: joblib load of the saved model (cold-start proxy). Peak RAM per model: not measured; whole-run process peak RSS = unavailable on this platform MB.
