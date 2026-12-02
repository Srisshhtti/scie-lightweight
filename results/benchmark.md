# Results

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
