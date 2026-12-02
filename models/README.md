# models/

Trained models are written here by `python -m src.benchmark`:

- `ner_<name>.joblib`, `re_<name>.joblib` — one per model that trained
- `pipeline.json` — the NER and RE models chosen on the DEV split; the Flask app loads these
- `cache/` — cached sentence embeddings (only if model D runs)

No models are shipped: they must be trained on real SciERC on your machine.
