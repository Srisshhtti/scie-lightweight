# results/

Empty of SciERC results at delivery: the dataset was not available in the build
environment. `run_status.json` is the real record of running `python -m src.benchmark`
there (all stages BLOCKED: SciERC files missing).

After you add the data and run:

```bash
python -m src.eda          # -> results/eda/
python -m src.benchmark    # -> results/results.md, benchmark.csv/.md, f1_vs_inference.png, ...
```

`results.md` is the file to read first.
