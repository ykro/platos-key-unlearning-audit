# Poisoned Keys or Erased Weights? Gradient-Free Auditing of LLM Unlearning

Code, datasets, and experimental results for **Poisoned Keys or Erased Weights? Gradient-Free Auditing of LLM Unlearning**.

## Repository Layout

- `src/` — Core implementation of Procrustes key alignment, hidden-state intervention hooks, and auditing metrics.
- `scripts/` — Data preparation (`prepare_data.py`), audit runners (`run_audit_shard.py`, `run_exp456_shard.py`, `run_exp7_crossmodel_ceiling.py`), verification (`verify_unlearning_audit.py`), and figure generation (`make_figures.py`).
- `configs/` — Experiment configuration files.
- `data/` — Benchmark datasets (`tofu_kv.jsonl`, `wmdp_kv.jsonl`, and supporting splits).
- `results/` — Aggregated JSON metrics across Track A (WMDP), Track B (TOFU), v2, v3 ceiling/relearning runs, `verification_report.json`, `summary_report.md`, and generated figures.
- `tests/` — Unit tests for alignment and intervention routines.

## Large Cached Activation Files

Raw donor hidden-state tensor caches (`donor_full_all16_states.pt`, 50 MB; `donor_full_span_states.pt`, 754 MB) are excluded from Git to keep the repository lightweight. Re-run `scripts/run_exp456_shard.py` to regenerate them from the open checkpoints.

## Quick Verification

```bash
python3 -m pytest tests/
python3 scripts/verify_unlearning_audit.py
```

## License

- Code: MIT License (`LICENSE`)
- Data and results: CC BY 4.0 (`DATA_LICENSE`)
