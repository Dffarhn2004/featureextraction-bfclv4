# CARE — BFCL V4 Feature Extraction (Phase 1)

Reproducible pre-routing feature extraction (X), with no candidate LLM execution, outcome labeling, or supervised ML training.

## Setup

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -q
python scripts/extract_features.py
```

This downloads and audits 13 BFCL V4 single-turn JSONL files from pinned Gorilla commit `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8`, writes SHA256 manifest, extracts structural features and multilingual sentence embeddings, and joins them one-to-one by task ID. An internet connection is needed for initial downloads.

Outputs are stored in `datasets/processed`, `datasets/metadata`, and `reports`, not committed, and should be regenerated using the source commit. Use `--skip-semantic` for a partial-only structural run.

**Scientific status:** no full dataset run or embedding run has been verified yet. Near-duplicate detection, proper language/truncation audit, and embedding model revision pinning remain outstanding. Do not present the outputs as final validated X until completed. Metadata columns category, filename and task ID must never be used as predictive features. The token count proxy is not an LLM tokenizer count.

See `reports/feature_specification.md`.
