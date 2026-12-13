# Data availability

This repository ships the **archived JSON results** needed to verify every number in the paper.
Large per-task logs (`runs*.csv`, ~61 MB) are **not** tracked by git; they are attached to the
GitHub Release `v1.0.0` (and mirrored on Zenodo if a DOI is minted).

## What is here

| Path | Content |
|---|---|
| `results/**/*.json` | per-experiment statistics, contrasts, power calculations, audit output |
| `results/paper-check.json` | output of the 88-item numerical audit |
| `reports/*.md` | confirmatory reports, including negative results |
| `docs/results-index.md` | the unique index of all 15 experiments (split, seeds, thresholds, verdicts) |

## What is not here

- `results/**/runs*.csv`: raw per-task logs. Download from the Release asset `runs-csv-v1.0.zip`.
- `docs/*.docx`, root `*.docx`: internal review documents, not part of the public release.

## Verification

```bash
python scripts/verify_paper_numbers.py   # expected: checked 88 values; failures 0
```

The audit recomputes every number in the paper from the archived JSON and exits non-zero on any
mismatch. It does not require the raw CSV logs.
