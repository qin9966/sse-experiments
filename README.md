# SSE Experiments: Structure–Scheduling–Evolution

Code and archived results for the paper
*The Conditional Value of Structure, Scheduling, and Evolution: Controlled Experiments and
Mechanistic Evidence from a Synthetic Environment*.

The repository implements a deterministic synthetic environment with a capability graph,
dependency-constrained task chains, explicit budgets, and controllable observation channels,
plus pre-registered confirmatory experiments with one-shot held-out splits.

## What the paper reports

| Claim | Verdict | Key numbers |
|---|---|---|
| H1: adaptive scheduling has independent value | supported | +0.0987 vs fixed; +0.0383 vs cost-aware (below threshold) |
| H2: scheduling value under drift | unsupported (direction) | interaction −0.0014 (α shift), −0.1242 (cue drift) |
| H5-A: static observation quality | supported | ΔJ +0.1645 → +0.0146 → −0.0880 (trend +0.1262) |
| H5-B: budget amplifies observation dependence | supported | interaction +0.0504; effect 0.117 → 0.167 |
| H4: capability expansion vs utilization | conditional | +0.1986 on affected stratum; ~20% realized |
| H3: three-way interaction | unsupported | test7/test9 below threshold |
| E: five feedback families | unsupported (line closed) | test13 C−B = −0.0065 |
| H5-C: capability count | inconclusive (invalid) | all ΔJ negative; baseline gate unmet |

These are bounded claims about a synthetic environment, not claims about real LLM agents.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m unittest discover -s tests -v           # 86 tests
python scripts/verify_paper_numbers.py            # 88 numeric checks, expect failures 0
python scripts/phase0/validate_configs.py         # config schema validation
```

## Layout

```
sse/            environment, capability space, schedulers, evolution operators, metrics
configs/        environment / baselines / experiments (pre-registered blocks)
scripts/        per-experiment runners, audits, numeric verification, docx builder
tests/          contract tests, environment acceptance, mechanism unit tests
results/        archived JSON for every confirmatory run (append-only)
docs/           design notes, result index, ledger, arXiv source
reports/        confirmatory reports
```

## Reproducing a confirmatory experiment

```bash
python scripts/phase_h2.py --split test11 --seeds 20
python scripts/phase_h4.py --split test10 --seeds 20
python scripts/h5_run.py --split test14 --seeds 24
python scripts/h5b_run.py --split test15 --seeds 18
```

Splits are one-shot: rerun outputs must use `--out` and be labelled as reproduction, not new
evidence.

## Citation

See `CITATION.cff`.

## License

MIT.

## Paper

The manuscript is available as arXiv:XXXX.XXXXX. This repository contains code, configurations and archived results only; LaTeX sources and Word versions are distributed with the arXiv submission and are intentionally not duplicated here.
