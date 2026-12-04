# Sampler and guidance comparison

These two runs produced the sampler and guidance results in Week 9 slides 14–15. Both ran on an Apple M2 Pro (macOS 26.3.1) on 5 November 2026. They used the Q4 checkpoint at `f69aa0b43285d0db24695ba68faabbdb1a0ad016`, the five benchmark prompts, seed 42, one repeat, 512 × 512 resolution, guidance 3.5, MLX 0.32.4, and MFLUX 0.24.0. The reproduction commands are in the [root README](../../README.md#sampler-and-guidance-experiments).

The `full-50`, `full-17`, and `taylor-3` images have the same SHA-256 hashes as the M1 Pro images in [Week 9](../week-9/results.csv): 15 of 15 match in the sampler run, and the 5 `full-50` images match in the guidance run. LPIPS uses those same `full-50` images as its reference, so quality scores can be compared with the Week 9 and pilot tables. Timings cannot be compared with them because they come from a different chip.

## Samplers

All configurations use 17 full steps and 34 transformer passes.

| Configuration | Sampler | Updates / full steps | LPIPS | ImageReward |
| --- | --- | ---: | ---: | ---: |
| `full-50` | Euler | 50 / 50 | 0.000 | 1.453 |
| `full-17` | Euler | 17 / 17 | 0.136 | 1.246 |
| `full-17+dpmpp2m` | DPM-Solver++ 2M | 17 / 17 | 0.113 | 1.411 |
| `full-17+unipc` | UniPC | 17 / 17 | 0.083 | 1.369 |
| `taylor-3` | Euler | 50 / 17 | 0.048 | 1.438 |
| `taylor-3+unipc` | UniPC | 50 / 17 | 0.066 | 1.451 |

The timing data for this run should not be used. From about 12:24 to 13:15, every configuration ran 2–3 times slower than in the rest of the run. For example, `full-17` took 253.6 s on prompt 2 and 88–92 s on the other prompts. The speedups in `summary.json` are affected by this slowdown. Trials outside that period took 88–118 s for each 17-step configuration.

## Guidance

All configurations use 50 Euler updates. Passes count transformer evaluations per image, and plain CFG uses 100.

| Configuration | Policy | Guided steps | Passes | Time (s) | Speedup | LPIPS | ImageReward |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `full-50` | Plain CFG | 50 | 100 | 254.0 | 1.00× | 0.000 | 1.453 |
| `full-50+interval-1-0.918` | CFG while σ > 0.918 | 17 | 67 | 171.4 | 1.48× | 0.108 | 1.378 |
| `full-50+ag-0.995` | Stop at cosine 0.995 | 16.4 | 66.4 | 169.3 | 1.50× | 0.126 | 1.225 |
| `full-50+interval-1-0.840` | CFG while σ > 0.840 | 26 | 76 | 195.2 | 1.30× | 0.047 | 1.455 |
| `full-50+ag-0.998` | Stop at cosine 0.998 | 27.8 | 77.8 | 199.6 | 1.27× | 0.036 | 1.409 |

The interval cutoffs were chosen so that each fixed interval matches the mean number of guided steps of one adaptive threshold, based on the plain-CFG diagnostics from `scripts/diagnose-guidance.py`. The guidance run had no slowdown, and its timings are consistent across prompts.

## Files

Each folder contains the generation manifest, raw `measurements.jsonl` and `scores.jsonl`, per-image `results.csv`, aggregate `summary.json`, scorer metadata in `scoring.json`, and a fox-prompt image grid in `prompt-0.jpg`. `validation.json` records a passing `scripts/validate-evaluation.py` check. Image paths in the CSVs point to the original run directories. The PNGs are not committed, but their hashes are recorded in `results.csv`. Energy was not measured.
