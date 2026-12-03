# Results

Preliminary experiments on speeding up FLUX.2 Klein Base 4B on an M1 Pro with 16 GB, at 512×512 with 50 sampling steps and guidance 3.5. Most use 5 prompts × 3 seeds.

## Best config: `taylor-3+bf16+layer`

Compared with the full model (`full-50`, `bf16` weights):

- **About 3× faster** (337 → 112 s per image)
- **2 GB peak memory** instead of 10.8 GB
- **About 2,000 J per image** instead of 5,600 J
- **Close in quality:** LPIPS 0.075, ImageReward 1.43 vs 1.47

It combines three parts:

| Part | What it does |
|---|---|
| `taylor-3` | Runs the full model every 3rd step (17 of 50) and predicts the steps in between (TaylorSeer). |
| `bf16` | Keeps full-precision weights. |
| `+layer` | Streams weights from disk one block at a time, so only one block is in memory. |

## Studies

| Topic | Note | Finding |
|---|---|---|
| Profiling | [profile.md](profiling/profile.md) | Denoising is about 99% of the time; linear layers about 85%. |
| Feature reuse | [summary.md](feature-reuse/summary.md) | Predicting skipped steps (Taylor) beats reusing them, and SpeCa's checks cost more than they save. |
| | [teacache.md](feature-reuse/teacache.md) | TeaCache acts like a fixed schedule and is worse than `taylor-3`. |
| | [methods.md](feature-reuse/methods.md) | ToMA blurs images at 512×512; RA-CFGCache doesn't beat `taylor-3`. |
| | [sweep.md](feature-reuse/sweep.md) | The Taylor interval is a speed–quality dial (2.1× to 4.9×). Energy follows time, and streaming works with little memory. |
| Memory | [streaming.md](memory/streaming.md) | Layer streaming cuts peak memory by over 80% with identical images and no slowdown. |
| Weight format | [svdquant.md](quantization/svdquant.md) | 4-bit weights change images a lot and aren't faster on M1. SVDQuant helps only a little; `q8` is close to `bf16`. |
| Combined | [combined.md](combined.md) | With streaming, `bf16` is the best format: fastest and closest to the full model. |

Each note has its per-image data in a CSV next to it.

## Caveats

- Small samples (15 images per config) on one machine.
- Quality is measured against the full model's image. Energy is a CPU+GPU estimate.
- Early notes ([summary.md](feature-reuse/summary.md), [teacache.md](feature-reuse/teacache.md), [streaming.md](memory/streaming.md)) used `q4` weights, so their numbers aren't directly comparable with the later `bf16` notes.

## Reproduce the slide 5 studies

Complete the [root setup](../README.md#1-set-up-the-environments) first. Run these commands from the repository root. The saved CSVs identify the configurations and seeds used in each study. The benchmark uses the five prompts in `prompts/benchmark.txt`, 512 × 512 images, and guidance 3.5.

### Profiling

```sh
.venv/bin/python scripts/profile-klein.py --out outputs/m1-profile
.venv/bin/python scripts/profile-memory.py --out outputs/m1-profile
```

Compare `outputs/m1-profile/profile.json` and `memory.json` with the saved [M1 results](profiling/profile.md). For the separate M2 Pro compute and bandwidth study, use the [chip profiler](../README.md#profiling-a-chip).

### Q4 feature reuse and streaming

Use the [earlier three-seed benchmark](../README.md#earlier-three-seed-benchmark) for the original feature-reuse study. Use the evaluator for the two studies below. The optional TeaCache calibration command records the threshold search on four separate prompts. The evaluator configuration uses the threshold selected in the study, 0.11.

```sh
.venv/bin/python scripts/calibrate-teacache.py --prompts prompts/calibration.txt --seeds 7

.venv/bin/python scripts/evaluate-klein.py \
  --out outputs/teacache --no-baseline-cache --seeds 42 43 44 \
  --configs full-50 full-17 taylor-3 teacache-0.11 teacache-taylor-0.11

.venv/bin/python scripts/evaluate-klein.py \
  --out outputs/streaming --no-baseline-cache --seeds 42 \
  --configs full-50 full-50+stage full-50+layer taylor-3 taylor-3+stage taylor-3+layer
```

The streamer prepares its disk-backed weight files on first use. Budget extra disk space under `models/`.

### BF16, quantization, ToMA, and RA-CFGCache

Download the BF16 transformer and prepare the local variants. The build generates BF16 and Q8 weights as well as the requested rank-32 and rank-128 SVDQuant weights. Use the four checked-in calibration prompts and seed 7. Variant weights and calibration data are stored under `models/klein-base-4b-bf16/variants/`. Allow additional disk space for these weights and per-layer copies for streaming.

```sh
.venv/bin/python scripts/download-klein.py --bf16-transformer
.venv/bin/python scripts/build-svdquant.py \
  --prompts prompts/calibration.txt --seed 7 --variants svdq-32 svdq-128
```

Each run below uses a BF16 `full-50` reference. The RA-CFGCache configurations load the [checked-in calibration](../feature_reuse/racfg_klein.json).

```sh
.venv/bin/python scripts/evaluate-klein.py \
  --out outputs/toma-racfg --no-baseline-cache --transformer bf16 --seeds 42 43 44 \
  --configs full-50 full-50+toma-0.75 racfg-0.04 taylor-3+bf16+layer \
    taylor-3+toma-0.75+bf16+layer racfg-taylor-0.04+bf16+layer

.venv/bin/python scripts/evaluate-klein.py \
  --out outputs/weight-formats --no-baseline-cache --transformer bf16 --seeds 42 43 44 \
  --configs full-50 full-50+q4 full-50+svdq-32 full-50+svdq-128 full-50+q8

.venv/bin/python scripts/evaluate-klein.py \
  --out outputs/combined --no-baseline-cache --transformer bf16 --seeds 42 43 44 \
  --configs full-50 full-50+q4 taylor-3+q4+layer taylor-3+svdq-128+layer \
    taylor-3+q8+layer taylor-3+bf16+layer

.venv/bin/python scripts/evaluate-klein.py \
  --out outputs/taylor-sweep --no-baseline-cache --transformer bf16 --seeds 42 43 44 \
  --configs full-50 full-50+q4 taylor-2+bf16+layer taylor-3+bf16+layer \
    taylor-4+bf16+layer taylor-5+bf16+layer speca-0.15-0.3+bf16+layer
```

### Score and compare

Set `run` to the directory from the generation command. For energy estimates, start [macmon collection](../README.md#optional-energy-collection) before generation with that directory's `power.json` and stop-file paths. Stop it before scoring, then add `--power-samples "$run/power.json"` to the scoring command.

```sh
run=outputs/combined
.venv-quality/bin/python scripts/score-evaluation.py --out "$run" --image-reward
.venv/bin/python scripts/report-evaluation.py --out "$run" --report "$run/report"
.venv/bin/python scripts/validate-evaluation.py --report "$run/report"
```

Compare the per-image CSV with the corresponding saved CSV. Use `denoise_s` when comparing a denoising-only table and `total_s` when comparing warm end-to-end generation. Similarity metrics use the matching `full-50` image from that experiment. See the [Taylor sweep notes](feature-reuse/sweep.md#low-memory) for the separate memory-pressure test.
