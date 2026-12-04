# Efficient on-device image generation

DSC 180 Capstone · Alex, Alan, Brian, and Edward

This repository evaluates ways to accelerate FLUX.2 Klein Base 4B image generation on Apple Silicon using feature reuse, forecasting, higher-order samplers, and guidance policies. This guide walks through reproducing our experiments. Project goals, research background, and the original planning document are in [PLAN.md](PLAN.md). AI contributions are documented in [AI_USE.md](AI_USE.md).

## Experiment index

Start with [setup](#1-set-up-the-environments) and use the recipe for the result you want to reproduce.

| Report or slides | Experiment | Saved results |
| --- | --- | --- |
| Report §3.1, Table 1 and Figures 1–2 | [Eight-configuration feature-reuse pilot](#3-reproduce-the-report-pilot) | [Pilot report, all 40 images, and raw data](reports/klein-ablation-pilot/README.md) |
| Week 9 slides 7–11 | [Six-method Q4 comparison](#week-9-acceleration-comparison) | [Week 9 table, fox image grid, and run metadata](results/week-9/README.md) |
| Week 9 slides 12–13 | [Taylor curvature-damping screen](#second-order-forecasting-and-curvature-damping) | Preliminary one-prompt result in the slides |
| Week 9 slides 14–15 | [Samplers and guidance](#sampler-and-guidance-experiments), [M2 Pro chip profiling](#profiling-a-chip) | [Sampler and guidance runs](results/samplers-guidance/README.md), [M2 Pro profile](results/chips/apple-m2-pro-16gpu-16gb.json) |
| Week 9 slide 5 | [Profiling, streaming, weight formats, TeaCache, ToMA, and RA-CFGCache](results/README.md) | [Study notes and per-image CSVs](results/README.md) |

The report pilot and Week 9 comparison were separate M1 Pro runs. Both use five prompts and seed 42, but each has its own timings and reference images. Compare methods against the baseline in the same run. The recipes use the current code and saved run settings. Package revisions, hardware, and thermal conditions can affect timing and image output.

## Accessing and storing the data

The experiments generate images from the five text prompts in [prompts/benchmark.txt](prompts/benchmark.txt). Use the checked-in order because the evaluator assigns prompt IDs and rotates configuration order from that file. The clone includes the prompts and saved results. Download model weights separately during setup.

| Data | How to access it | Storage location |
| --- | --- | --- |
| Input prompts | Included in the repository | `prompts/benchmark.txt` |
| Calibration prompts | Included in the repository | `prompts/sharpeuler-calibration.txt` and `prompts/calibration.txt` |
| Klein Q4 weights | Run `scripts/download-klein.py` | `models/klein-base-4b-q4/` |
| BF16 transformer and derived variants | Follow the [weight-format recipe](results/README.md#bf16-quantization-toma-and-ra-cfgcache) for the slide 5 studies | `models/klein-base-4b-bf16/` |
| LPIPS, CLIP, and ImageReward weights | Downloaded by the quality scorer as needed | Repository `.cache/huggingface/` and `.cache/torch/` by default; some libraries may also use their own caches |
| Original pilot images, measurements, and scores | Included in the repository | `reports/klein-ablation-pilot/` |
| Newly generated images and experiment identity | Created during generation | `outputs/report-pilot/images/` and `outputs/report-pilot/manifest.json` |
| New timings, memory readings, quality scores, and telemetry | Created during generation, scoring, or power collection | `outputs/report-pilot/` |
| New tables, plots, and portable report | Created during reporting | `outputs/reproduced-pilot/` |

Initial setup and quality scoring require internet access to download dependencies and model weights. The scorer records the CLIP and ImageReward revisions it resolves in `scoring.json`; unlike the generation checkpoint, these revisions are not fixed in the command line. Check them against the saved pilot metadata when comparing quality scores. Existing `HF_HOME` or `TORCH_HOME` environment variables override the default cache locations.

Keep each experiment's manifest, images, measurements, scores, and power trace together. New runs go under Git-ignored `outputs/`, so copy or archive the complete run and report directories if you need to retain or share them. Do not replace the checked-in initial pilot with a new run.

## 1. Set up the environments

Use a local terminal with Metal GPU access, Git, and `uv` installed. Run all commands from the repository root. The pilot ran on a 16 GB Mac; this is an observed setup, not a measured minimum memory requirement. Allow disk space for approximately 4.6 GB of model weights, two Python environments, scoring-model downloads, and generated images.

### Software dependencies

| Environment or tool | Purpose | Dependency specification |
| --- | --- | --- |
| Apple Silicon macOS with Metal | Local GPU generation | Pilot used macOS 27.0.1 |
| Git and `uv` | Checkout, Python environments, and package installation | Available on your command line |
| Python 3.13.5, `.venv` | Generation, tests, reporting, and validation | `requirements-mac.txt` and `requirements-eval.txt`, including MFLUX 0.24.0 and MLX 0.32.4 |
| Python 3.11.13, `.venv-quality` | CPU quality scoring | `requirements-quality.txt`, including PyTorch, LPIPS, Transformers, and ImageReward |
| macmon 0.10.0, optional | CPU+GPU power telemetry | Pinned archive and checksum in `scripts/install-macmon.sh` |

The requirements files pin package versions. The commands below use `uv` environments; no conda environment or Docker image is required for this workflow.

```sh
git clone https://github.com/brianzliu/efficient-image-gen.git
cd efficient-image-gen
uv venv --python 3.13.5 .venv
uv pip install --python .venv/bin/python -r requirements-mac.txt
uv pip install --python .venv/bin/python -r requirements-eval.txt
.venv/bin/python scripts/download-klein.py
```

If you already have a checkout, start with the environment commands. The downloader pins `mflux-community/flux-2-klein-base-4b-mflux-q4` to revision `f69aa0b43285d0db24695ba68faabbdb1a0ad016` and saves it under `models/klein-base-4b-q4/`. This is the undistilled Base model. Environments, model weights, caches, and `outputs/` are ignored by Git.

Create the separate CPU quality-scoring environment before starting measurements:

```sh
uv venv --python 3.11.13 .venv-quality
uv pip install --python .venv-quality/bin/python -r requirements-quality.txt
```

ImageReward uses older Transformers and Diffusers APIs that conflict with the generation environment. Keep scoring in `.venv-quality` and run it after generation. Scoring may download additional pretrained models on its first run.

## 2. Check the installation

A short execution check generates one image through the experiment runner:

```sh
.venv/bin/python scripts/evaluate-klein.py \
  --out outputs/smoke --no-baseline-cache --prompt-ids 0 --seeds 42 --configs full-4
```

This uses the first benchmark prompt and writes an image, generation manifest, and timing record under `outputs/smoke/`. The reported experiments use the full schedules in the recipes below.

For a deeper check, run the unit tests, the real-model equivalence script, and the opt-in integration tests:

```sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/check-klein-equivalence.py
KLEIN_INTEGRATION=1 .venv/bin/python -m unittest tests.test_klein_integration -v
```

The equivalence script checks the custom loop against MFLUX and checks that sampler and guidance settings equivalent to plain CFG produce matching outputs. It requires bit-identical pixels between our eager loop and MFLUX's uncompiled path, and only exact comparisons set the exit code. It also reports, without failing, the differences from MFLUX's default path, which wraps prediction in `mx.compile` on chips other than M1/M2; fused kernels round FP16 differently, so those images are not pixel-identical. Every reuse configuration in the script runs all steps in full, so none of its checks exercise forecasting. The opt-in `tests/test_klein_integration.py` covers second-order forecasting and curvature damping on the real model. The current suite includes tests added after the pilot; its test count can differ from the saved pilot logs.

## 3. Reproduce the report pilot

The original run is archived with its [manifest](reports/klein-ablation-pilot/manifest.json) and [scoring metadata](reports/klein-ablation-pilot/scoring.json). To measure energy in your rerun, [start macmon](#optional-energy-collection) before generating images.

### Generate the pilot images

In the first terminal, run:

```sh
.venv/bin/python scripts/evaluate-klein.py \
  --out outputs/report-pilot --no-baseline-cache \
  --prompts prompts/benchmark.txt \
  --seeds 42 --repeats 1 \
  --configs full-50 full-17 fixed-3 taylor-3 \
    speca-0.1-0.5 speca-0.3-0.5 speca-0.3-1.0 speca-nocheck
```

The five prompts cover a fox and mug, stacked books, a shop sign, a night market, and hands tying a ribbon. Settings are 512 × 512, guidance 3.5, FP16 transformer compute, Euler sampling, and the pinned Q4 checkpoint.

| Configuration | What changes |
| --- | --- |
| `full-50` | 50 full steps, used as the image reference |
| `full-17` | 17 full steps, without feature reuse |
| `fixed-3` | 50 scheduler updates with a full computation every third step |
| `taylor-3` | Same interval, with first-order feature extrapolation |
| `speca-0.1-0.5` | Adaptive verification with starting threshold 0.1 and decay 0.5 |
| `speca-0.3-0.5` | Looser starting threshold 0.3, with decay 0.5 |
| `speca-0.3-1.0` | Starting threshold 0.3, without threshold decay |
| `speca-nocheck` | Verification disabled, retaining warmup and the reuse cap |

These are approximate feature-reuse methods. The SpeCa-named variants use a simplified final-block verification heuristic and are not validated reproductions of the published method.

The runner warms the computation paths, rotates configuration order across prompts, and saves `manifest.json`, `measurements.jsonl`, and 40 PNGs in `outputs/report-pilot/`. It skips completed trials when rerun with the same experiment identity. Changes to prompts, settings, source code, or recorded environment require a new output directory.

Allow several hours for the full suite on a laptop. Keep other workloads low and record your hardware and environment when comparing results. Warm generation latency includes prompt encoding, denoising, and decoding with resident weights; it excludes model loading, PNG writing, and scoring. CLI execution-check timings include loading and use a different memory scope.

### Stop collection and score the images

If you started the collector, stop it after generation finishes:

```sh
touch outputs/report-pilot/stop-power
```

Wait for the collector in the second terminal to exit and finalize `power.json`. Then score with telemetry:

```sh
.venv-quality/bin/python scripts/score-evaluation.py \
  --out outputs/report-pilot --image-reward \
  --power-samples outputs/report-pilot/power.json
```

If you skipped energy collection, use this command instead:

```sh
.venv-quality/bin/python scripts/score-evaluation.py \
  --out outputs/report-pilot --image-reward
```

Scoring runs on CPU and writes `scores.jsonl` and `scoring.json`. It computes LPIPS, SSIM, PSNR, CLIP alignment, and ImageReward. Similarity metrics compare each image with its matching `full-50` image. They measure reference similarity, and CLIP and ImageReward are automated proxies; none establishes human preference or compositional correctness. GenEval, human evaluation, and FID are not part of this pilot.

Energy integration requires coverage of generation windows and rejects gaps over two seconds. Summaries use only prompt/seed/repeat pairs covered for every configuration. If the collector was interrupted, recover its actual flushed samples before scoring:

```sh
.venv/bin/python scripts/collect-macmon.py \
  --out outputs/report-pilot/power.json --recover
```

Recovery does not fill missing coverage. The manifest's initial `energy_status` message refers to powermetrics availability; `scoring.json` records the energy scope actually used.

### Build and validate a new report

Use a separate report directory to preserve the checked-in pilot:

```sh
.venv/bin/python scripts/report-evaluation.py \
  --out outputs/report-pilot --report outputs/reproduced-pilot
.venv/bin/python scripts/validate-evaluation.py \
  --report outputs/reproduced-pilot
```

Open `outputs/reproduced-pilot/README.md` or `overview.html` to inspect the results. The report includes `results.csv`, `summary.json`, quality/resource plots, image grids, and copies of raw measurements and scoring metadata. Validation writes `validation.json` after checking coverage, image hashes, computation counters, timing totals, speedup calculations, and energy aggregation where available.

Compare your results with the [saved pilot](reports/klein-ablation-pilot/README.md) and its [interpretation](reports/klein-ablation-pilot/findings.md). The saved pilot's `findings.md`, unit-test logs, equivalence logs, and baseline-validation file are supporting artifacts; the report generator does not recreate those files automatically. One seed and one repeat provide no estimate of cross-seed robustness or timing variation. For broader evaluation, use a new directory with `--seeds 42 43 44 --repeats 3` and additional held-out prompts.

### Optional energy collection

Skip this step if you only need latency, memory, and quality results. Without telemetry, energy scores remain null.

Install the pinned macmon v0.10.0 collector:

```sh
bash scripts/install-macmon.sh
```

In a second terminal, change to this same repository root and run:

```sh
.venv/bin/python scripts/collect-macmon.py \
  --out outputs/report-pilot/power.json \
  --stop-file outputs/report-pilot/stop-power
```

Leave that terminal running. Start collection before running the pilot generation command. On a fresh run, `outputs/report-pilot/stop-power` must not exist. If reusing this directory, remove the old stop file only after confirming that the previous collector has exited. Use a fresh output directory for a separate experiment and change both collector paths to match it.

The collector records CPU+GPU power at 500 ms intervals, plus temperature and system RAM/swap usage. These are component-power estimates including background activity, not whole-device or process-isolated measurements. Our saved pilot has complete matched energy coverage for only three of its five prompts. A new collection started before generation can cover the whole suite.

## Week 9 acceleration comparison

This is the 30-image comparison in slides 7–11. It uses the same pinned Klein Base 4B Q4 checkpoint, 512 × 512 resolution, guidance 3.5, and scoring pipeline as the pilot. The [saved run](results/week-9/README.md) contains the original calibration and sigma grids.

| Configuration | What it measures |
| --- | --- |
| `spectrum` or `spectrum-0.33` | Five warmup steps, then an increasing interval between full steps across 50 Euler updates. The degree-four Chebyshev fit uses ridge regularization of 0.1 and forecasts last-block image features separately for each CFG branch. Default growth 0.33 schedules 17 full steps with plain CFG, matching `taylor-3`. [Spectrum paper](https://arxiv.org/abs/2603.01623) |
| `sharpeuler-17` | Seventeen full steps on a sigma grid calibrated from guided velocities. This implements the paper’s uniform-reference-grid algorithm. Compare with `full-17` to isolate timestep placement. [SharpEuler paper](https://arxiv.org/abs/2605.11547) |
| `vde-4` | Seven warmup steps, then a full step every four updates, with a full final step. This uses 18 full steps across 50 updates. In between, VDE extrapolates the guided velocity from the two most recent full steps using the current latent. [VDE paper](https://arxiv.org/abs/2605.23381) |

Alan's calibrated TeaCache is available as `teacache-0.11` and `teacache-taylor-0.11`. [Klein TeaCache results](results/feature-reuse/teacache.md)

Recreate the SharpEuler calibration using the three original development prompts, which are separate from the benchmark prompts. The runner records the calibration and exact sigma grid in the manifest. Calibration time is outside the generation measurements.

```sh
.venv/bin/python scripts/calibrate-sharpeuler.py \
  --prompts prompts/sharpeuler-calibration.txt --seeds 42 --reference-steps 50 \
  --out outputs/sharpeuler-profile.json

.venv/bin/python scripts/evaluate-klein.py \
  --out outputs/acceleration-methods --no-baseline-cache \
  --prompts prompts/benchmark.txt --seeds 42 --repeats 1 \
  --sharpeuler-profile outputs/sharpeuler-profile.json \
  --profile blocks \
  --configs full-50 full-17 taylor-3 spectrum sharpeuler-17 vde-4

.venv-quality/bin/python scripts/score-evaluation.py --out outputs/acceleration-methods --image-reward
.venv/bin/python scripts/report-evaluation.py --out outputs/acceleration-methods \
  --report outputs/acceleration-report
.venv/bin/python scripts/validate-evaluation.py --report outputs/acceleration-report
```

SharpEuler uses plain CFG and Euler, matching its calibration. VDE forecasts the CFG-combined velocity and uses plain CFG. Compare `sampling_steps`, `full_steps`, and `full_transformer_passes` in the measurements to see the work each method performed.

### Controlled comparisons

- Compare `spectrum` with `spectrum-fixed-3` to vary the refresh schedule while forecasting the same tensor with the same Chebyshev fit. Compare `spectrum-fixed-3` with `taylor-last-3` to vary the predictor while keeping the tensor and all 17 full steps matched. The last-block Taylor variant extrapolates in sigma space.
- Compare `vde-4` with `velocity-linear-4`. Both run the same 18 full steps. The linear control extrapolates the entire CFG-combined velocity from its two latest full evaluations.
- Compare `full-17`, `sharpeuler-17`, and `sharpeuler-tail-17` under plain CFG and Euler. The tail-aligned variant matches the last interval of the native Klein grid and rescales the earlier SharpEuler grid to keep 17 steps. Both SharpEuler variants use the same calibration profile.

To rerun the later matched ablations, use the same calibration JSON and the two recorded benchmark prompt indices (the shop sign and hands tying a ribbon).

```sh
.venv/bin/python scripts/evaluate-klein.py \
  --out outputs/acceleration-ablation-seed43 --no-baseline-cache \
  --experiment acceleration-ablation-seed43 \
  --prompt-ids 2 4 --seeds 43 --repeats 1 \
  --sharpeuler-profile outputs/sharpeuler-profile.json \
  --configs full-50 full-17 taylor-3 spectrum spectrum-fixed-3 taylor-last-3 \
    sharpeuler-17 sharpeuler-tail-17 vde-4 velocity-linear-4
```

Score and report with the same commands as the six-method comparison, substituting `outputs/acceleration-ablation-seed43` for the run directory and giving the report its own output path.

### Profiling the evaluator

Every timed trial records encode, denoise, and decode times, phase peaks and end-of-phase MLX allocations, and the active allocation before generation. Weights stay resident throughout the evaluator. Alan's standalone memory study unloaded the encoder before denoising, so its absolute memory figures describe a different setup. The manifest and baseline cache key record any MLX command-buffer settings in the environment. [Alan's profiling study](results/profiling/profile.md)

With `--profile blocks`, the evaluator replays the first selected prompt and seed once per configuration after all timed trials. It records exclusive transformer, double-block, and single-block times, calls, and peak allocation above entry memory. Use `--profile ops` for the finer breakdown, including linear projections, attention, rotary embeddings, and estimated multiply-accumulate counts where available. The GPU synchronization used for profiling changes runtime and can change memory behavior. The evaluator saves these diagnostics in `profile.json` separately from the timed measurements and resumes incomplete profiles by configuration. Omit the flag for a run with phase measurements only.

## Sampler and guidance experiments

These extensions are separate from the initial pilot. Configuration names accept one sampler suffix (`+euler`, `+dpmpp2m`, or `+unipc`) and one guidance suffix (`+cfg`, `+interval-HIGH-LOW`, or `+ag-T`). Without suffixes, configurations use Euler and plain CFG. See [PLAN.md](PLAN.md#samplers-and-guidance) for implementation details.

The slide 15 sampler comparison includes Euler, DPM-Solver++ 2M, UniPC, and the Taylor–UniPC combination. The [saved M2 Pro runs](results/samplers-guidance/README.md) contain the per-trial data for both comparisons. These recipes use the five benchmark prompts and seed 42.

```sh
.venv/bin/python scripts/evaluate-klein.py --out outputs/exp-samplers --no-baseline-cache \
  --prompts prompts/benchmark.txt --seeds 42 --repeats 1 \
  --configs full-50 full-17 full-17+dpmpp2m full-17+unipc taylor-3 taylor-3+unipc
```

Choose guidance thresholds using plain-CFG diagnostics before quality scoring:

```sh
for p in 0 1 2 3 4; do
  for s in 42 43; do
    .venv/bin/python scripts/diagnose-guidance.py --prompt-id "$p" --seed "$s"
  done
done
.venv/bin/python scripts/summarize-guidance.py --thresholds 0.99 0.995 0.998
```

Diagnostics write logs, images, and plots under `outputs/guidance-diagnostic/`. The summary reports guided steps and passes saved, and suggests a fixed interval cutoff matched to each adaptive threshold. The existing five-prompt, two-seed Euler diagnostics give this example:

```sh
.venv/bin/python scripts/evaluate-klein.py --out outputs/exp-guidance --no-baseline-cache \
  --prompts prompts/benchmark.txt --seeds 42 --repeats 1 \
  --configs full-50 full-50+ag-0.995 full-50+interval-1-0.918 \
    full-50+ag-0.998 full-50+interval-1-0.840
```

Rerun diagnostics if prompts, step count, sampler, or guidance scale change. Use the same scoring and reporting commands for either experiment.

```sh
run=outputs/exp-samplers  # Use outputs/exp-guidance for the guidance run.
.venv-quality/bin/python scripts/score-evaluation.py --out "$run" --image-reward
.venv/bin/python scripts/report-evaluation.py --out "$run" --report "$run/report"
.venv/bin/python scripts/validate-evaluation.py --report "$run/report"
```

Keep `full-50` in the suite because scoring uses it as the reference. Compare guidance costs using `full_transformer_passes` and `guided_steps` in `measurements.jsonl`.

## Second-order forecasting and curvature damping

These extensions are also separate from the initial pilot.

Second-order forecasting is available through an order digit in the config name: `taylor2-3` and, for example, `speca2-0.1-0.5`. It adds a curvature term computed from the last three full computations using Newton divided differences, which remain valid when adaptive rejections make the full-step spacing uneven. Before three full computations exist, it falls back to first order. It costs the same full steps as first order and caches one extra feature set per segment and guidance branch. These configs are not part of the default suite; pass them with `--configs`, for example `--configs full-50 full-17 taylor-3 taylor2-3`. They accept the same sampler and guidance suffixes as other configurations, for example `taylor2-3-c0.25+dpmpp2m`.

Experimental damped second order scales only the curvature term: `prediction = first_order_prediction + curvature_weight * second_order_correction`. Select it with a `-c<weight>` suffix on a second-order config, for example `taylor2-3-c0.25` or `speca2-0.1-0.5-c0.5`. Unsuffixed names keep weight 1.0, and weight 0 reproduces first-order predictions from the same anchor history. Damping adds no transformer evaluations, but the curvature cache is still stored. `scripts/sweep-curvature.sh` compares weights against `full-50` and first-order `taylor-3`, all on the fixed interval-3 schedule, and finishes with `curvature-summary.md` (LPIPS, SSIM, ImageReward, denoise latency and speedup, full transformer passes). It never writes to `reports/` or `results/`. Modes:

- `quick [OUT_DIR]` screens weights 0, 0.1, 0.25, 0.5, 0.75, and 1.0 on prompt 0 at seed 42 (default `outputs/curvature-quick`, about 40 minutes on an M4).
- `validate WEIGHT... [--out OUT_DIR]` runs only the selected weights on every prompt (default `outputs/curvature-validate-c<w>_…`).
- `full [OUT_DIR]` runs all six weights on every prompt (default `outputs/curvature-sweep`, roughly 3–4 hours on an M4).
- `score OUT_DIR` rescores, reports, and summarizes existing images without generating.

Arguments after `--` go to `evaluate-klein.py`, for example `validate 0.25 -- --seeds 42 43 44`. Each mode records its own experiment label in the identity, so quick-screen and validation results cannot share a directory. Rerunning a directory resumes it: each completed trial is checked against the identity and its image SHA-256 before it is skipped, and an interrupted final line is dropped so that trial reruns. Full-step images are stored in `outputs/baseline-cache` and reused by later experiments only when the prompt text, seed, repeat, step count, size, guidance, scheduler, checkpoint revision, package versions, macOS, chip, and generation source hash all match; a modified cache entry is an error. A reused baseline keeps the latency measured in its original session, and the summary lists where it came from. Pass `-- --no-baseline-cache` to regenerate.

Slide 12 reports the preliminary result at weight 0.1. Rerun the one-prompt screen, then optionally check that weight across all five prompts:

```sh
bash scripts/sweep-curvature.sh quick -- --no-baseline-cache
bash scripts/sweep-curvature.sh validate 0.1 -- --no-baseline-cache
```

## Profiling a chip

To compare Macs fairly, each team member runs the same profile on their own machine:

```sh
.venv/bin/python scripts/profile-chip.py --out outputs/chip-profile.json
```

Plug the Mac in, turn Low Power Mode off, and close other apps first. A run takes about 5 minutes on an M2 Pro (about 10 on a base M4) and writes `outputs/chip-profile.json`. The saved Week 9 measurement is in [the M2 Pro profile](results/chips/apple-m2-pro-16gpu-16gb.json). Keep the default settings: runs with other settings are marked non-standard and should not be compared with standard ones.

The script uses the same prompt, seed, size, guidance and step count on every machine, and records the chip, GPU core count, memory, macOS, MLX and MFLUX versions, git commit, and power state. Every timed configuration gets an untimed warm-up run, and every timing is repeated, with the median, minimum and maximum reported. It reports:

- Stage times for model load, prompt encoding, denoising per step, and image decoding.
- Memory as MLX's peak of arrays in use, that peak plus MLX's cache of freed buffers, and the whole process footprint that macOS reports.
- Denoising time split by double blocks, single blocks and the rest, then split further into the single blocks' `to_qkv_mlp_proj`, attention and activations, `to_out`, and residual parts. Timing a part needs MLX to finish its queued work at that point, which it otherwise delays. The script forces this only at the end of each part, which added 1% to 2% to step time on an M2 Pro; the overhead is reported in every run.
- How close the GPU is to its limits: achieved TFLOPS against a float16 matmul benchmark on the same chip, and the transformer's weight reads against a measured memory bandwidth. The hot layers' own TFLOPS are reported too.
- Drift: denoising is timed again at the end, so a slowdown from heat shows up as a change.

## Earlier three-seed benchmark

To rerun the protocol behind [results/feature-reuse/summary.md](results/feature-reuse/summary.md), use the generation environment and downloaded checkpoint from [setup](#1-set-up-the-environments):

```sh
.venv/bin/python scripts/benchmark-klein.py --out outputs/benchmark \
  --seeds 42 43 44 \
  --configs full-50 full-17 fixed-3 taylor-3 speca-0.15-0.3
.venv/bin/python scripts/score-benchmark.py --out outputs/benchmark
```

This produces 75 images and `outputs/benchmark/results.csv`; the scorer prints per-configuration means and PSNR. Use a fresh directory for a new run. This benchmark measures denoising after unloading the text encoder. Its timing and memory values should be compared within that study, rather than pooled with the resident-weight, full-generation pilot.

## Repository layout

| Path | Contents |
| --- | --- |
| `feature_reuse/` | Acceleration methods, samplers, guidance, streaming, and model integration |
| `evaluation/` and `scripts/` | Experiment runners, scoring, reporting, calibration, and profiling |
| `prompts/` | Benchmark, calibration, and smoke-test inputs |
| `tests/` | Unit tests and opt-in real-model checks |
| [`report/q1_report/`](report/q1_report/) | Quarter 1 report and figures |
| [`report/q2_proposal/`](report/q2_proposal/) | Quarter 2 written proposal, schedule, and pitch notes |
| `reports/` and `results/` | Saved experiment reports, measurements, and study notes |
| `models/`, `.cache/`, and `outputs/` | Git-ignored weights, caches, and new runs |

See [report build instructions](report/README.md) for the submission PDFs.
