# Week 9 acceleration comparison

This M1 Pro run produced the six-method table in slides 7–11. It used the Q4 checkpoint, five benchmark prompts, seed 42, and one repeat per configuration. The reproduction commands are in the [root README](../../README.md#week-9-acceleration-comparison).

| Configuration | Updates / full steps | Mean s/image | Speedup | LPIPS | ImageReward |
| --- | ---: | ---: | ---: | ---: | ---: |
| `full-50` | 50 / 50 | 318.3 | 1.00× | 0.000 | 1.453 |
| `full-17` | 17 / 17 | 109.9 | 2.90× | 0.136 | 1.246 |
| `taylor-3` | 50 / 17 | 110.5 | 2.88× | 0.048 | 1.438 |
| `spectrum` | 50 / 17 | 110.5 | 2.88× | 0.128 | 1.383 |
| `sharpeuler-17` | 17 / 17 | 110.4 | 2.88× | 0.259 | 1.166 |
| `vde-4` | 50 / 18 | 116.7 | 2.73× | 0.123 | 1.457 |

![Fox and mug benchmark prompt across all six methods](prompt-0.jpg)

The [manifest](manifest.json) records the original environment, SharpEuler calibration, and sigma grids. The [per-image CSV](results.csv), [aggregate statistics](summary.json), and [scorer metadata](scoring.json) come from the original run. Image path fields in the CSV refer to the original run directory. The image grid above is included for visual comparison.
