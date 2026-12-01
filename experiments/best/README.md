# Best recorded experiments

These selections use the recorded int8 + Zstd results on the 100 held-out DIV2K images.
Each entry links to the experiment report and its original evaluation.

| Category | Selected run | Why it leads | Recorded evaluation |
|---|---|---|---|
| Baseline | [Baseline v3](../baseline_v3/README.md) | Highest PSNR and lowest bitrate among the reconstruction-only baselines, at **33.05 dB and 1.531 bpp**. | [Test summary](../baseline_v3/evaluation/summary.json) |
| Fine-tuned | [Model B, λ = 0.001, quantizer ×1](../zstd_ab_finetune/README.md) | Selected for its rate–distortion tradeoff. It reached **31.82 dB at 0.735 bpp**, using **14.8% fewer bits** than the interpolated A curve at matched PSNR and coming closest to JPEG at matched PSNR among the tested ×1 points. | [Test summary](../zstd_ab_finetune/ft_B_lambda0.001/test_summary.json) · [A/B curve data](../zstd_ab_finetune/ab_curves.json) |

When a comparable result improves a category, update its entry here and keep the run's
config, logs, and evaluation in its experiment folder. For fine-tuned runs, record both
λ and the quantizer multiplier so the selected point can be identified in the sweep.

[Shared reference results](../references/README.md)
