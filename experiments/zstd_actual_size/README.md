# Fine-tuning against actual Zstd file size

This experiment uses complete int8 + Zstd file bytes as the rate loss. Backward
estimates the gradient of Gaussian-smoothed measured size using paired actual
compressions; it does not differentiate an entropy proxy or an exact derivative
through Zstd output bytes. The implementation is `ZstdSizeLoss` in `zae/losses.py`.

[Protocol](PROTOCOL.md) · [Configuration](config.yaml) · [Results](results.json)

## Matched experiment

Both arms start from the released v3 step-29,000 weights and use the same model,
data split, random crop stream, quantization noise, frozen scales and Zstd settings.
Both fine-tune all model weights for 2,000 steps with batch 8 and float32 training.
A has rate weight zero; B uses 0.0001, 16 paired Gaussian directions per image,
and a perturbation standard deviation of one quantized symbol. Final `last.pt`
checkpoints are evaluated, with no test-based selection.

The run completed on the RTX 4050 6 GB in **32 minutes 58 seconds** on
December 10–11, 2026. Training took 11.08 minutes for A and 11.04 minutes for B.
Neither arm skipped updates. Evaluation and launch overhead took the remaining time.
System RAM constraints required on-demand image decoding; training was limited
largely by PNG decoding, so the extra Zstd probes did not materially increase
wall time here. These timings are specific to this machine and configuration.

## Results: 100 full-resolution test images

| Model | Quantizer multiplier | Zstd bpp | Mean PSNR (dB) | Mean SSIM |
|---|---:|---:|---:|---:|
| A | 1 | 1.53997 | 33.05674 | 0.916869 |
| B | 1 | 1.42318 | 33.03914 | 0.916263 |
| A | 2 | 1.28248 | 32.98679 | 0.915657 |
| B | 2 | 1.17613 | 32.89694 | 0.914245 |
| A | 4 | 1.05094 | 32.65085 | 0.910462 |
| B | 4 | 0.96140 | 32.38310 | 0.906393 |
| A | 8 | 0.84345 | 31.60144 | 0.891082 |
| B | 8 | 0.75373 | 30.91274 | 0.876343 |

At multiplier 1, complete Zstd files total **54,573,285 bytes for A** and
**50,434,377 bytes for B**: B uses **7.584% fewer bytes**, with a PSNR decrease of
0.017595 dB and an SSIM decrease of 0.000606. This direct size reduction is not
itself an equal-quality comparison.

Comparing B with A's interpolated PSNR–rate frontier:

| B multiplier | Estimated bits saved at matched PSNR | PSNR gain at matched bpp |
|---|---:|---:|
| 1 | 3.23% | +0.0126 dB |
| 2 | 3.28% | +0.0562 dB |
| 4 | 3.24% | +0.1571 dB |
| 8 | Outside A's measured range | Outside A's measured range |

Interpolation is linear in log(bpp). Dominated A settings are removed separately
for the PSNR and SSIM comparisons. This matters on validation, where A's multiplier
2 slightly outperforms multiplier 1 in PSNR; it is not necessary for the monotone
test PSNR curve. No extrapolation is used.

![Measured test curves](rate_distortion.png)

## Interpretation and limits

Training against measured Zstd bytes is technically operational and produced a
modest improvement relative to this matched A control on the sampled test curve.
The approximately 3.2% equal-PSNR saving is an interpolation estimate, not a direct
measurement at identical PSNR. In particular the multiplier-1 equal-size PSNR gain
is only 0.0126 dB. With one seed, a coarse factor-of-two quantizer sweep, and no
training-variance estimate, this is preliminary evidence rather than a robust
superiority claim. A denser quantizer sweep and repeated seeds are needed to assess
such small differences. At multiplier 1, B's SSIM is slightly below A's interpolated
SSIM at the same size; the result is not a uniform improvement on both metrics.

The finite-difference estimator still has sampling variance and smoothing bias.
Sixteen directions do not resolve the high-dimensional gradient issue identified
by the earlier probes. This run does not show that the estimated gradient is exact,
or that the benefit specifically comes from learning Zstd's repetition structure.

This 2,000-step, batch-8 study must be compared internally; the previous entropy
study used a different 5,000-step, batch-16 budget and different training precision.

Every evaluation summary was recomputed from its per-image CSV. All **1,200**
round-trip assertions passed: 2 arms × (20 validation + 100 test images) × 5
representations. The five representations are float32 and int8 at steps 1, 2, 4, 8.
PSNR/SSIM are image means; bitrate is total file bits divided by total pixels.
The common quantizer and identical A/B training settings (except name and weight)
were verified from saved configurations.

## Reproduction and artifacts

```bash
/home/gnar/ml/.venv/bin/python experiments/zstd_actual_size/run_experiment.py
```

The runner skips completed stages and resumes interrupted training from `last.pt`.
Use a fresh `outputs/zstd_actual_size/` destination for an independent repeat.
The common checkpoint is downloaded from the project's `baseline-v3` release;
see the protocol for its hash. The runner expects it in `checkpoints/`.

Compact configurations, environment records, histories, and validation/test
measurements are stored under `A/` and `B/` here. Full checkpoints and logs are in
`outputs/zstd_actual_size/{A,B}/`, with MLflow records in the local project store.
`analysis.py` refreshes the frontier comparisons in `results.json` from saved
summaries. `benchmark.py` reproduces the in-memory timing check.

Reconstructed-PNG diagnostic sizes use PNG level 0 on test, as documented in the
protocol. They are not the compressed bitstream size. Zstd file bytes include the
latent file header, while shared decoder weights are accounted for separately.
