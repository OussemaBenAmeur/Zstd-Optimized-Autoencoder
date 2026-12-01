# Zstd-size loss with finite differences

[The config](config.yaml) inherits v3's architecture, model forward pass, crop stream,
optimizer, schedule, bf16/compilation settings, validation, and checkpoint selection.
The decoder receives the original **continuous latent**. The training objective is:

```text
loss = reconstruction_MSE + lambda_rate * actual_Zstd_bpp
actual_Zstd_bpp = mean_i(8 * Zstd_latent_file_bytes_i / input_pixels_i)
```

For the size term only, each image's latent is copied, quantized to int8 with the
reference scales in `experiments/baseline_v3/evaluation/quantization.json`, and passed
through the existing `zae.codec.serialize` with Zstd. Complete file bytes include
the existing metadata. Larger files directly increase the loss; there are no entropy,
smoothness, or overflow proxy terms and no quantization-aware reconstruction.
The reference scales are a loss parameter under `training.zstd_loss`; they do not
change v3's evaluation calibration settings.

Zstd is discrete, so backward uses **two-point Gaussian finite differences** of
actual compressed sizes. With `u = z / scales`, perturbations `e ~ N(0,I)`, and
`f(u)` the measured file bpp, the estimator averages:

```text
gradient_z ≈ (f(u + sigma*e) - f(u - sigma*e)) * e / (2*sigma*scales)
```

The forward value is the measured unperturbed size. The estimated gradient targets
its Gaussian-smoothed size; it is not an exact derivative of discrete Zstd bytes.
This is a [Gaussian random-search estimator](https://proceedings.mlr.press/v162/gao22f.html).
Defaults: `lambda_rate=0.001`, `perturbation_symbols=1.0`, `directions=4`. Each image
requires one compression for the value and eight probe compressions for backward.
Sampling uses the torch RNG already saved by v3, preserving interrupted-run resume.
The estimator has sampling variance and smoothing bias; compression gains require
actual rate–distortion evaluation. Loss and measured bpp are logged separately from MSE.

```bash
python train.py --config-name zstd runtime.device=cuda
python evaluate.py --config-name zstd evaluation.checkpoint=/path/to/best.pt
```

For a matched comparison using the same quantizer as the size term, use v3's
existing evaluation option for both the baseline and the new model:

```bash
python evaluate.py --config-name zstd evaluation.checkpoint=/path/to/best.pt quantization.calibration_file=experiments/baseline_v3/evaluation/quantization.json
```

`training.zstd_loss.lambda_rate=0` retains v3's reconstruction MSE and gradients.
Training starts from v3's seeded initialization. See the [gradient review](review.md) and
[probe results](probes/) for the measured variance and runtime cost.

The follow-up experiment fine-tunes from trained v3 weights using an entropy penalty. [A/B fine-tuning](../zstd_ab_finetune/README.md)
