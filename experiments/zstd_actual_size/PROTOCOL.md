# Actual Zstd-size fine-tuning

Prespecified exploratory A/B experiment on the RTX 4050 6 GB, using the existing ml
Python environment. This experiment has one seed and one nonzero rate weight.

- Common initialization: released v3 step-29,000 checkpoint, SHA-256
  `c0b599727af755aa5ace979c2c9d53faa55af1567a2114933c84954b7f0436df`.
- Same architecture, split (780/20/100), seed 0, indexed random crop stream, Adam,
  frozen v3 scales, Zstd level 3/checksum, and uniform quantization noise for A and B.
- Both: 2,000 steps, batch 8, 256-square crops, LR 1e-4 to 1e-5, 100 warmup steps.
  Evaluate `last.pt`; no early stopping or test-based checkpoint selection.
- Float32 training and evaluation; no compiled forward. This avoids the bf16 latent
  mismatch in earlier experiments. Training decodes images on demand to fit system RAM.
- A: reconstruction MSE only (rate weight zero; measured size logged).
- B: MSE + 0.0001 * actual complete int8+Zstd file bpp. No entropy surrogate.
  Backward uses 16 paired Gaussian probes at sigma=1 quantized symbol per image:
  33 real compressions/image/update, or 528,000 compressions across B's budget.
- The custom backward estimates the gradient of Gaussian-smoothed discrete size.
  It is not an ordinary or exact derivative through Zstd bytes. Probe variance and
  smoothing bias remain; 16 directions do not eliminate the known dimensionality issue.
- The weight is ten times smaller than the earlier failed diagnostic's weight,
  and probe count is four times larger. These choices are fixed before training;
  they are exploratory choices, not an established cure for the noisy gradient.
- Validation uses fixed 512-square center crops during training. After both arms
  finish, evaluate all 20 validation and all 100 test images at full resolution,
  with frozen quantizer multipliers 1, 2, 4, 8. Report measured bytes, mean image
  PSNR/SSIM and pixel-weighted bpp, plus comparisons in overlapping curve ranges.
- An improvement means lower actual rate at matched PSNR or higher PSNR at matched
  actual rate. Interpolation is in log(bpp), as in the previous A/B analysis.
  Remove dominated points separately for PSNR and SSIM before interpolation:
  validation showed that a coarser quantizer can occasionally improve PSNR, so
  inverse interpolation must not assume every raw sweep point is monotone.
  Do not extrapolate beyond the reference frontier's measured range.
  A single smaller default file with worse quality does not establish an improvement.

Run from the repository root:

```bash
/home/gnar/ml/.venv/bin/python experiments/zstd_actual_size/run_experiment.py
```

Detailed checkpoints, logs and MLflow runs are saved in `outputs/zstd_actual_size/`.
The runner copies compact measurements here and writes `results.json` at completion.
The 2,000-step budget is shorter than the previous 5,000-step fine-tuning study, so
only this experiment's matched A and B establish its comparison.

During the first run, both full-resolution validation evaluations used PNG level 6.
Before either test evaluation started, the preset's reconstructed-PNG diagnostic
was changed to level 0 for both test arms to reduce CPU overhead. This affects only
`reconstruction_png_bytes`, not latent/Zstd bytes, original source PNG sizes,
PSNR, SSIM, quantization, weights or training. Recorded per-run configs preserve
the setting actually used. Reconstructed PNG sizes are not compression results.

The in-memory seven-update timing check is reproducible with `benchmark.py` from
the repository root. It does not include PNG decoding or validation; whole-run
runtime estimates must account for those separately. Its optimizer updates are
discarded and do not modify the common initialization checkpoint.
