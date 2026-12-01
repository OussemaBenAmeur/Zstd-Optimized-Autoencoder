# Zstd-Optimized Autoencoder

This project tests whether a compression-aware training loss reduces the size of
Zstd-compressed autoencoder latents at comparable reconstruction quality. Hydra
composes each experiment's configuration. MLflow records the effective settings,
data split, source files, checkpoints, and metrics.

## Experiments

| Folder | Hydra config name | Recorded result or purpose |
|---|---|---|
| [`baseline_5k`](experiments/baseline_5k/README.md) | `config` (default) | Reconstruction-only baseline, 27.42 dB at 1.700 bpp. |
| [`baseline_v2`](experiments/baseline_v2/README.md) | `baseline_v2` | In-memory crops, mixed precision, and full-image calibration, 29.67 dB at 1.591 bpp. |
| [`baseline_v3`](experiments/baseline_v3/README.md) | `baseline_v3` | Stable reconstruction baseline and the common A/B starting point, 33.05 dB at 1.531 bpp. |
| [`zstd_finite_difference`](experiments/zstd_finite_difference/README.md) | `zstd` | Measured Zstd-size loss, Gaussian probes, and the gradient review. |
| [`zstd_ab_finetune`](experiments/zstd_ab_finetune/README.md) | `zstd_finetune` | Matched A/B study using an entropy penalty and measuring actual int8 + Zstd files. |
| [`jpeg_reference`](experiments/jpeg_reference/README.md) | `config` via `jpeg_reference.py` | Shared JPEG rate–distortion measurements for the baselines and A/B study. |

On 100 held-out DIV2K images, the A/B run at λ = 0.001 reached 31.82 dB at 0.735 bpp,
using **14.8% fewer bits at matched PSNR** against the interpolated A curve. The comparison
uses one seed per setting. [A/B results and visual demo](experiments/zstd_ab_finetune/README.md)

The shared entry points are `train.py`, `evaluate.py`, and `jpeg_reference.py`, with
model, codec, and metric code in `zae/`. The training presets live in each experiment's
`config.yaml`. The files under `configs/` map CLI names to those presets and hold the small
`smoke` verification config. [File map and pipeline diagram](documentation/file-map.md)

## Setup

Use Python 3.12 and install an appropriate PyTorch build for the target machine, then:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Dataset layout relative to `data.root` (default: this repository):

```text
Datasets/DIV2K_train_HR/       # 800 PNGs: 780 training + 20 internal validation
Datasets/DIV2K_valid_HR/       # 100 final test PNGs
```

Override `data.root=/path/to/data` or set `DIV2K_ROOT` on another PC. Paths and runtime
settings may differ between machines; the saved image lists and content hashes identify
the exact dataset and split. Twenty of the 800 training images form an internal validation
set. The 100 DIV2K valid images are reserved for final testing.
The [dataset documentation](documentation/file-map.md#dataset) contains official download links.

## Verify, train, evaluate

Inspect configuration without training:

```bash
python train.py --cfg job --resolve
```

Optional verification (the test suite runs tiny synthetic training jobs; the smoke
training command performs two updates on real training crops):

```bash
python -m unittest discover -s tests -v
python train.py --config-name smoke
python evaluate.py --config-name smoke evaluation.checkpoint=/absolute/path/from/training/best.pt
```

Run commands from the repository root. Replace example checkpoint paths with
`<output_dir>/best.pt`, using the output directory printed by training. Use the same model and dataset settings
for evaluation as for training.

The smoke config disables early stopping to keep its verification run at two updates.
Its in-training validation uses all 20 validation images as fixed 32×32 crops;
its separate evaluation uses only two validation crops and calibration uses two training crops. It
does not evaluate final test images. Smoke runs are tagged `scientific_result=false` and
must not be interpreted as baseline quality or compression results.

The default command trains the [5,000-step baseline](experiments/baseline_5k/README.md).
Use the same `--config-name` when training and evaluating an experiment.

```bash
python train.py --config-name baseline_v3
python evaluate.py --config-name baseline_v3 evaluation.checkpoint=/path/to/best.pt
```

Training saves the best checkpoint's original/reconstruction pairs in `validation_examples/`
and logs them to MLflow. Review the images and the validation PSNR and SSIM before running
the separate evaluation command. Use `evaluation.split=validation` while tuning compression.

### Early stopping

`training.early_stopping` enables validation-based stopping by default:

```yaml
training:
  early_stopping:
    enabled: true
    patience: 5
    min_delta: 0.01
```

For experiments with early stopping enabled, the first validation PSNR establishes a reference. A gain **greater than 0.01 dB**
over the last significant reference resets patience; five consecutive validation checks
without such a gain stop training. At the default validation interval, this is 2,500
updates after the last significant improvement. Small gains can accumulate against the
reference. `max_steps` remains the upper limit; the learning-rate schedule is not shortened
when early stopping occurs. To disable the rule, override `training.early_stopping.enabled=false`.

`best.pt` always stores the highest validation PSNR, even when its improvement is smaller
than `min_delta`. `last.pt` stores the latest training state and patience counter.
`training_summary.json` and MLflow record the actual completed steps, configured cap,
stop reason (`early_stopping` or `max_steps`), and best validation PSNR. Training loss is
flushed at the stopping step even if it falls between logging intervals.

Resume with the same scientific configuration and the latest checkpoint:

```bash
python train.py training.resume_checkpoint=/absolute/path/to/last.pt
```

This continues the same MLflow run; it does not reset the optimizer or scheduler. Changing
architecture, training settings, seed, image contents, or splits is rejected. Resume supports
interruption of the configured budget, not changing the budget of an already completed run.
The patience counter and significant PSNR reference are restored, along with any pending
training-loss logging window. Checkpoints already marked as early-stopped cannot resume;
changing the stopping policy requires a new experiment.
Hardware changes can introduce floating-point differences.

## Outputs and MLflow

Successful training and evaluation invocations print their output directory and run ID. Hydra writes under
`outputs/<experiment>/<timestamp>/`, and training saves `best.pt`, `last.pt`, and history
files there. Evaluation creates a separate run tagged with the training run ID and exact
checkpoint hash. Validation previews are in the training run's `validation_examples/`
artifacts; when resuming without a new best checkpoint, the existing previews remain
in that same MLflow run. After reconstruction review, use a validation evaluation for
compression experiments during development:

```bash
python evaluate.py evaluation.checkpoint=/path/to/best.pt evaluation.split=validation
```

MLflow uses `sqlite:///mlflow.db` and `mlartifacts/` locally. From the repository root:

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open `http://127.0.0.1:5000`. The Python client can log locally without running this server.
Set `MLFLOW_TRACKING_URI` to use an already configured shared server. Local artifact paths
belong to the machine that created them; for transfer, preserve the database and artifacts
and account for their recorded paths, or use a shared server from the beginning.

## Measurement protocol

`per_image.csv` contains one row per image and latent representation (`float32` or `int8`).
With the default settings this produces **200 rows: 100 images × 2 representations**.
Each row measures storage both without and with Zstd, giving four storage conditions
inside a single evaluation run:

- Original PNG bytes and uncompressed RGB8 bytes.
- Numeric latent payload bytes, complete uncompressed latent-file bytes, and complete
  compressed latent-file bytes (including metadata).
- Bits per original image pixel before/after Zstd and compression ratios relative to
  both original PNG and raw RGB bytes. A ratio above 1 means the latent file is smaller.
- Reconstructed PNG bytes with fixed PNG settings, PSNR, and SSIM against original RGB8.
- Quantization clipping fraction and an assertion of exact Zstd byte restoration.

For cropped smoke evaluation, dimensions and measurements refer to the crop. Its
`original_png_bytes` measures a PNG of that crop; `source_png_bytes` retains the full source
file's size. These crop results are marked with `is_crop=true`.

The 5,000-step baseline uses symmetric per-channel int8, range -127 to 127,
with scales calibrated at the 99.9th percentile of absolute latent values on fixed crops
from the first 20 **training** images. Test images never choose scales. `quantization.json`
records those scales and their calibration provenance. To freeze the same quantizer for
future A/B evaluations, reuse the baseline's calibration file:

```bash
python evaluate.py evaluation.checkpoint=/path/to/best.pt quantization.calibration_file=/path/to/quantization.json
```

Zstd defaults are level 3, no dictionary, single-threaded, checksums enabled. Latents are
CHW in C order; floats are little-endian float32. The versioned file includes latent shape,
original dimensions, checkpoint hash, and quantization scales when applicable. Decoding
requires the corresponding shared decoder weights, whose size is reported separately.
Compressed and uncompressed files restore identical latent bytes, so each representation
has the same reconstruction quality with and without Zstd. Fewer float32 values alone do
not guarantee a smaller file than PNG.

Quality is evaluated after clipping to [0,1] and rounding to RGB8. SSIM uses an 11x11 Gaussian
window, sigma 1.5, valid region, RGB channel mean, and data range 1. Images are replicate-padded
to a multiple of 16 before encoding and cropped to original dimensions after decoding.
Latent storage includes padding; bpp uses the original image area. Summary PSNR/SSIM are
image means; summary bpp and compression ratios use total bytes and total original pixels.
Reconstructed PNG size is an output diagnostic, not the compressed bitstream size.
