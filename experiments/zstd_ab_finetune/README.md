# Model A vs model B: Zstd-oriented fine-tuning from baseline v3

Protocol of the cahier des charges §3, steps 1–4:

1. Common checkpoint: [`baseline-v3` release](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/releases/tag/baseline-v3)
   (`baseline_v3_best_step29000.pt`, sha256 `c0b599727af7…`).
2. A and B continued from it with identical budgets.
3. Identical quantization and Zstd for both.
4. Comparison on the 100 held-out DIV2K test images for several λ.

The [experiment config](config.yaml) inherits the frozen quantizer and codec settings from the [finite-difference config](../zstd_finite_difference/config.yaml).

| | A | B |
|---|---|---|
| Loss | MSE | MSE + λ · rate |
| Start | v3 weights, fresh Adam | same |
| Budget | 5,000 steps, lr 1e-4 → 1e-5 (warmup 200), batch 16, same seed and crops | same |
| Decoder input in training | `z + step · U(−½, ½)` (frozen v3 quantizer) | same |
| Rate gradient | — | differentiable whole-latent byte entropy of the noisy int8 symbols (`zae.losses.entropy_bpp`) |
| Rate reported | real int8 + Zstd (level 3) files | same |
| Evaluated weights | `last.pt` (fixed budget, no selection) | same |
| Evaluation quantizer | frozen [v3 scales](../baseline_v3/evaluation/quantization.json), plus a step-size sweep | same |

Training: 8.5–8.6 min per run on an RTX 4060 Laptop GPU; no divergence, no skipped
updates, and no stop rule triggered ([`ab_monitor.py`](ab_monitor.py)).

## Results: 100 full-resolution test images, int8 + real Zstd

| Model | Zstd bpp | PSNR | SSIM | int8 zeros | int8 entropy | Bits vs JPEG at the same PSNR |
|---|---|---|---|---|---|---|
| v3 (start) | 1.531 | 33.05 dB | 0.916 | 3.6% | 6.37 bits | 1.66× |
| **A** (λ = 0) | 1.570 | 33.09 dB | 0.918 | 3.7% | 6.51 bits | 1.68× |
| B, λ = 0.0003 | 0.983 | 32.76 dB | 0.911 | 25.9% | 3.97 bits | 1.13× |
| **B, λ = 0.001** | **0.735** | **31.82 dB** | **0.898** | 44.0% | 2.73 bits | **1.04×** |
| B, λ = 0.003 | 0.600 | 30.04 dB | 0.866 | 43.7% | 2.01 bits | 1.24× |

### Gain criterion (cahier §4): B against A's own rate–distortion curve

A's curve comes from re-quantizing A with coarser steps (×1, ×2, ×4, ×8, ×16, ×32), the
"free" way to make A smaller with the same scheme. B points are compared with A by linear
interpolation in log(bpp) ([`ab_curves.py`](ab_curves.py); full table in `ab_curves.json`).

| B point | bpp | PSNR | A's PSNR at the same bpp | **Gain at equal size** | A's bpp at the same PSNR | **Bits saved at equal quality** |
|---|---|---|---|---|---|---|
| λ 0.0003, ×1 | 0.983 | 32.76 | 32.40 | **+0.36 dB** | 1.068 | **8.0%** |
| λ 0.0003, ×2 | 0.777 | 31.89 | 30.99 | **+0.90 dB** | 0.874 | **11.1%** |
| λ 0.001, ×1 | 0.735 | 31.82 | 30.56 | **+1.26 dB** | 0.863 | **14.8%** |
| λ 0.001, ×2 | 0.523 | 29.65 | 27.42 | **+2.23 dB** | 0.654 | **20.1%** |
| λ 0.003, ×1 | 0.600 | 30.04 | 28.79 | **+1.25 dB** | 0.688 | **12.8%** |
| λ 0.003, ×2 | 0.367 | 26.66 | below A's range | — | 0.485 | **24.5%** |

![A vs B](ab_curves.png)
![Against JPEG](jpeg_comparison.png)

[Visual comparison on the same test images](demo.png)

**Every B point inside A's measured range lies above A's curve, in PSNR and in SSIM.** By the
cahier's criterion, B gives smaller files at equal quality (8–25% fewer bits) and better
quality at equal size (+0.4 to +2.2 dB). At λ = 0.001, B uses about 4.2% more bits than JPEG at
equal PSNR, and slightly above JPEG in SSIM at equal size.

## Limits and caveats

- **One seed per configuration.** No run-to-run variance estimate; the +1–2 dB gains are
  large compared with how much A's int8 validation PSNR moved during its own run (a 0.35 dB band),
  but the +0.36 dB point is not.
- **A's curve is coarse.** Its points are a factor of 2 apart in step size; the exact
  percentages depend on interpolation between them.
- **B cannot reach A's top quality.** The highest B point is 32.76 dB; A reaches 33.09 dB at
  1.3–1.6 bpp, where no B point exists (a smaller λ would be needed).
- **λ = 0.003 is dominated by λ = 0.001.** Its curve lies below λ = 0.001's, likely because
  5,000 fine-tuning steps are too few for a large change. B's useful envelope here comes from
  λ = 0.0003 and 0.001.
- **B's latents do not tolerate coarser steps** (λ = 0.001 at ×4: 25.5 dB). They are already
  concentrated near zero; these points fall outside A's range and are not counted.
- **Zstd does not reach B's entropy:** 0.735 bpp vs 0.659 bpp order-0 entropy at λ = 0.001,
  ≈ 11% overhead for very skewed symbols (44% zeros). All reported sizes are real Zstd
  files, so this costs B, it does not flatter it.
- **Quantization costs B more** (float32 32.86 → int8 31.82 dB at λ = 0.001, vs 33.19 → 33.09
  for A). This is expected from training against the quantizer and is included in all
  int8 numbers.

## Reproduce the experiment

Download `baseline_v3_best_step29000.pt` from the release linked above into `checkpoints/`.
From the repository root, start A with λ = 0, then run B at λ = 0.0003, 0.001, and 0.003.
Each command prints its output directory.

```bash
for rate_weight in 0 0.0003 0.001 0.003; do
  python train.py --config-name zstd_finetune runtime.device=cuda \
    "training.zstd_loss.lambda_rate=$rate_weight"
done
```

Evaluate each run's `last.pt` after the fixed 5,000-step budget. Use the full sweep for A and
B at λ = 0.001, and `[1,2]` for B at λ = 0.0003 or 0.003 to repeat the recorded evaluations.

```bash
python evaluate.py --config-name zstd_finetune \
  evaluation.checkpoint=/path/to/last.pt 'quantization.step_multipliers=[1,2,4,8,16,32]'
```

To regenerate the plotted comparison from the committed test summaries:

```bash
experiment_dir=experiments/zstd_ab_finetune
python "$experiment_dir/ab_curves.py" --out outputs/ab_curves.png \
  --jpeg experiments/references/jpeg/evaluation/jpeg_summary.json \
  "A_lambda0=$experiment_dir/ft_A_lambda0/test_summary.json" \
  "B_lambda0.0003=$experiment_dir/ft_B_lambda0.0003/test_summary.json" \
  "B_lambda0.001=$experiment_dir/ft_B_lambda0.001/test_summary.json" \
  "B_lambda0.003=$experiment_dir/ft_B_lambda0.003/test_summary.json"
```

## Files

Per run (`ft_A_lambda0/`, `ft_B_lambda*/`): `config.yaml`, `history.{json,csv}`,
`training_summary.json`, `train.log`, `run.json`; test set: `test_summary.json`,
`test_per_image.csv`, `test_latent_stats.json`, `evaluate.log`. `ab_curves.{png,json}` and
`jpeg_comparison.{png,json}` are regenerated with [`ab_curves.py`](ab_curves.py) and
`python -m zae.plots jpeg`. The `last.pt` weights are not in Git (sha256 prefixes: A
`e9f3b6ca8b0d`, B 0.0003 `3226ecd339e8`, B 0.001 `ed4456215186`, B 0.003 `cc06475e074e`).
