# Technical questions — Zstd-Optimized Autoencoder

## 1. Why residual blocks, and when did we introduce them?

A residual block computes **`y = x + F(x)`**: it learns a correction while preserving a direct path for information and gradients, making optimization easier.

**They were already present in v1**, in both encoder and decoder, and stayed unchanged afterward. We did not compare against a non-residual model, so we cannot quantify their isolated benefit.

## 2. Is an autoencoder just a neural network that is small in the middle?

A narrow middle is common; the defining idea is **learning to reconstruct the input through an intermediate representation**:

```text
Image x → encoder → latent features z → decoder → reconstruction x̂
```

Our strided convolutions turn a `3 × 256 × 256` image into `64 × 16 × 16` learned features: **12 times fewer scalar values**. The decoder uses convolutions and PixelShuffle to reconstruct the image. Both parts learn jointly from reconstruction error.

Latents describe each image; network weights are shared. Fewer latent values do not guarantee proportionally smaller files: precision, quantization and Zstd also matter. Reconstruction is approximate.

## 3. What exactly changed in the entropy fine-tuned model?

**A and B start from the same v3 checkpoint**, with unchanged architecture, identical settings and 5,000 additional updates each.

- **Both:** add uniform noise before decoding to simulate quantization distortion; share frozen scales and Zstd settings.
- **A:** continued with reconstruction MSE only.
- **B:** added a weighted entropy penalty on the latent symbols, encouraging a distribution that is easier to compress.

**The A/B difference is the rate penalty.** Zstd's algorithm stays unchanged; the encoder learns a more compressible representation.

## 4. What changed before we chose the baseline?

The architecture, data split and MSE objective stayed the same.

| Stage | Main changes | Observation / next decision |
|---|---|---|
| **v1** | 5k updates; float32; LR `2e-4`; quantizer calibrated on 20 crops at p99.9 | Undertrained; image-loading bottleneck. |
| **v2** | 15k updates; RAM image cache; bf16, channels-last, cuDNN tuning; LR `5e-4`; calibration on 100 whole images at p99.99 | Faster and better reconstruction, but severe LR-related instability. |
| **v3** | 30k updates; LR `3e-4`; `torch.compile`; extreme-gradient guard | Stable, strongest baseline: **33.05 dB / 1.531 bpp**, in 47.9 minutes. |

Calibration alone reduced v1 from 1.700 to 1.611 bpp, showing why scales must be frozen for A/B. We chose v3 for strong, stable reconstruction; **validation PSNR selected its step-29,000 checkpoint**. Its spike guard skipped zero updates.

## 5. Which activation did we use, and why?

We used **LeakyReLU with negative slope 0.2**:

```text
f(a) = a       when a ≥ 0
f(a) = 0.2a   when a < 0
```

It adds nonlinearity and preserves gradients for negative inputs, reducing inactive-unit risk. We used it inside residual blocks and before the latent and RGB heads, throughout all experiments. No activation ablation was performed.

PixelShuffle rearranges features for upsampling. The output is linear plus 0.5; evaluation clips to `[0,1]` and rounds to RGB8.

## 6. What is the additional loss term?

For Model B in the entropy study:

```text
L = MSE(x, x̂) + λ × R̂
R̂ = [N / (H × W)] × (−Σⱼ pⱼ log₂ pⱼ)
```

`R̂` estimates **entropy in bits per input pixel**. `N` counts latent symbols, `H × W` is image area, and `pⱼ` is symbol frequency in a soft histogram pooled across channels, per image.

It rewards predictable symbols. `λ` balances quality and size: `0` for A; `0.0003`, `0.001`, `0.003` for B. Entropy approximates coding cost; Zstd also exploits repetition and incurs overhead.

## 7. If measured file size is not differentiable, how did we train?

**First attempt:** compare measured Zstd sizes for paired random latent perturbations. Four Gaussian directions required nine compressions per image. The diagnostic found excessively noisy gradients, so we changed methods.

**Entropy study — differentiate a surrogate:**

1. Replace training-time rounding with **`z̃ = z + s × ε`**: frozen channel scale `s`, noise `ε ~ Uniform(−0.5, 0.5)`. Gradients pass through this noisy input.
2. Soft-bin the noisy symbols: `2.3` contributes `0.7` to bin 2 and `0.3` to bin 3; `2.4` contributes `0.6` and `0.4`. These varying weights make entropy differentiable almost everywhere.
3. Backpropagate **MSE + λ × soft entropy**. Evaluate using measured rounding, clipping, int8 and Zstd; count complete file bytes.

**The entropy-study optimizer differentiates the entropy approximation; the reported compression rate comes from measured Zstd files.**

## 8. Does the new experiment train against Zstd file size?

Yes. Its forward rate loss is the complete int8 + Zstd file size, converted to bits per input pixel. It uses **no entropy proxy**. Its custom backward estimates the gradient of Gaussian-smoothed size from measured compressed sizes of paired latent perturbations. This is an estimated gradient, not an exact derivative through Zstd output bytes.

Both arms use the common v3 checkpoint, the same crops, frozen scales, quantization noise and codec, and 2,000 updates with batch 8 and float32 training. A has rate weight zero. B uses weight 0.0001 and 16 paired Gaussian directions per image, with a perturbation standard deviation of one symbol. This requires 33 compressions per B training image. The run took 32 minutes 58 seconds on the RTX 4050 6 GB, using the existing ml environment.

## 9. What did the new experiment achieve?

On all 100 full-resolution test images, default-step A achieved **33.0567 dB at 1.5400 bpp**, and B achieved **33.0391 dB at 1.4232 bpp**. B's files are 7.58% smaller, with a 0.0176 dB quality drop. This is not itself an equal-quality saving. Interpolation against A's measured curve estimates approximately **3.2% fewer bits at matched PSNR**. The estimate is preliminary: one seed, a coarse quantizer sweep, and a small 0.0126 dB equal-size gain at the default point. All 1,200 latent round-trip assertions passed.

## 10. Is this better than the previous entropy model?

The outputs are directly comparable because architecture, test images, frozen quantizer, Zstd settings and metrics agree. At comparable low bitrates, the entropy model produces **0.7352 bpp at 31.8154 dB**, while measured-size B at quantizer ×8 produces **0.7537 bpp at 30.9127 dB**. The entropy model has both smaller files and better quality at these two points, and remains the selected compression result.

This does not isolate the better training method: the entropy experiment sampled 80,000 crops (5,000 × 16), versus 16,000 (2,000 × 8) for measured size, with different precision and schedules. Match budgets and repeat seeds before attributing the difference to the loss alone.

---

Implementation: [model and activations](../zae/model.py), [noise and training objective](../train.py), [rate losses](../zae/losses.py). Experiment details: [v2](../experiments/baseline_v2/README.md), [v3](../experiments/baseline_v3/README.md), [finite-difference probe](../experiments/zstd_finite_difference/review.md), [A/B protocol](../experiments/zstd_ab_finetune/README.md).

[Measured-size experiment and measured results](../experiments/zstd_actual_size/README.md)
