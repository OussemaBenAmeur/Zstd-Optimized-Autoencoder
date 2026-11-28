# Review: `feat/zstd-oriented-loss` (actual Zstd-size loss)

Reviewer: Yacin · Reviewed commit: `0911b8a` ("Penalize actual Zstd sizes and restore the v3
forward pipeline"), plus `8996cb2` on `main` · All measurements are reproducible with
[`diagnostics/zstd_gradient_probe.py`](../diagnostics/zstd_gradient_probe.py) and the
[`baseline-v3` release](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/releases/tag/baseline-v3).

## TL;DR

The goal and the engineering are right: the loss uses the **real** int8 + Zstd file size, the
quantizer is frozen, the decoder input is untouched, λ = 0 reproduces v3, and resume stays
exact. All 29 tests pass on my machine (RTX 4060 Laptop GPU).

**But the gradient it trains with is, measurably, noise.** On real latents from both the
trained v3 checkpoint and the seeded initialization this config starts from:

- the configured 4-direction estimate agrees with a 4,000-direction reference at a cosine
  of **0.001** (corrected for the reference's own noise: under 0.01 with the true gradient);
- the λ-weighted rate gradient on the encoder is **~18× larger** than the MSE gradient;
- the rate term **doubles to triples** the step time.

Launched as is, a λ sweep would cost roughly 8–13 hours and most likely produce "MSE +
encoder noise + a weak shrink-toward-zero push". It would not test the research question
cleanly. Below: what the branch does, the evidence, and a concrete alternative that
keeps "actual Zstd size" as the measured outcome. **The v3 checkpoint is now available**,
so the experiment can start from the common checkpoint as the cahier requires.

---

## 1. What the branch does (as I understand it)

| Part | Behaviour |
|---|---|
| `configs/zstd.yaml` | Inherits `baseline_v3`; sets `training.loss=mse_zstd`, `lambda_rate=0.001`, `perturbation_symbols=1.0`, `directions=4`, and the frozen quantizer `results/baseline_v3/evaluation/quantization.json`. |
| Forward (`zae/losses.py`) | For each image, `u = z / scales` is rounded and clamped to int8, serialized with the **real** `zae.codec.serialize` + Zstd, and returned as file bits per input pixel. The value equals the evaluation file size exactly (tested). |
| Backward | Two-point Gaussian finite differences: for K random directions `e`, `(f(u+σe) − f(u−σe)) / 2σ · e`, averaged and divided by the scales. That makes 1 + 2K = 9 real compressions per image per step. |
| Decoder | Receives the continuous latent; the decoder gradient is identical to the MSE-only case (tested). |
| Training start | From v3's **seeded initialization** for 30,000 steps (the trained v3 checkpoint was not available). |
| Evaluation | Unchanged v3 pipeline. Per-model recalibration by default; `quantization.calibration_file=...` gives the matched comparison (README). |
| `main` `8996cb2` | Saves original/reconstruction PNG pairs of 4 validation images whenever a new best is found. Diagnostic only; not yet in the feature branch, so `train.py` will need a merge. |

## 2. What is good

- **Faithful to the cahier:** the penalty is the size of the file we actually store, not a
  stand-in. The exact match between loss forward and evaluation file size is tested.
- **Frozen quantizer inside the loss.** This removes the trap where per-model recalibration
  rescales B's latents and erases its gain.
- **Clean controls:** λ = 0 gives v3's gradients bit-for-bit, the decoder gradient is
  unchanged, the forward pass is unchanged under `torch.compile`, and interrupted training
  resumes exactly with the rate state. These are the right invariants.
- The README is honest about the estimator's bias and variance.

## 3. Concerns, with evidence

Method: `diagnostics/zstd_gradient_probe.py` with your `zae/losses.py` unchanged, 256² real
training crops, the frozen v3 quantizer, λ = 0.001, σ = 1 symbol, K = 4. Two model states: the
trained **v3** checkpoint (step 29k) and the **seeded initialization** (step 0) that
`configs/zstd.yaml` actually starts from. Each image's latent has **16,384** values. Raw
output: `diagnostics/zstd_gradient_probe_{v3,init}.json`.

| Measurement (mean of 4 images) | v3 (step 29k) | init (step 0) | Reading |
|---|---|---|---|
| Two independent **K = 2,000** estimates, cosine | 0.022 | 0.044 | Even 500× the configured probes cannot pin down the gradient |
| Configured **K = 4** vs a K = 4,000 reference, cosine | **0.0013** | **0.0013** | Each step's rate gradient is ~orthogonal to its expectation |
| Two K = 4 estimates, cosine | 0.0004 | −0.0007 | Pure noise |
| Reference vs `sign(z)` / vs `z` | 0.076 / 0.060 | 0.101 / 0.144 | The little signal there is says "shrink toward zero" (L1-like) |
| Encoder gradient norm, λ·rate vs MSE (batch of 16) | **18.1×** | **18.2×** | The rate noise dominates encoder updates |
| Two λ·rate encoder gradients (batch of 16), cosine | −0.11, −0.07 | 0.04, −0.22 | Batch averaging and backpropagation do not rescue it |
| Rate term time per batch of 16 (uncompiled, synchronous) | 167 ms | 170 ms | v3 step ≈ 92 ms → 2.1–2.8× slower (my first probe: 98 ms) |

### 3.1 The gradient estimator cannot carry the signal at this dimensionality
A two-point zeroth-order estimate in d dimensions has a relative variance of about d/K. With
d = 16,384 and K = 4, its cosine to the true (smoothed) gradient is at most ~√(K/(K+d)) ≈ 0.016.
The measurements agree: the reference is itself noisy (two K = 2,000 estimates repeat at
0.02–0.04, which implies each correlates only ~0.15–0.2 with the truth). Correcting the measured
0.0013 for that gives ~0.006–0.009 between a K = 4 step and the true gradient. For K = 2,000
the direction-sampling theory alone predicts a repeatability of ~0.11. The lower measured
values show extra noise from the discrete byte sizes themselves (byte granularity, LZ match
boundaries). Increasing K enough to matter (thousands) is out of reach: K = 2,000 costs
~0.75 s per image per step, i.e. ~12 s per batch of 16.

### 3.2 It degrades the reconstruction learning
Adam normalizes each parameter's step by the running RMS of its gradient. With an encoder
gradient whose norm is 18× the MSE gradient and essentially random, the second moment is
dominated by noise, so the **effective learning rate of the MSE signal on the encoder drops
by about an order of magnitude**. Expect B's PSNR to fall behind v3 for reasons unrelated
to compressibility. In loss value too, λ·rate (≈ 0.001 × 1.8 bpp ≈ 0.0018) exceeds v3's
final MSE (≈ 0.001).

### 3.3 The only systematic push is "shrink the latents", and training cannot see its cost
The decoder is trained on **continuous** latents, and in-training validation and
checkpoint selection also use continuous latents. With frozen scales, shrinking `z` gives
fewer distinct symbols and therefore smaller files. The extra int8 quantization damage is
invisible until `evaluate.py`. Over 30k steps the noise averages out and this small
shrink bias is what accumulates. So any bpp reduction we observe will be hard to
distinguish from "coarser effective quantization", which the A side could also get for free
by changing its quantizer step. A fair comparison needs (a) quantization simulated in
training for both models and (b) A's own rate–distortion curve.

### 3.4 Training from scratch departs from the protocol and multiplies the cost
The cahier (§3) specifies: train an initial model, save a **common checkpoint**, then
**continue** A and B with comparable budgets. Training each λ from scratch for 30k steps at
2.1–2.8× the step time costs **~95–130 min per λ**. A 4–5 point sweep plus A therefore takes
~8–13 hours, and every run re-learns the same reconstruction. The checkpoint is now
published (below), so this is easy to fix.

### 3.5 Smaller points
- **bf16 latents in the loss.** Under autocast, `z` is bfloat16. With v3's step size
  (median 0.0047), bf16 resolution is coarser than one quantizer step for |z| ≳ 0.6. On
  real crops, **2.4%** of int8 symbols differ from the float32 symbols that evaluation
  produces. This is minor, but the loss is not measuring exactly the evaluated file.
- **Default evaluation recalibrates per model** (`quantization.calibration_file` is null in
  `zstd.yaml`, and a test asserts this). For the A/B comparison, the frozen file must be
  passed for **both** models; otherwise recalibration rescales B's latents. The README
  mentions the option; I'd make it the default for this experiment.
- `main` and the feature branch have diverged (`8996cb2`), so the merge into `train.py`
  needs care.

## 4. Proposal: keep "actual Zstd size" as the outcome, change what drives the gradient

### 4.1 Start from the common checkpoint (cahier §3)
Fine-tune **A (λ = 0)** and **B (λ > 0)** from `baseline_v3_best_step29000.pt` with the
same seed, data stream and budget, for example 5,000 steps with the learning rate decaying
from 1e-4 to 1e-5. At ~11 steps/s that is **~8 min per run**; A plus five λ values plus
evaluations come to about an hour. A must be fine-tuned too, not "v3 as is", so both get the
same extra training.

### 4.2 Simulate quantization in training for both A and B
Feed the decoder `z + scales · U(−½, ½)` with the **frozen** v3 scales (the standard
additive-noise relaxation of rounding), and log or select checkpoints on **int8** validation
PSNR. This closes the "shrink the latents for free" loophole of §3.3 and keeps A and B
symmetric.

### 4.3 Drive the gradient with a differentiable estimate of the bits that Zstd actually spends, and keep measuring real Zstd
Our evaluations show that, on int8 latents, Zstd mostly behaves like an order-0 entropy
coder:

| Evaluation (100 test images, int8) | Pearson r (Zstd bytes vs order-0 entropy bytes) | Zstd / entropy, median | range |
|---|---|---|---|
| v1 | 0.71 | 0.969 | 0.29–1.00 |
| v2 | 0.73 | 0.957 | 0.28–1.01 |
| v3 | 0.89 | 0.989 | 0.33–1.01 |

So a **per-channel entropy estimate of the noisy symbols** (a soft histogram, or a small
learned per-channel density as in Ballé et al.'s factorized prior), expressed in bits per
pixel, is an exact, low-variance, nearly free gradient source that tracks the real Zstd
size within a few percent for typical images. Its blind spot is LZ matching: on flat images
Zstd beats the entropy by up to 3×. That is acceptable for a first version and can be
reported as a limitation. **Keep your exact `measure()`** as a logged metric during training
(forward only: 16 compressions, ~15–20 ms per logged step) and for all reported numbers, so
every claim about size refers to the real Zstd file. Your finite-difference estimator can
stay in the code as an optional mode, with this probe documenting why it is not the default.

### 4.4 Compare full curves, not points
- **B:** 4–5 λ values, chosen with one or two short pilot runs so that B's bpp spans roughly
  1.0–1.5.
- **A:** a quantization-step sweep at evaluation (frozen scales × {1, 1.5, 2, 3, 4}, which
  needs a small `quantization.scale_multiplier` option). This gives A its own rate–distortion
  curve.
- B wins only if its curve lies above A's (cahier §4: smaller at equal quality or better at
  equal size). Report BD-rate if there are enough points, plus the JPEG curve we already
  have as context.

### 4.5 Housekeeping
- Use `quantization.calibration_file=<frozen v3 json>` as the default in the A/B configs.
- Merge `main` (`8996cb2`) into the feature line before adding more to `train.py`.

## 5. Decisions needed from us both

1. Fine-tune from v3 (cahier protocol, ~1 h for everything) instead of training from scratch (~8–13 h)?
2. Simulated quantization in training for both A and B, with int8 validation?
3. An entropy estimate as the gradient source, with real Zstd as the measured and reported outcome?
4. A's curve from a quantization-step sweep?

I'm happy to implement 4.1–4.4 on top of your branch if you agree, keeping your loss as an
option and your tests intact.

## Reproduce

```bash
gh release download baseline-v3 -R OussemaBenAmeur/Zstd-Optimized-Autoencoder && sha256sum -c SHA256SUMS
python diagnostics/zstd_gradient_probe.py --checkpoint baseline_v3_best_step29000.pt \
    --calibration results/baseline_v3/evaluation/quantization.json --output probe_v3.json
```
For the step-0 numbers, the same script runs on a checkpoint whose `model` weights come from
`AutoEncoder(**model_config)` after `torch.manual_seed(0)`, which is the initialization
`configs/zstd.yaml` trains from.
