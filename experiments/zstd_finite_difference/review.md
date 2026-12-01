# Review: `feat/zstd-oriented-loss` (actual Zstd-size loss)

Reviewer: Yacin · Reviewed commit: `0911b8a` ("Penalize actual Zstd sizes and restore the v3
forward pipeline"), plus `8996cb2` on `main` · All measurements are reproducible with
[`zstd_gradient_probe.py`](zstd_gradient_probe.py) and the
[`baseline-v3` release](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/releases/tag/baseline-v3).

The review records the state at commit `0911b8a`. [Follow-up A/B results](../zstd_ab_finetune/README.md)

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
cleanly.

**What I propose is not a redesign. It is three targeted changes to this branch**, each tied
to an explicit cahier requirement (§4). Your real-Zstd measurement stays the loss value
that is logged and reported; only the gradient source, the starting point and the decoder
input change. **The v3 checkpoint is now available** as a release, so the experiment can
start from the common checkpoint as the cahier requires.

---

## 1. What the branch does (as I understand it)

| Part | Behaviour |
|---|---|
| `experiments/zstd_finite_difference/config.yaml` | Inherits `baseline_v3`; sets `training.loss=mse_zstd`, `lambda_rate=0.001`, `perturbation_symbols=1.0`, `directions=4`, and the frozen quantizer `experiments/baseline_v3/evaluation/quantization.json`. |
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

Method: `zstd_gradient_probe.py` with your `zae/losses.py` unchanged, 256² real
training crops, the frozen v3 quantizer, λ = 0.001, σ = 1 symbol, K = 4. Two model states: the
trained **v3** checkpoint (step 29k) and the **seeded initialization** (step 0) that
`experiments/zstd_finite_difference/config.yaml` actually starts from. Each image's latent has **16,384** values. Raw
output: `probes/zstd_gradient_probe_{v3,init}.json`.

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
by changing its quantizer step. A fair comparison needs quantization simulated in training
for both models (change 3 in §4) and, if B does not dominate A outright, a comparison at equal
quality (§4.4).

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

## 4. Proposal: three targeted changes to this branch

Everything else in the branch stays: the frozen quantizer, the real codec and `measure()`,
the configs, exact resume, the λ = 0 control and your tests.

| # | Change | Cahier requirement it serves | Why your branch does not meet it yet |
|---|---|---|---|
| 1 | Fine-tune **A (λ = 0)** and **B (λ > 0)** from the `baseline-v3` release, with the same seed, data stream and number of steps | §3 steps 1–2: common checkpoint, then **continue** A and B with comparable budgets | Each λ trains from scratch (§3.4) |
| 2 | **Backward only:** take the rate gradient from the byte entropy of the noisy int8 latent; **keep the forward value = your exact Zstd bpp** | §3: R̂ must be a **differentiable** approximation, designed **and tested** to be usable by backpropagation | The finite-difference gradient is measurably noise (§3.1–3.2) |
| 3 | Decoder input `z + scales · U(−½, ½)` (frozen v3 scales) in **both** A and B; log int8 validation PSNR | §3: "taking quantization into account" | The decoder never sees quantization, so the shrink bias is invisible (§3.3) |

### 4.1 Common checkpoint (change 1)
For example 5,000 fine-tuning steps with the learning rate decaying from 1e-4 to 1e-5, at ~11
steps/s: **~8 min per run**. A must be fine-tuned too, not taken as "v3 as is", so both models
get the same extra training. If B has too little room to move, the budget can go to ~10k steps
(still ~2 h for A plus five λ values, evaluations included).

### 4.2 Gradient source (change 2): entropy of the bytes Zstd codes
Zstd codes literal bytes with **one Huffman table per block (≤ 128 KB)**, built from the
**pooled** byte histogram of that block, not one table per channel. A 256² training crop's latent
is 16 KB, i.e. one block. The matching approximation is therefore the **order-0 entropy of the
whole latent's bytes**, made differentiable with a soft histogram over the noisy symbols and
expressed in bits per pixel. A per-channel estimate would be optimistic: it would reward
between-channel differences that Zstd cannot exploit.

Evidence that this quantity tracks the real file size (int8, 100 test images; "entropy" =
pooled order-0 entropy of the latent bytes, as computed by `evaluate.py`):

| Evaluation | Pearson r (Zstd bytes vs entropy bytes) | Zstd / entropy, median | range |
|---|---|---|---|
| v1 | 0.71 | 0.969 | 0.29–1.00 |
| v2 | 0.73 | 0.957 | 0.28–1.01 |
| v3 | 0.89 | 0.989 | 0.33–1.01 |

Implementation: in `_ZstdBpp`, `forward` stays as it is (real Zstd bpp), and `backward` returns
the gradient of the entropy estimate, rescaled to bpp, instead of the probe estimate. The
probe estimator can remain as an option (`training.zstd_loss.gradient: entropy|finite_difference`).

### 4.3 Quantization in training (change 3)
Additive uniform noise of one quantizer step is the standard differentiable stand-in for
rounding. Applied identically to A and B, it keeps A a pure reconstruction-loss model (cahier
§2) while making B pay, during training, for any latent shrinkage it is pushed toward.

### 4.4 Evaluation, without extra machinery
- Evaluate A and B with **the same frozen quantizer**
  (`quantization.calibration_file=experiments/baseline_v3/evaluation/quantization.json`), not per-model
  recalibration.
- **Gain criterion (cahier §4):** if a B point is both smaller and at least as good as A,
  the gain is established directly.
- **Only if not:** sweep the quantization step (frozen scales × a few factors) for **A and
  B alike**, quantizing each encoded image at all steps in one evaluation pass (~5–6 min
  per model). This compares curves rather than single points. The scheme stays the same; only
  the step changes.

### 4.5 Open risks, stated up front
- **Not yet run.** The probe shows that the current gradient does not work. It does not show
  that the proposed one produces a gain; a negative result remains possible and reportable (§4).
- **Zstd's LZ matching is not modelled.** On flat images Zstd beats the entropy by up to 3×,
  and an entropy-driven B cannot learn to create such repetitions. Mitigation: the reported
  sizes are always real Zstd; we log real Zstd vs the estimate during B's training and report
  how well changes in one track changes in the other.
- **Fine-tuning headroom.** 5k steps may be too short for large changes; see 4.1.

### 4.6 Cost

| | Current branch | With the three changes |
|---|---|---|
| Gradient | cosine ≈ 0.001 with its expectation | Exact gradient of the estimate |
| Step time | 2.1–2.8× v3 | ≈ v3 + a few % (histogram), + ~18 ms on logging steps (real Zstd) |
| Per λ | ~95–130 min (from scratch) | ~8–10 min (fine-tune) |
| A + 5 λ + evaluations | ~8–13 h | ~1–2 h (+ ~1 h only if the step sweep is needed) |

Housekeeping: merge `main` (`8996cb2`) into the feature line before further `train.py` changes.

## 5. Decisions needed from us both

1. Fine-tune A and B from the `baseline-v3` release (change 1)?
2. Keep the real Zstd value in the forward pass and take the gradient from the whole-latent byte entropy (change 2)?
3. Simulated quantization at the decoder input for both models (change 3)?

The step sweep and the extra analyses are decided **after** the first results, only if needed.
I'm happy to implement changes 1–3 on top of your branch, keeping your estimator as an option
and your tests intact.

## Reproduce

```bash
gh release download baseline-v3 -R OussemaBenAmeur/Zstd-Optimized-Autoencoder && sha256sum -c SHA256SUMS
python experiments/zstd_finite_difference/zstd_gradient_probe.py --checkpoint baseline_v3_best_step29000.pt \
    --calibration experiments/baseline_v3/evaluation/quantization.json --output probe_v3.json
```
For the step-0 numbers, the same script runs on a checkpoint whose `model` weights come from
`AutoEncoder(**model_config)` after `torch.manual_seed(0)`, which is the initialization
`experiments/zstd_finite_difference/config.yaml` trains from.
