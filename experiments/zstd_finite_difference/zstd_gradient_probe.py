"""Measure the quality and cost of the finite-difference Zstd-size gradient (zae/losses.py).

Uses a trained checkpoint, the frozen loss quantizer and real training crops. Reports:
  1. repeatability: cosine between independent gradient estimates (per image, latent space);
  2. agreement of the configured estimator with a high-K reference;
  3. what the reference gradient points to (latent value / sign = "shrink toward zero");
  4. encoder-parameter gradient norm of lambda*rate vs MSE, and repeatability in parameter space;
  5. wall time of the rate term for one training batch.

    python experiments/zstd_finite_difference/zstd_gradient_probe.py \
        --checkpoint baseline_v3_best_step29000.pt \
        --calibration experiments/baseline_v3/evaluation/quantization.json \
        --output /tmp/zstd_gradient_probe_v3.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run from anywhere in the repository

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from zae.data import TrainingCrops
from zae.losses import ZstdSizeLoss
from zae.model import AutoEncoder


def cosine(a, b):
    return F.cosine_similarity(a.flatten().float(), b.flatten().float().to(a.device), dim=0).item()


def latent_gradient(objective, z, size):
    z = z.detach().clone().requires_grad_()
    objective(z, size, size).backward()
    return z.grad.flatten()


def encoder_gradient(model, x, loss_fn):
    model.zero_grad(set_to_none=True)
    reconstruction, z = model(x)
    loss_fn(reconstruction, z).backward()
    return torch.cat([p.grad.flatten().clone() for p in model.encoder.parameters()])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--data-root", default=".")
    parser.add_argument("--lambda-rate", type=float, default=0.001)
    parser.add_argument("--directions", type=int, default=4)
    parser.add_argument("--perturbation-symbols", type=float, default=1.0)
    parser.add_argument("--reference-directions", type=int, default=2000)
    parser.add_argument("--images", type=int, default=4, help="images used for latent-space checks")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = AutoEncoder(**checkpoint["model_config"]).to(args.device)
    model.load_state_dict(checkpoint["model"])
    model.train()
    scales = json.loads(Path(args.calibration).read_text())["scales"]
    codec = OmegaConf.create(checkpoint["config"]["zstd"])

    def objective(directions):
        return ZstdSizeLoss(scales, 127, codec, args.perturbation_symbols, directions)

    root = Path(args.data_root).expanduser().resolve()
    files = [root / p for p in checkpoint["manifest"]["train"]]
    crops = TrainingCrops(files, args.crop_size, args.batch_size, seed=args.seed + 12345, flip=True)
    x = torch.stack([crops[i] for i in range(args.batch_size)]).to(args.device)
    with torch.no_grad():
        _, z = model(x)
    size = args.crop_size
    result = {"checkpoint_step": checkpoint["step"], "latent_values_per_image": z[0].numel(),
              "settings": vars(args) | {"checkpoint": Path(args.checkpoint).name}, "images": []}

    for index in range(args.images):
        zi = z[index:index + 1].float()
        rate = objective(1).measure(zi.cpu() / objective(1).scales, size, size).item()
        reference_a = latent_gradient(objective(args.reference_directions), zi, size)
        reference_b = latent_gradient(objective(args.reference_directions), zi, size)
        reference = (reference_a + reference_b) / 2
        estimates = [latent_gradient(objective(args.directions), zi, size) for _ in range(args.trials)]
        row = {
            "rate_bpp": rate,
            "reference_repeatability_cosine": cosine(reference_a, reference_b),
            "configured_vs_reference_cosine": sum(cosine(g, reference) for g in estimates) / args.trials,
            "configured_vs_configured_cosine": sum(cosine(estimates[i], estimates[i + 1])
                                                   for i in range(args.trials - 1)) / (args.trials - 1),
            "reference_vs_latent_cosine": cosine(reference, zi),
            "reference_vs_sign_cosine": cosine(reference, zi.sign()),
        }
        result["images"].append(row)
        print(f"image {index}: rate {rate:.3f} bpp | K={args.reference_directions} repeatability "
              f"{row['reference_repeatability_cosine']:+.3f} | K={args.directions} vs reference "
              f"{row['configured_vs_reference_cosine']:+.4f} | reference vs z {row['reference_vs_latent_cosine']:+.3f}, "
              f"vs sign(z) {row['reference_vs_sign_cosine']:+.3f}", flush=True)

    rate_objective = objective(args.directions)
    mse_gradient = encoder_gradient(model, x, lambda r, _: F.mse_loss(r, x))
    rate_gradients = [encoder_gradient(model, x, lambda _, zz: args.lambda_rate * rate_objective(zz, size, size))
                      for _ in range(3)]
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
    model.zero_grad(set_to_none=True)
    _, zz = model(x)
    started = time.perf_counter()
    (args.lambda_rate * rate_objective(zz, size, size)).backward()
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    result["encoder"] = {
        "mse_gradient_norm": mse_gradient.norm().item(),
        "lambda_rate_gradient_norm": rate_gradients[0].norm().item(),
        "rate_to_mse_norm_ratio": rate_gradients[0].norm().item() / mse_gradient.norm().item(),
        "rate_gradient_repeatability_cosine": [cosine(rate_gradients[0], rate_gradients[1]),
                                               cosine(rate_gradients[1], rate_gradients[2])],
        "rate_vs_mse_gradient_cosine": cosine(rate_gradients[0], mse_gradient),
        "rate_term_seconds_per_batch": seconds,
    }
    e = result["encoder"]
    print(f"encoder gradient norm: MSE {e['mse_gradient_norm']:.4g} | lambda*rate {e['lambda_rate_gradient_norm']:.4g} "
          f"({e['rate_to_mse_norm_ratio']:.1f}x) | rate repeatability {e['rate_gradient_repeatability_cosine'][0]:+.3f}, "
          f"{e['rate_gradient_repeatability_cosine'][1]:+.3f} | rate term {1000 * seconds:.0f} ms per batch of "
          f"{args.batch_size}", flush=True)
    summary = {key: sum(row[key] for row in result["images"]) / len(result["images"]) for key in result["images"][0]}
    result["image_mean"] = summary
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
