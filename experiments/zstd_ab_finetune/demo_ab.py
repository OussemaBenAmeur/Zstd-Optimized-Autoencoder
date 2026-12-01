"""One-figure demo: the same test images stored by model A and model B (int8 + real Zstd).

    python experiments/zstd_ab_finetune/demo_ab.py --a outputs/ft_A_lambda0/<run>/last.pt \
        --b outputs/ft_B_lambda0.001/<run>/last.pt --out experiments/zstd_ab_finetune/demo.png
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from zae import plots  # noqa: E402
from zae.codec import calibration_path, quantize, serialize  # noqa: E402
from zae.data import load_rgb  # noqa: E402
from zae.metrics import encode_padded, psnr, round_rgb  # noqa: E402
from zae.model import AutoEncoder  # noqa: E402


def load(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = AutoEncoder(**checkpoint["model_config"]).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    return model, checkpoint


@torch.inference_mode()
def store_and_decode(model, x, scales, codec):
    h, w = x.shape[-2:]
    z = encode_padded(model, x)
    q = quantize(z, scales)
    metadata = {"image_height": h, "image_width": w, "quantized": True,
                "scales": scales.flatten().tolist(), "checkpoint_sha256": "0" * 64}
    size = len(serialize(q[0].cpu().numpy(), metadata, codec))
    reconstruction = round_rgb(model.decode(q.float() * scales)[..., :h, :w])
    return reconstruction, size


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", required=True)
    parser.add_argument("--b", required=True)
    parser.add_argument("--calibration", default="experiments/baseline_v3/evaluation/quantization.json")
    parser.add_argument("--images", nargs="+", default=["0801.png", "0803.png", "0855.png"])
    parser.add_argument("--crop", type=int, default=320)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_a, checkpoint = load(args.a, device)
    model_b, _ = load(args.b, device)
    codec = OmegaConf.create(checkpoint["config"]["zstd"])
    scales = torch.tensor(json.loads(calibration_path(args.calibration).read_text())["scales"], device=device).reshape(1, -1, 1, 1)
    root = Path(checkpoint["config"]["data"]["root"]).expanduser().resolve()
    tests = {Path(p).name: root / p for p in checkpoint["manifest"]["test"]}

    plots._style()
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(args.images), 3, figsize=(13.5, 4.75 * len(args.images)), squeeze=False,
                             constrained_layout=True)
    for row, name in zip(axes, args.images):
        path = tests[name]
        x = load_rgb(path).unsqueeze(0).to(device)
        h, w = x.shape[-2:]
        results = {"A": store_and_decode(model_a, x, scales, codec), "B": store_and_decode(model_b, x, scales, codec)}
        top, left = (h - args.crop) // 2, (w - args.crop) // 2

        def crop(image):
            return image[0, :, top:top + args.crop, left:left + args.crop].permute(1, 2, 0).cpu().numpy()

        png_kib = path.stat().st_size / 1024
        row[0].imshow(crop(x))
        row[0].set_title(f"{name} original\nPNG {png_kib:,.0f} KiB", loc="left")
        for ax, label, color in [(row[1], "A", plots.BLUE), (row[2], "B", plots.ORANGE)]:
            reconstruction, size = results[label]
            ax.imshow(crop(reconstruction))
            title = "A: reconstruction loss" if label == "A" else "B: + Zstd-oriented loss (λ=0.001)"
            ax.set_title(f"{title}\n{size / 1024:,.0f} KiB  ·  {psnr(reconstruction, x).item():.2f} dB",
                         loc="left", color=color)
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for spine in ax.spines.values():
                spine.set_visible(False)
        a_size, b_size = results["A"][1], results["B"][1]
        row[2].annotate(f"{100 * (1 - b_size / a_size):.0f}% smaller than A", (0.98, 0.03), xycoords="axes fraction",
                        ha="right", va="bottom", fontsize=11, fontweight="bold", color="white",
                        bbox={"boxstyle": "round,pad=0.3", "facecolor": plots.ORANGE, "edgecolor": "none"})
    fig.suptitle("Same images, same decoder size, int8 + real Zstd files (full image sizes; center crops shown)\n"
                 "100-image test set: A 1.57 bpp / 33.09 dB  ·  B 0.735 bpp / 31.82 dB  →  B −53% size, −1.3 dB",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=plots.TEXT)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main()
