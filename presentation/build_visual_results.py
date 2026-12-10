"""Generate scientific reconstruction crops and shared-scale error maps from saved weights.

Run from the repository root in the ml environment. No model training is performed.
"""
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import torch

from zae.codec import deserialize, latent_tensor, quantize, serialize
from zae.data import load_rgb
from zae.metrics import encode_padded, psnr, round_rgb, ssim
from zae.model import AutoEncoder

DEST = ROOT / "presentation/assets/visual_results"
CROP = 384
ERROR_MAX_RGB8 = 32
TRIALS = {"A_x1": ("A", 1), "B_x1": ("B", 1), "B_x8": ("B", 8)}
PANELS = [("0801", ["A_x1", "B_x1"]), ("0803", ["A_x1", "B_x1"]),
          ("0855", ["B_x1", "B_x8"])]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def main():
    DEST.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    calibration_path = ROOT / "experiments/baseline_v3/evaluation/quantization.json"
    calibration = json.loads(calibration_path.read_text())
    scales = torch.tensor(calibration["scales"], dtype=torch.float32, device=device).reshape(1, -1, 1, 1)
    models, checkpoints, hashes, expected = {}, {}, {}, {}
    for arm in ["A", "B"]:
        path = ROOT / f"outputs/zstd_actual_size/{arm}/train/last.pt"
        ck = torch.load(path, map_location="cpu", weights_only=False)
        models[arm] = AutoEncoder(**ck["model_config"]).to(device).eval()
        models[arm].load_state_dict(ck["model"])
        checkpoints[arm], hashes[arm] = ck, digest(path)
        with (ROOT / f"experiments/zstd_actual_size/{arm}/test_per_image.csv").open() as stream:
            expected[arm] = {(row["image"], row["branch"]): row for row in csv.DictReader(stream)}
    assert checkpoints["A"]["manifest"] == checkpoints["B"]["manifest"]
    codec = OmegaConf.create(checkpoints["A"]["config"]["zstd"])
    report = {"device": str(device), "crop_size": CROP, "error_definition": "mean absolute RGB difference in RGB8 units",
              "error_scale_rgb8": [0, ERROR_MAX_RGB8], "error_colormap": "magma",
              "calibration_sha256": digest(calibration_path), "checkpoint_sha256": hashes,
              "metrics_scope": "full-resolution image; displayed panels are identical center crops", "images": {}}
    for name, trials in PANELS:
        path = ROOT / f"Datasets/DIV2K_valid_HR/{name}.png"
        assert path.relative_to(ROOT).as_posix() in checkpoints["A"]["manifest"]["test"]
        x = load_rgb(path).unsqueeze(0).to(device)
        h, w = x.shape[-2:]
        top, left = (h - CROP) // 2, (w - CROP) // 2
        original = x[0, :, top:top+CROP, left:left+CROP].permute(1, 2, 0).cpu().numpy()
        Image.fromarray(np.rint(original * 255).astype(np.uint8)).save(DEST / f"{name}_original.png")
        entry = {"source_sha256": digest(path), "height": h, "width": w,
                 "crop_top": top, "crop_left": left, "trials": {}}
        for trial in trials:
            arm, multiplier = TRIALS[trial]
            model = models[arm]
            z = encode_padded(model, x)
            step = scales * multiplier
            q = quantize(z, step, 127)[0].cpu().numpy()
            metadata = {"image_height": h, "image_width": w, "quantized": True,
                        "scales": step.flatten().tolist(), "checkpoint_sha256": hashes[arm]}
            blob = serialize(q, metadata, codec)
            restored, info = deserialize(blob)
            assert restored.tobytes() == q.tobytes()
            reconstruction = round_rgb(model.decode(latent_tensor(restored, info, device))[..., :h, :w])
            quality = psnr(reconstruction, x).item()
            similarity = ssim(reconstruction, x).item()
            branch = "int8" if multiplier == 1 else f"int8_x{multiplier}"
            row = expected[arm][(path.name, branch)]
            assert len(blob) == int(row["zstd_file_bytes"]), (name, trial, "stored size differs")
            assert abs(quality - float(row["psnr_db"])) < 0.001, (name, trial, "PSNR differs")
            assert abs(similarity - float(row["ssim"])) < 0.0001
            crop = reconstruction[0, :, top:top+CROP, left:left+CROP].permute(1, 2, 0).cpu().numpy()
            error = np.abs(crop - original).mean(axis=2) * 255
            Image.fromarray(np.rint(crop * 255).astype(np.uint8)).save(DEST / f"{name}_{trial}_reconstruction.png")
            plt.imsave(DEST / f"{name}_{trial}_error.png", error, cmap="magma", vmin=0, vmax=ERROR_MAX_RGB8)
            entry["trials"][trial] = {"arm": arm, "quantizer_multiplier": multiplier,
                "psnr_db": quality, "ssim": similarity, "zstd_file_bytes": len(blob),
                "bpp": 8 * len(blob) / (h * w), "crop_mean_absolute_error_rgb8": float(error.mean()),
                "error_saturated_fraction": float((error > ERROR_MAX_RGB8).mean()), "zstd_roundtrip_exact": True}
            print(name, trial, f"{quality:.3f} dB; {entry['trials'][trial]['bpp']:.3f} bpp; verified against saved test CSV", flush=True)
            del z, reconstruction
            if device.type == "cuda":
                torch.cuda.empty_cache()
        report["images"][name] = entry
    fig, ax = plt.subplots(figsize=(5.2, .55))
    gradient = np.linspace(0, ERROR_MAX_RGB8, 512).reshape(1, -1)
    ax.imshow(gradient, cmap="magma", vmin=0, vmax=ERROR_MAX_RGB8, aspect="auto", extent=(0, ERROR_MAX_RGB8, 0, 1))
    ax.set_yticks([]); ax.set_xticks([0, 8, 16, 24, 32]); ax.tick_params(labelsize=12)
    for spine in ax.spines.values(): spine.set_visible(False)
    fig.savefig(DEST / "error_scale.png", dpi=180, bbox_inches="tight", pad_inches=.03)
    plt.close(fig)
    (DEST / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
