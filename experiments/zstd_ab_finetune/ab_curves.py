"""Rate-distortion comparison of models A and B (cahier des charges §4).

Each evaluate.py summary.json holds one point per quantization step (branches int8 and
int8_x<m>, all with the same frozen scheme). For every B point this reports, by linear
interpolation along A's curve in log(bpp):
  - A's PSNR/SSIM at B's size          (gain at equal size)
  - A's size at B's PSNR               (gain at equal quality: bits saved by B)
A gain counts only where B's point lies inside A's measured range and beats A's curve.

    python experiments/zstd_ab_finetune/ab_curves.py --out experiments/zstd_ab_finetune/ab_curves.png \
        A=outputs/.../summary.json B_lambda0.001=outputs/.../summary.json \
        [--jpeg experiments/references/jpeg/evaluation/jpeg_summary.json]
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from zae import plots  # noqa: E402


def curve(summary_path):
    summary = json.loads(Path(summary_path).read_text())
    points = []
    for branch, values in summary.items():
        if branch == "int8" or branch.startswith("int8_x"):
            multiplier = 1.0 if branch == "int8" else float(branch.removeprefix("int8_x"))
            points.append({"branch": branch, "step_multiplier": multiplier, "bpp": values["bpp_after_zstd"],
                           "psnr": values["psnr_mean"], "ssim": values["ssim_mean"]})
    return sorted(points, key=lambda p: p["bpp"])


def interpolate(points, x_key, y_key, x, log_x=False):
    pairs = sorted((p[x_key], p[y_key]) for p in points)
    xs = [math.log(a) if log_x else a for a, _ in pairs]
    ys = [b for _, b in pairs]
    x = math.log(x) if log_x else x
    if not xs[0] <= x <= xs[-1]:
        return None
    value = float(np.interp(x, xs, ys))
    return value


def compare(reference, candidate):
    rows = []
    for point in candidate:
        psnr_at_rate = interpolate(reference, "bpp", "psnr", point["bpp"], log_x=True)
        ssim_at_rate = interpolate(reference, "bpp", "ssim", point["bpp"], log_x=True)
        # A's PSNR is monotone in bpp along the step sweep; interpolate log(bpp) against PSNR.
        log_bpp = interpolate([{"psnr": p["psnr"], "lb": math.log(p["bpp"])} for p in reference], "psnr", "lb",
                              point["psnr"])
        rows.append({**point,
                     "reference_psnr_at_same_bpp": psnr_at_rate,
                     "psnr_gain_db": None if psnr_at_rate is None else point["psnr"] - psnr_at_rate,
                     "reference_ssim_at_same_bpp": ssim_at_rate,
                     "reference_bpp_at_same_psnr": None if log_bpp is None else math.exp(log_bpp),
                     "bits_saved_at_same_psnr": None if log_bpp is None else 1 - point["bpp"] / math.exp(log_bpp)})
    return rows


def figure(curves, path, jpeg=None, title=""):
    plots._style()
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    colors = [plots.BLUE, plots.ORANGE, plots.AQUA, plots.VIOLET]
    for ax, key, label in [(axes[0], "psnr", "PSNR (dB)"), (axes[1], "ssim", "SSIM")]:
        if jpeg:
            ax.plot([p["bpp"] for p in jpeg], [p[key + "_mean"] for p in jpeg], color=plots.REFERENCE,
                    marker="o", markersize=3, linewidth=1.2, label="JPEG (context)")
        for index, (name, points) in enumerate(curves.items()):
            color = colors[index % len(colors)]
            ax.plot([p["bpp"] for p in points], [p[key] for p in points], color=color, marker="o", label=name)
            base = next(p for p in points if p["branch"] == "int8")
            ax.scatter([base["bpp"]], [base[key]], s=90, marker="D", color=color, edgecolor="white",
                       linewidth=2, zorder=5)
        if key == "psnr":
            ax.set_ylim(bottom=24)
        ax.set_xscale("log")
        # Focus on the range where the curves can be compared; collapsed coarse-step points are noted.
        ax.set_xlim(0.3, 2.0)
        hidden = sum(p["bpp"] < 0.3 for points in curves.values() for p in points)
        if hidden:
            ax.annotate(f"{hidden} coarse-step points below 0.3 bpp not shown", (0.01, 0.02),
                        xycoords="axes fraction", color=plots.MUTED, fontsize=7)
        ax.set_xlabel("bits per pixel after Zstd (log scale); points = quantizer step ×1, ×2, …; ◆ = ×1")
        ax.set_ylabel(label)
        ax.set_title(f"{label.split(' ')[0]} versus Zstd size")
        ax.legend(loc="lower right")
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold", color=plots.TEXT)
    return plots._save(fig, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="label=summary.json; the first is the reference (A)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--jpeg")
    args = parser.parse_args()
    curves = {label: curve(path) for label, path in (item.split("=", 1) for item in args.runs)}
    reference_name = next(iter(curves))
    result = {"reference": reference_name, "curves": curves, "comparisons": {}}
    for name, points in list(curves.items())[1:]:
        rows = compare(curves[reference_name], points)
        result["comparisons"][name] = rows
        print(f"\n{name} vs {reference_name}")
        print(f"{'step':>5} {'bpp':>7} {'PSNR':>7} {'SSIM':>7} | {'ref PSNR@bpp':>12} {'gain dB':>8} | "
              f"{'ref bpp@PSNR':>12} {'bits saved':>10}")
        for row in rows:
            gain = "out of range" if row["psnr_gain_db"] is None else f"{row['reference_psnr_at_same_bpp']:12.3f} {row['psnr_gain_db']:+8.3f}"
            saved = "out of range" if row["bits_saved_at_same_psnr"] is None else f"{row['reference_bpp_at_same_psnr']:12.4f} {100 * row['bits_saved_at_same_psnr']:9.1f}%"
            print(f"×{row['step_multiplier']:<4g} {row['bpp']:7.4f} {row['psnr']:7.3f} {row['ssim']:7.4f} | {gain:>21} | {saved:>23}")
    print(f"\n{reference_name} curve: " + ", ".join(f"×{p['step_multiplier']:g}: {p['bpp']:.4f} bpp {p['psnr']:.3f} dB"
                                                 for p in curves[reference_name]))
    jpeg = json.loads(Path(args.jpeg).read_text())["curve"] if args.jpeg else None
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(figure(curves, out, jpeg, "Model A vs model B — 100 test images, int8 + Zstd, frozen quantizer"))


if __name__ == "__main__":
    main()
