"""Compare actual-size runs without assuming quantizer sweeps are monotone."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.zstd_ab_finetune.ab_curves import curve, compare, interpolate


def frontier(points, metric="psnr"):
    return sorted([p for p in points if not any(
        q["bpp"] <= p["bpp"] and q[metric] >= p[metric]
        and (q["bpp"] < p["bpp"] or q[metric] > p[metric]) for q in points
    )], key=lambda p: p["bpp"])


def compare_curves(reference, candidate):
    rows = compare(frontier(reference), candidate)
    for row in rows:
        value = interpolate(frontier(reference, "ssim"), "bpp", "ssim", row["bpp"], log_x=True)
        row["reference_ssim_at_same_bpp"] = value
        row["ssim_gain"] = None if value is None else row["ssim"] - value
    return rows


def refresh():
    project = Path(__file__).resolve().parents[2]
    root = project / "outputs/zstd_actual_size"
    report = project / "experiments/zstd_actual_size/results.json"
    result = json.loads(report.read_text())
    result["comparison_method"] = "Separate PSNR/SSIM Pareto frontiers; linear interpolation in log(bpp); no extrapolation"
    for split in ["validation", "test"]:
        reference = curve(root / "A" / split / "summary.json")
        result["comparisons"][split] = compare_curves(reference, curve(root / "B" / split / "summary.json"))
        result.setdefault("reference_psnr_frontiers", {})[split] = frontier(reference)
    report.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    refresh()
