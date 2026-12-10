"""Run the prespecified actual-Zstd-size A/B experiment in the active Python environment."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
ROOT = PROJECT / "outputs/zstd_actual_size"
REPORT = PROJECT / "experiments/zstd_actual_size"


def run_stage(arm, stage, arguments):
    output = ROOT / arm / stage
    output.mkdir(parents=True, exist_ok=True)
    sentinel = output / ("training_summary.json" if stage == "train" else "summary.json")
    if sentinel.exists():
        print(f"Already complete: {arm}/{stage}", flush=True)
        return
    command = [sys.executable, *arguments, f"hydra.run.dir={output}"]
    if stage == "train" and (output / "last.pt").exists():
        command.append(f"training.resume_checkpoint={output / 'last.pt'}")
    print(f"START {arm}/{stage}: {' '.join(command)}", flush=True)
    with (output / "launcher.log").open("a") as stream:
        subprocess.run(command, cwd=PROJECT, stdout=stream, stderr=subprocess.STDOUT,
                       env={**os.environ, "MLFLOW_DISABLE_AGENT_HINT": "1"}, check=True)
    print(f"DONE {arm}/{stage}", flush=True)


def main():
    started = time.time()
    os.chdir(PROJECT)
    ROOT.mkdir(parents=True, exist_ok=True)
    state = {"status": "running", "started_unix": started, "pid": os.getpid()}
    (ROOT / "status.json").write_text(json.dumps(state, indent=2))
    try:
        for arm, weight in [("A", 0), ("B", 0.0001)]:
            common = ["--config-name", "zstd_actual_size",
                      f"experiment.name=actual_zstd_{arm}", f"training.zstd_loss.lambda_rate={weight}"]
            run_stage(arm, "train", ["train.py", *common])
        for split in ["validation", "test"]:
            for arm, weight in [("A", 0), ("B", 0.0001)]:
                common = ["--config-name", "zstd_actual_size",
                          f"experiment.name=actual_zstd_{arm}", f"training.zstd_loss.lambda_rate={weight}"]
                run_stage(arm, split, ["evaluate.py", *common, f"evaluation.split={split}",
                                      f"evaluation.checkpoint={ROOT / arm / 'train/last.pt'}"])
        from experiments.zstd_ab_finetune.ab_curves import curve
        from experiments.zstd_actual_size.analysis import compare_curves, frontier
        result = {"arms": {}, "comparisons": {}, "seconds": time.time() - started}
        for arm in ["A", "B"]:
            destination = REPORT / arm
            destination.mkdir(exist_ok=True)
            for name in ["history.json", "training_summary.json", "config.yaml", "environment.json"]:
                shutil.copy2(ROOT / arm / "train" / name, destination / name)
            result["arms"][arm] = {}
            for split in ["validation", "test"]:
                for name in ["summary.json", "per_image.csv", "latent_stats.json", "quantization.json"]:
                    shutil.copy2(ROOT / arm / split / name, destination / f"{split}_{name}")
                result["arms"][arm][split] = json.loads((ROOT / arm / split / "summary.json").read_text())
        for split in ["validation", "test"]:
            result["comparisons"][split] = compare_curves(curve(ROOT / "A" / split / "summary.json"),
                                                     curve(ROOT / "B" / split / "summary.json"))
            result.setdefault("reference_psnr_frontiers", {})[split] = frontier(
                curve(ROOT / "A" / split / "summary.json"))
        result["comparison_method"] = "Separate PSNR/SSIM Pareto frontiers; linear interpolation in log(bpp); no extrapolation"
        (REPORT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
        state.update(status="complete", seconds=time.time() - started)
        print(json.dumps({"status": "complete", "results": str(REPORT / "results.json"),
                          "seconds": state["seconds"]}), flush=True)
    except BaseException as error:
        state.update(status="failed", error=str(error), seconds=time.time() - started)
        raise
    finally:
        (ROOT / "status.json").write_text(json.dumps(state, indent=2) + "\n")


if __name__ == "__main__":
    main()
