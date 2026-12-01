"""Compare fine-tuning runs A (lambda 0) and B (lambda > 0) from their live training logs.

Reads the "[val]" lines (int8 PSNR, SSIM, real Zstd bpp) and applies the stop rules agreed
before the sweep, so compute is not spent on a run that is clearly not working:

  A1  A's int8 PSNR falls more than 1 dB below its first validation          -> stop A
  B1  from step 2000, B's Zstd bpp is not at least 1% below A's               -> lambda too small
  B2  B loses more than 3 dB int8 PSNR versus A while saving less than 20%    -> bad trade-off
  W   any "Skipped update" or "Possible divergence" warning                   -> stop

    python experiments/zstd_ab_finetune/ab_monitor.py runs/ft_A_lambda0.log runs/ft_B_lambda0.001.log
"""
import re
import sys
from pathlib import Path

PATTERN = re.compile(r"\[val\]\s+step (\d+)/\d+ .*?int8 ([\d.]+) dB / SSIM ([\d.]+) at ([\d.]+) bpp Zstd")


def read(path):
    text = Path(path).read_text(errors="replace")
    rows = {int(m[1]): {"psnr": float(m[2]), "ssim": float(m[3]), "bpp": float(m[4])} for m in PATTERN.finditer(text)}
    warnings = len(re.findall(r"Skipped update|Possible divergence", text))
    return rows, warnings, "exit=" in text


def main(a_log, *b_logs):
    a, a_warn, a_done = read(a_log)
    verdicts = []
    if a:
        first = a[min(a)]["psnr"]
        worst = min(r["psnr"] for r in a.values())
        if first - worst > 1.0:
            verdicts.append(f"A1 STOP A: int8 PSNR fell {first - worst:.2f} dB below its first validation")
    if a_warn:
        verdicts.append(f"W STOP A: {a_warn} divergence/skip warnings")
    for b_log in b_logs:
        b, b_warn, b_done = read(b_log)
        name = Path(b_log).stem
        print(f"\n{name}  ({'finished' if b_done else 'running'})")
        print(f"{'step':>6} | {'A PSNR':>7} {'A bpp':>7} | {'B PSNR':>7} {'B bpp':>7} | {'dPSNR':>6} {'bpp saved':>9}")
        for step in sorted(b):
            row = b[step]
            ref = a.get(step)
            if ref is None:
                print(f"{step:>6} | {'-':>7} {'-':>7} | {row['psnr']:7.3f} {row['bpp']:7.4f} |")
                continue
            d_psnr = row["psnr"] - ref["psnr"]
            saved = 1 - row["bpp"] / ref["bpp"]
            print(f"{step:>6} | {ref['psnr']:7.3f} {ref['bpp']:7.4f} | {row['psnr']:7.3f} {row['bpp']:7.4f} | "
                  f"{d_psnr:+6.2f} {100 * saved:8.1f}%")
            if step >= 2000 and saved < 0.01:
                verdicts.append(f"B1 STOP {name} at step {step}: only {100 * saved:.1f}% smaller than A")
            if d_psnr < -3.0 and saved < 0.20:
                verdicts.append(f"B2 STOP {name} at step {step}: {d_psnr:+.2f} dB for {100 * saved:.1f}% saving")
        if b_warn:
            verdicts.append(f"W STOP {name}: {b_warn} divergence/skip warnings")
    print("\nA:", {s: (round(r["psnr"], 3), round(r["bpp"], 4)) for s, r in sorted(a.items())})
    print("\n".join(verdicts) if verdicts else "\nNo stop rule triggered.")
    return 1 if verdicts else 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    raise SystemExit(main(*sys.argv[1:]))
