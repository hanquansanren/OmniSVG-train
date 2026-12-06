"""
Collect overnight eval results into logs/stage1/overnight_summary.md.

  python scripts/overnight_summary.py               # write the markdown table
  python scripts/overnight_summary.py --print_best  # print model.safetensors of the best night checkpoint

Complexity split: samples are halved by GT ink contour length (gt200), the same
definition used for the round-3 analysis.
"""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
SET = "real31_bin_synthlike"
BASELINE = ("R3_best (baseline)", "omnisvg_4b_a6000_20261108_055818", "best_model")


def contour_length(png: Path) -> int:
    m = np.asarray(Image.open(png).convert("L")) < 128
    inner = m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
    return int(m.sum() - inner.sum())


def complexity_halves():
    gt = sorted((REPO / "eval" / SET / "gt200").glob("*.png"))
    lengths = {p.stem: contour_length(p) for p in gt}
    med = np.median(list(lengths.values()))
    return {uid for uid, l in lengths.items() if l > med}


def read_metrics(metrics_dir: Path, complex_ids):
    summ = metrics_dir / "img2svg_summary.json"
    if not summ.exists():
        return None
    s = json.loads(summ.read_text())
    out = {k: s.get(k) for k in ("num_ok", "num_samples", "mse", "ssim", "lpips")}
    per = metrics_dir / "img2svg_per_sample.csv"
    if per.exists():
        rows = list(csv.DictReader(open(per)))
        def mean_lpips(sel):
            v = [float(r["lpips"]) for r in rows if sel(r["id"]) and r["lpips"] not in ("", "nan")]
            return float(np.mean(v)) if v else None
        out["lpips_simple"] = mean_lpips(lambda u: u not in complex_ids)
        out["lpips_complex"] = mean_lpips(lambda u: u in complex_ids)
    return out


def fmt(v, nd=3):
    return "-" if v is None else f"{v:.{nd}f}"


def row(name, step, m):
    return (f"| {name} | {step} | {m['num_ok']}/{m['num_samples']} | {fmt(m['mse'])} | {fmt(m['ssim'])} | "
            f"{fmt(m['lpips'])} | {fmt(m.get('lpips_simple'))} | {fmt(m.get('lpips_complex'))} |")


def step_key(name):
    m = re.search(r"step_(\d+)", name)
    return int(m.group(1)) if m else 1 << 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--print_best", action="store_true")
    ap.add_argument("--only", nargs="*", default=None, help="restrict --print_best to these run names")
    args = ap.parse_args()

    complex_ids = complexity_halves()
    runs = []
    reg = REPO / "logs" / "stage1" / "night_runs.tsv"
    if reg.exists():
        for line in reg.read_text().splitlines():
            parts = line.split("\t")
            if len(parts) >= 3:
                runs.append((parts[0], Path(parts[1]).name, parts[2]))

    entries = []  # (run name, step, metrics, weight path)
    bm = read_metrics(REPO / "eval_results" / f"{SET}_{BASELINE[1]}_{BASELINE[2]}" / "task1_img2svg_pp" / "metrics_cand1",
                      complex_ids)
    if bm:
        entries.append((BASELINE[0], BASELINE[2], bm, None))
    for name, run_base, status in runs:
        dirs = sorted((REPO / "eval_results").glob(f"{SET}_{run_base}_step_*"), key=lambda p: step_key(p.name))
        for d in dirs:
            m = read_metrics(d / "task1_img2svg_pp" / "metrics_cand1", complex_ids)
            if m:
                step = d.name[len(f"{SET}_{run_base}_"):]
                entries.append((f"{name} [{status}]", step, m,
                                REPO / "output" / run_base / step / "model.safetensors"))

    night = [e for e in entries if e[3] is not None and e[2]["lpips"] is not None]
    best = min(night, key=lambda e: e[2]["lpips"]) if night else None
    if args.print_best:
        if args.only:
            pool = [e for e in night if e[0].split(" [")[0] in args.only]
            best = min(pool, key=lambda e: e[2]["lpips"]) if pool else None
        if best and best[3].exists():
            print(best[3])
        return

    lines = [f"# Overnight results on `eval/{SET}` (post-processed, greedy rp 1.05)", "",
             "| run | step | valid | MSE | SSIM | LPIPS | LPIPS simple half | LPIPS complex half |",
             "|---|---|---|---|---|---|---|---|"]
    lines += [row(*e[:3]) for e in entries]
    if best:
        lines += ["", f"Best night checkpoint: **{best[0]} {best[1]}**, LPIPS {best[2]['lpips']:.3f} "
                      f"(baseline {fmt(bm['lpips']) if bm else '-'})", f"`{best[3]}`"]

    samp = sorted((REPO / "eval_results").glob(f"{SET}_samp*"))
    if samp:
        lines += ["", "## Multi-candidate sampling", "",
                  "| setting | selection | valid | MSE | SSIM | LPIPS | LPIPS simple half | LPIPS complex half |",
                  "|---|---|---|---|---|---|---|---|"]
        for d in samp:
            for label, md in (("first sample", d / "task1_img2svg_pp" / "metrics_cand1"),
                              ("input-IoU select, ref real31_bin", d / "iou_sel" / "metrics_cand1"),
                              ("oracle best-of-N by GT (upper bound)", d / "task1_img2svg_pp" / "metrics_candbest"),
                              ("STRATEGY: IoU select (ref = model input)", d / "strategy_sel" / "metrics_cand1"),
                              ("STRATEGY: + input-guided clean-up (final)", d / "strategy_final" / "metrics_cand1")):
                m = read_metrics(md, complex_ids)
                if m:
                    lines.append(row(d.name[len(SET) + 1:], label, m))

    out = REPO / "logs" / "stage1" / "overnight_summary.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
