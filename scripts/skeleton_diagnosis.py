#!/usr/bin/env python3
"""
二阶段失败诊断：预测骨架 vs GT 骨架（json 的 skeleton_svg，即缺失笔画的骨架），并与补全的 TP/FP/FN 对照。

骨架在 200×200 上栅格化为 1px 折线，容差 TOL px 内算命中:
  skel_recall    GT 骨架像素中，距预测骨架 ≤ TOL 的比例（低 → 漏预测骨架 → 漏补/蓝）
  skel_precision 预测骨架像素中，距 GT 骨架 ≤ TOL 的比例（低 → 骨架偏移/多出 → 多补/红）
补全指标取自 eval_completion_finegrained.py 的 per_sample/<variant>_ours_best.csv。

用法: python scripts/skeleton_diagnosis.py [--variant relaxed] [--tol 4]
输出: figures/stage2_v12_final/failure/skeleton_diagnosis.csv，并打印骨架指标与补全 recall/FP 的 Spearman 相关
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage, stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import eval_completion_finegrained as fg  # noqa: E402

TEST_DIR = fg.TEST_DIR
MET = REPO / "figures" / "stage2_v12_finegrained" / "per_sample"
OUT = REPO / "figures" / "stage2_v12_final" / "failure"


def cot_dir(variant):
    suffix = "_relaxed" if variant == "relaxed" else "_skel"
    return REPO / "eval_results" / (fg.RUNS["ours_best"] + suffix) / "task2_complete" / "cot"


def polylines_from_d(d):
    lines = []
    for seg in re.split(r"(?=M)", d or ""):
        nums = [float(v) for v in re.findall(r"-?\d+\.?\d*", seg)]
        pts = [p for p in zip(nums[0::2], nums[1::2]) if p != (0.0, 0.0)]
        if len(pts) >= 2:
            lines.append(pts)
    return lines


def polylines_from_svgs(svgs):
    out = []
    for s in svgs or []:
        for d in re.findall(r'\sd="([^"]*)"', s or ""):
            out += polylines_from_d(d)
    return out


def raster(lines, size=200):
    im = Image.new("L", (size, size), 0)
    dr = ImageDraw.Draw(im)
    for pts in lines:
        dr.line(pts, fill=255, width=1)
    return np.asarray(im) > 0


def gt_skeleton(uid):
    return polylines_from_d(json.loads((TEST_DIR / "json" / f"{uid}.json").read_text())["skeleton_svg"])


def pred_skeleton(uid, variant):
    f = cot_dir(variant) / f"{uid}.json"
    return polylines_from_svgs(json.loads(f.read_text())["skeleton_svgs"]) if f.exists() else []


def match(a, b, tol):
    """a 中距 b ≤ tol 的像素比例；a 为空返回 None。"""
    if a.sum() == 0:
        return None
    if b.sum() == 0:
        return 0.0
    dist = ndimage.distance_transform_edt(~b)
    return float((dist[a] <= tol).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="relaxed")
    ap.add_argument("--tol", type=float, default=4.0)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    comp = {r["id"]: r for r in csv.DictReader(open(MET / f"{a.variant}_ours_best.csv"))}
    rows = []
    for uid in fg.read_ids(str(TEST_DIR)):
        g, p = raster(gt_skeleton(uid)), raster(pred_skeleton(uid, a.variant))
        r = comp[uid]
        tp, fp, fn = int(r["tp"]), int(r["fp"]), int(r["fn"])
        m = max(tp + fn, 1)
        rows.append({"id": uid, "ok": int(r["ok"]), "gt_skel_px": int(g.sum()), "pred_skel_px": int(p.sum()),
                     "skel_recall": match(g, p, a.tol), "skel_precision": match(p, g, a.tol),
                     "recall": tp / m, "fp_over_gt": fp / m, "f1": 2 * tp / max(2 * tp + fp + fn, 1)})
    with open(OUT / "skeleton_diagnosis.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def corr(x, y):
        pairs = [(r[x], r[y]) for r in rows if r[x] is not None and r[y] is not None]
        rho, pv = stats.spearmanr(*zip(*pairs))
        return rho, pv, len(pairs)

    for x, y in (("skel_recall", "recall"), ("skel_precision", "fp_over_gt"), ("skel_precision", "f1"),
                 ("skel_recall", "f1")):
        rho, pv, n = corr(x, y)
        print(f"spearman({x}, {y}) = {rho:.3f}  p={pv:.2g}  n={n}")
    print("\nlowest skel_recall:")
    for r in sorted([r for r in rows if r["skel_recall"] is not None], key=lambda r: r["skel_recall"])[:10]:
        print(f"  {r['id']}  skelR={r['skel_recall']:.2f} skelP={r['skel_precision']}  R={r['recall']:.2f} "
              f"FP/GT={r['fp_over_gt']:.2f} F1={r['f1']:.2f} ok={r['ok']}")
    print("lowest skel_precision:")
    for r in sorted([r for r in rows if r["skel_precision"] is not None], key=lambda r: r["skel_precision"])[:10]:
        print(f"  {r['id']}  skelP={r['skel_precision']:.2f} skelR={r['skel_recall']:.2f}  R={r['recall']:.2f} "
              f"FP/GT={r['fp_over_gt']:.2f} F1={r['f1']:.2f}")


if __name__ == "__main__":
    main()
