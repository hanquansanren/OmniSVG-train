"""Offline study: reject suspicious code-complement outputs and fall back to the partial input.

Rules use only model outputs + the partial input (no GT):
  tokens >= --max_tok          (runaway generation)
  added_ink / partial_ink > T  (completion paints far more new ink than plausible)
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "metrics"))
import eval_svg_tasks as E  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_dir", required=True)
    ap.add_argument("--pred_dir", required=True, help=".../task2_complete")
    ap.add_argument("--max_tok", type=int, default=2040)
    ap.add_argument("--ratios", default="0.1,0.2,0.3,0.5,1.0,99")
    args = ap.parse_args()

    lp = E.build_lpips_model(True, "alex")
    stats = json.load(open(os.path.join(args.pred_dir, "inference_stats.json")))
    tok = {s["id"]: s.get("output_tokens") for s in stats["samples"]}
    rows = []
    for uid in E.read_ids(args.test_dir):
        gt = E.load_gt_image("complete", args.test_dir, uid, 200)
        base = E.load_png_on_canvas(os.path.join(args.test_dir, "png", uid + ".png"), 200)
        m0 = E.compute_metrics(gt, base, lp)
        r = {"id": uid, "tok": tok.get(uid), "base_mse": m0["mse"], "base_ssim": m0["ssim"], "base_lpips": m0["lpips"]}
        p = os.path.join(args.pred_dir, f"{uid}_candidate_1_completion.svg")
        if os.path.isfile(p):
            layer = E.render_svg_rgba(open(p).read(), 200)
            pred = E.over(base, layer)
            m = E.compute_metrics(gt, pred, lp)
            base_ink = base.mean(-1) < 0.5
            pred_ink = pred.mean(-1) < 0.5
            r.update(mse=m["mse"], ssim=m["ssim"], lpips=m["lpips"],
                     added=float((pred_ink & ~base_ink).sum() / max(base_ink.sum(), 1)))
        rows.append(r)
    df = pd.DataFrame(rows)
    has = df["mse"].notna()
    print(f"{args.pred_dir}\n  n={len(df)} generated={has.sum()}")
    print("  do-nothing        MSE %.5f SSIM %.5f LPIPS %.5f" % (df.base_mse.mean(), df.base_ssim.mean(), df.base_lpips.mean()))
    for ratio in [float(x) for x in args.ratios.split(",")]:
        for use_tok in (False, True):
            keep = has & (df["added"] <= ratio)
            if use_tok:
                keep &= df["tok"].fillna(0) < args.max_tok
            out = {k: np.where(keep, df[k], df["base_" + k]).mean() for k in ("mse", "ssim", "lpips")}
            print("  ratio<=%-5s tok%s  kept %2d  MSE %.5f SSIM %.5f LPIPS %.5f" % (
                ratio, "<%d" % args.max_tok if use_tok else "     ", keep.sum(), out["mse"], out["ssim"], out["lpips"]))


if __name__ == "__main__":
    main()
