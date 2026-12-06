#!/usr/bin/env python3
"""
完整两阶段流程 vs 理想一阶段：二阶段（best_model，放宽判定）分别以
  ideal  理想一阶段输出（eval/stage2_v12/svg，= stage1 svg2）
  actual 一阶段实测描摹（step_24000 task1_img2svg_pp → eval/stage2_v12_from_s1step24000）
为输入时，预测完整字 P 与 GT 完整字 G 的对比（200×200）。

指标:
  global MSE / SSIM / LPIPS（P vs G）
  glyph IoU        ink(P) 与 ink(G) 的 IoU
  missing recall   M = ink(G) \\ ink(理想输入) 中被 ink(P) 覆盖的比例（缺失笔画是否被补上）
  observed recall  ink(理想输入) 中被 ink(P) 覆盖的比例（已观测笔画是否保留）
  spurious / GT    ink(P) \\ ink(G) 面积 / ink(G) 面积
另报 trace IoU（实测描摹 vs 理想描摹）的分布，及其与 actual glyph IoU 的 Spearman 相关。

输出: figures/stage2_v12_final/failure/pipeline_vs_ideal.{json,md}
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "metrics"))
sys.path.insert(0, str(REPO / "scripts"))
from eval_svg_tasks import build_lpips_model, calculate_lpips, calculate_ssim, load_gt_image, load_png_on_canvas  # noqa: E402
import eval_completion_finegrained as fg  # noqa: E402
import viz_failure_cases as vf  # noqa: E402

OUT = vf.OUT


def main():
    import csv
    trace = {r["id"]: float(r["trace_iou"]) for r in csv.DictReader(open(OUT / "stage1_failure_stats.csv"))}
    acc = {k: {m: [] for m in ("mse", "ssim", "lpips", "glyph_iou", "missing_recall", "observed_recall",
                               "spurious_over_gt", "ok")} for k in ("ideal", "actual")}
    ids = fg.read_ids(str(fg.TEST_DIR))
    lp = build_lpips_model(True)
    for uid in ids:
        G = load_gt_image("complete", str(fg.TEST_DIR), uid, 200)
        Ig = fg.ink(G)
        Iideal = load_png_on_canvas(str(fg.TEST_DIR / "png" / f"{uid}.png"), 200)
        Ii = fg.ink(Iideal)
        M = Ig & ~Ii
        for k, base, cp in (("ideal", Iideal, fg.completion_path(vf.IDEAL_RUN, uid, "relaxed")),
                            ("actual", load_png_on_canvas(str(vf.PIPE_TEST / "png" / f"{uid}.png"), 200),
                             fg.completion_path(vf.PIPE_RUN, uid, "raw"))):
            P, ok = fg.predict(base, cp, 200)
            Ip = fg.ink(P)
            a = acc[k]
            a["mse"].append(float(((P - G) ** 2).mean()))
            a["ssim"].append(float(calculate_ssim(P, G)))
            a["lpips"].append(float(calculate_lpips(P, G, lp)))
            a["glyph_iou"].append((Ip & Ig).sum() / max((Ip | Ig).sum(), 1))
            a["missing_recall"].append((Ip & M).sum() / max(M.sum(), 1))
            a["observed_recall"].append((Ip & Ii).sum() / max(Ii.sum(), 1))
            a["spurious_over_gt"].append((Ip & ~Ig).sum() / max(Ig.sum(), 1))
            a["ok"].append(int(ok))
    summary = {k: {m: (int(np.sum(v)) if m == "ok" else float(np.mean(v))) for m, v in a.items()}
               for k, a in acc.items()}
    t = np.array([trace[u] for u in ids])
    rho, p = stats.spearmanr(t, acc["actual"]["glyph_iou"])
    summary["trace"] = {"mean_iou": float(t.mean()), "median_iou": float(np.median(t)),
                        "n_below_0.5": int((t < 0.5).sum()), "n_below_0.7": int((t < 0.7).sum()),
                        "n": len(ids), "spearman_trace_vs_actual_glyph_iou": float(rho), "p": float(p)}
    (OUT / "pipeline_vs_ideal.json").write_text(json.dumps(summary, indent=2))
    lines = ["| Stage-2 input | MSE↓ | SSIM↑ | LPIPS↓ | Glyph IoU↑ | Missing recall↑ | Observed recall↑ | Spurious/GT↓ | #valid |",
             "|---|---|---|---|---|---|---|---|---|"]
    for k, name in (("ideal", "GT tracing"), ("actual", "Actual stage-1 tracing")):
        s = summary[k]
        lines.append(f"| {name} | {s['mse']:.4f} | {s['ssim']:.4f} | {s['lpips']:.4f} | {s['glyph_iou']:.3f} | "
                     f"{s['missing_recall']:.3f} | {s['observed_recall']:.3f} | {s['spurious_over_gt']:.3f} | {s['ok']} |")
    (OUT / "pipeline_vs_ideal.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(json.dumps(summary["trace"], indent=2))


if __name__ == "__main__":
    main()
