#!/usr/bin/env python3
"""
细粒度 code-complement 评测（stage2_v12 测试集，全部在 200×200 画布上）。

在 metrics/eval_svg_tasks.py complete 的宏观指标（整图 SSIM/MSE/LPIPS）之外，把一张图拆成
“输入已有笔画”和“缺失笔画”两部分，分别度量：模型补全了多少缺失笔画、是否动了输入笔画。

记号（均为 200×200；输入 PNG 512→200 与 eval_svg_tasks 相同，LANCZOS）:
  I  输入（残缺）图      G  GT 完整图 = I + json 中 GT 补全路径（与 eval_svg_tasks 的 GT 相同）
  P  预测完整图 = I + 预测补全 SVG（overlay，与 eval_svg_tasks 默认 pred_source 相同）；
     生成失败的样本 P = I（与评测 --missing fallback 相同）
  Iink/Gink/Pink 为 墨迹二值图（RGB 均值 < 0.5）
  M = Gink & ~Iink      GT 缺失笔画（应补全）
  C = Pink & ~Iink      预测补全笔画
  TP = C&M   FP = C&~M（多补，wrongly added）   FN = M&~C（漏补，missing）

指标块（每块 MSE↓ / SSIM↑ / LPIPS↓）:
  global    整图 P vs G（与已有评测一致，用来核对）
  layer     仅补全层：把 C 和 M 分别画在白底上比较（预测补全区域 vs GT 补全区域）
  region_B  补全区域：P vs G，只统计 dilate(M, 2px) 内的像素
  region_A  输入区域：P vs I，只统计 dilate(Iink, 2px) \ dilate(M, 2px) 内的像素（排除与缺失笔画相接处，
            >0 即在 GT 不需要补全的地方改动/加粗了输入笔画）
  region_O  其余背景区域：P vs G，只统计 ~(A∪B) 内的像素（多补的“幻觉”笔画落在这里）
  dist      输入-预测距离 d(I,P) 与 GT 参照 d(I,G)；越接近 d(I,G) 说明补全量越合适
  stroke    像素级：precision / recall(补全了多少缺失笔画) / F1 / IoU / FP÷|M|（跨样本像素累加）
区域指标为区域内像素均值：MSE 为 3 通道均值；SSIM 为 SSIM 图的区域均值；LPIPS 为 spatial LPIPS 图的
区域均值（感受野较大，区域边界附近有渗漏）。A、B 区域与预测无关，故可跨方法比较。

输出（--out_dir，默认 figures/stage2_v12_finegrained）:
  per_sample/<variant>_<run>.csv   每样本全部指标
  summary.json           各 run × 各口径（all / both_ok）的聚合结果
  tables.md / tables.tex Markdown 与 LaTeX（booktabs）表格

用法（仓库根目录；GPU 仅用于 LPIPS，CPU 也行）:
  python scripts/eval_completion_finegrained.py            # raw 补全
  python scripts/eval_completion_finegrained.py --variant pp   # 用后处理 *_pp 目录
  python scripts/eval_completion_finegrained.py --variant relaxed  # 放宽空图判定后重跑的补全（见 dump_cot_skeleton.py --relax_valid）
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import lpips
from scipy import ndimage
from skimage.metrics import structural_similarity

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "metrics"))
from eval_svg_tasks import (  # noqa: E402
    calculate_ssim, load_gt_image, load_png_on_canvas, over, read_ids, render_svg_rgba, white_canvas,
)
from compute_ssim_lpips_mse import calculate_lpips  # noqa: E402

SIZE = 200
TEST_DIR = REPO / "eval" / "stage2_v12"
RUN = "omnisvg_stage2v12_4b_a6000_20261122_165503"
# 名称 → (eval_results 目录, 简称)；按表格行顺序
RUNS = {
    "step_330000": f"stage2_v12_svg_step_330000",
    "ours_best": f"stage2_v12_{RUN}_best_model",
    "ours_step350": f"stage2_v12_{RUN}_step_350",
    "ours_step700": f"stage2_v12_{RUN}_step_700",
}
DISPLAY = {
    "do_nothing": "Input (no completion)",
    "step_330000": "Stage-1 init (step 330000)",
    "ours_best": "Ours (best, step 180)",
    "ours_step350": "Ours (step 350)",
    "ours_step700": "Ours (step 700)",
}
MAIN_RUN = "ours_best"
BASE_RUN = "step_330000"
DILATE_PX = 2


def ink(img):
    return img.mean(axis=2) < 0.5


def dilate(mask, px=DILATE_PX):
    return ndimage.binary_dilation(mask, structure=np.ones((3, 3), bool), iterations=px) if px else mask


def completion_path(run_dir, uid, variant):
    """raw: 原评测结果；pp: 后处理 *_pp；relaxed: 放宽“空图”判定后重跑的结果（<run_dir>_relaxed）。"""
    if variant == "relaxed":
        run_dir = Path(str(run_dir) + "_relaxed")
    sub = "task2_complete_pp" if variant == "pp" else "task2_complete"
    return Path(run_dir) / sub / f"{uid}_candidate_1_completion.svg"


def predict(base, svg_path, size=SIZE):
    """返回 (P, ok)。失败/缺失 → 退回输入（与评测 fallback 一致）。size 仅用于可视化时放大渲染。"""
    if svg_path is None or not Path(svg_path).exists():
        return base, False
    layer = render_svg_rgba(Path(svg_path).read_text(encoding="utf-8"), size)
    if layer is None:
        return base, False
    return over(base, layer), True


class Scorer:
    def __init__(self, device):
        self.dev = device
        self.lp = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        self.lp_sp = lpips.LPIPS(net="alex", spatial=True, verbose=False).to(device).eval()

    def _t(self, x):
        return (torch.from_numpy(x).float().permute(2, 0, 1)[None] * 2 - 1).to(self.dev)

    def lpips_map(self, a, b):
        with torch.no_grad():
            return self.lp_sp(self._t(a), self._t(b))[0, 0].cpu().numpy()

    def full(self, a, b):
        """整图三项指标，与 eval_svg_tasks.compute_metrics 完全相同的实现。"""
        return {"mse": float(np.mean((a - b) ** 2)), "ssim": float(calculate_ssim(a, b)),
                "lpips": float(calculate_lpips(a, b, self.lp))}

    def maps(self, a, b):
        """像素级 (mse, ssim, lpips) 图，用于区域均值。"""
        mse = ((a - b) ** 2).mean(axis=2)
        _, s = structural_similarity(a, b, channel_axis=2, data_range=1.0, full=True)
        return {"mse": mse, "ssim": s.mean(axis=2), "lpips": self.lpips_map(a, b)}


def region_mean(maps, region):
    if region.sum() == 0:
        return {k: None for k in maps}
    return {k: float(v[region].mean()) for k, v in maps.items()}


def layer_img(mask):
    """仅画墨迹的白底图（黑=墨迹）。"""
    out = white_canvas(SIZE)
    out[mask] = 0.0
    return out


def sample_metrics(sc, uid, svg_path, I, G):
    P, ok = predict(I, svg_path)
    Ii, Gi, Pi = ink(I), ink(G), ink(P)
    M, C = Gi & ~Ii, Pi & ~Ii
    TP, FP, FN = (C & M).sum(), (C & ~M).sum(), (M & ~C).sum()
    B = dilate(M)
    A = dilate(Ii) & ~B          # 输入笔画附近、且 GT 不需要补全的区域：这里出现任何新墨迹都是“改动输入”
    O = ~(A | B)
    row = {"id": uid, "ok": int(ok), "n_gt_missing": int(M.sum()), "n_pred_added": int(C.sum()),
           "tp": int(TP), "fp": int(FP), "fn": int(FN)}
    for k, v in sc.full(G, P).items():
        row[f"global_{k}"] = v
    for k, v in sc.full(layer_img(M), layer_img(C)).items():
        row[f"layer_{k}"] = v
    for k, v in sc.full(I, P).items():
        row[f"dist_{k}"] = v
    for k, v in sc.full(I, G).items():
        row[f"distGT_{k}"] = v
    mg = sc.maps(G, P)      # P vs G
    mi = sc.maps(I, P)      # P vs I
    for name, mp, rg in (("B", mg, B), ("O", mg, O), ("A", mi, A)):
        for k, v in region_mean(mp, rg).items():
            row[f"region{name}_{k}"] = v
    return row


def run_samples(sc, ids, run_dir, variant):
    rows = []
    for n, uid in enumerate(ids):
        I = load_png_on_canvas(str(TEST_DIR / "png" / f"{uid}.png"), SIZE)
        G = load_gt_image("complete", str(TEST_DIR), uid, SIZE)
        svg = completion_path(run_dir, uid, variant) if run_dir else None
        rows.append(sample_metrics(sc, uid, svg, I, G))
        if (n + 1) % 20 == 0:
            print(f"    {n + 1}/{len(ids)}", flush=True)
    return rows


# ---------------------------------------------------------------------------
# 聚合
# ---------------------------------------------------------------------------

METRIC_KEYS = ["mse", "ssim", "lpips"]
BLOCKS = ["global", "layer", "regionB", "regionA", "regionO", "dist"]


def aggregate(rows):
    out = {"n": len(rows), "n_ok": int(sum(r["ok"] for r in rows)) if any(r["ok"] for r in rows) else None}
    for blk in BLOCKS:
        for m in METRIC_KEYS:
            vals = [r[f"{blk}_{m}"] for r in rows if r.get(f"{blk}_{m}") is not None]
            out[f"{blk}_{m}"] = float(np.mean(vals)) if vals else None
            out[f"{blk}_{m}_std"] = float(np.std(vals)) if vals else None
    for m in METRIC_KEYS:
        out[f"distGT_{m}"] = float(np.mean([r[f"distGT_{m}"] for r in rows]))
    tp, fp, fn = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn"))
    gt = tp + fn
    out.update({
        "precision": tp / max(tp + fp, 1) if (tp + fp) else None,
        "recall": tp / max(gt, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "iou": tp / max(tp + fp + fn, 1),
        "fp_over_gt": fp / max(gt, 1),
        "recall_macro": float(np.mean([r["tp"] / max(r["tp"] + r["fn"], 1) for r in rows])),
        "gt_px": int(gt), "tp_px": int(tp), "fp_px": int(fp), "fn_px": int(fn),
    })
    return out


# ---------------------------------------------------------------------------
# 表格
# ---------------------------------------------------------------------------

ARROW = {"mse": "↓", "ssim": "↑", "lpips": "↓", "precision": "↑", "recall": "↑", "f1": "↑", "iou": "↑",
         "fp_over_gt": "↓", "n_ok": ""}
LATEX_ARROW = {"↓": r"$\downarrow$", "↑": r"$\uparrow$", "": ""}
NAME = {"mse": "MSE", "ssim": "SSIM", "lpips": "LPIPS", "precision": "Precision", "recall": "Recall",
        "f1": "F1", "iou": "IoU", "fp_over_gt": r"FP/GT", "n_ok": "#valid"}


def fmt(v, key, digits):
    if v is None:
        return "--"
    if key == "n_ok":
        return str(int(v))
    return f"{v:.{digits}f}"


def ARROW_OF(key):
    for cand in (key, key.split("_")[-1]):
        if cand in ARROW:
            return ARROW[cand]
    return ""


def best_runs(runs, summ, columns, bold_exclude):
    best = {}
    if "gt_ref" in runs:      # 距离表：越接近 GT 参照行越好，而不是越小越好，不加粗
        return best
    for key, _ in columns:
        cand = [(r, summ[r][key]) for r in runs if r not in bold_exclude and summ[r].get(key) is not None]
        if not cand or key == "n_ok":
            continue
        best[key] = (max if ARROW_OF(key) == "↑" else min)(cand, key=lambda t: t[1])[0]
    return best


def markdown_table(title, runs, summ, columns, groups, digits=4, bold_exclude=("do_nothing",), note=""):
    best = best_runs(runs, summ, columns, bold_exclude)
    # Markdown 无多级表头：把组名并入列名
    gname = {}
    for g, start, n in groups:
        for i in range(start, start + n):
            gname[i] = g
    heads = [(f"{gname[i]}: " if i in gname else "") + f"{n}{ARROW_OF(k)}" for i, (k, n) in enumerate(columns)]
    lines = [f"**{title}**", "", "| Method | " + " | ".join(heads) + " |",
             "|---|" + "|".join(["---:"] * len(columns)) + "|"]
    for r in runs:
        cells = []
        for k, _ in columns:
            s = fmt(summ[r].get(k), k, digits)
            cells.append(f"**{s}**" if best.get(k) == r else s)
        lines.append(f"| {DISPLAY[r]} | " + " | ".join(cells) + " |")
    if note:
        lines += ["", f"*{note}*"]
    return "\n".join(lines) + "\n"


def latex_table(label, caption, runs, summ, columns, groups, digits=4, bold_exclude=("do_nothing",), small=True):
    best = best_runs(runs, summ, columns, bold_exclude)
    ncol = len(columns)
    L = [r"\begin{table}[t]", r"\centering", r"\small" if small else "", "\\caption{" + caption.replace("×", "$\\times$").replace("%", "\\%") + "}",
         rf"\label{{{label}}}", r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{l" + "r" * ncol + "}", r"\toprule"]
    if groups:
        cells, cm = [""], []
        for g, start, n in groups:
            cells.append(rf"\multicolumn{{{n}}}{{c}}{{{g}}}")
            cm.append(rf"\cmidrule(lr){{{start + 2}-{start + 1 + n}}}")
        L.append(" & ".join(cells) + r" \\")
        L.append(" ".join(cm))
    L.append("Method & " + " & ".join(f"{n.replace('#', chr(92) + '#')}{LATEX_ARROW[ARROW_OF(k)]}" for k, n in columns) + r" \\")
    L.append(r"\midrule")
    for r in runs:
        cells = []
        for k, _ in columns:
            s = fmt(summ[r].get(k), k, digits)
            cells.append(rf"\textbf{{{s}}}" if best.get(k) == r else s)
        name = DISPLAY[r].replace("_", r"\_")
        L.append(f"{name} & " + " & ".join(cells) + r" \\")
        if r in bold_exclude and r == runs[0]:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    return "\n".join(x for x in L if x != "") + "\n"


def make_tables(runs, summ, scope_label, scope_desc, variant):
    """返回 [(id, 标题, columns, groups, runs, 说明)]。"""
    def trio(prefix):
        return [(f"{prefix}_{m}", NAME[m]) for m in METRIC_KEYS]

    t = []
    t.append(("global", f"Global metrics, full 200×200 image ({scope_label})",
              trio("global") + [("n_ok", "#valid")], [], runs,
              "Prediction = input + predicted completion vs. GT; identical protocol to the existing evaluation. "
              + scope_desc))
    t.append(("completion", f"Completion quality: predicted vs. GT completion ({scope_label})",
              trio("layer") + trio("regionB"),
              [("Completion layer (C vs. M)", 0, 3), ("Missing-stroke region (P vs. G)", 3, 3)], runs,
              "Layer: only the added strokes are drawn on white. Region: pixel-mean inside the 2-px dilated GT-missing "
              "region. " + scope_desc))
    t.append(("preservation", f"Input preservation and background hallucination ({scope_label})",
              trio("regionA") + trio("regionO"),
              [("Input-stroke region (P vs. I)", 0, 3), ("Background region (P vs. G)", 3, 3)], runs,
              "Input region: 2-px dilated input ink minus the missing region; P vs. I should be unchanged (MSE 0, SSIM 1, LPIPS 0). Background: "
              "outside input and missing regions; any ink added here is hallucination. " + scope_desc))
    t.append(("stroke", f"Stroke-level completion accuracy ({scope_label})",
              [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("iou", "IoU"),
               ("fp_over_gt", "FP/GT")], [], runs,
              "Pixel counts pooled over samples. Recall = fraction of GT-missing stroke pixels that were completed; "
              "FP/GT = wrongly added pixels relative to the GT-missing area. " + scope_desc))
    t.append(("distance", f"Distance between input and prediction ({scope_label})",
              trio("dist"), [], ["gt_ref"] + runs,
              "d(I, P): input vs. prediction. The GT row is d(I, G); closer to it means the amount of completion "
              "is closer to the ground truth. " + scope_desc))
    return t


def write_tables(out_dir, summaries, variant):
    md, tex = [f"# Stage-2 v12 fine-grained completion evaluation ({variant})\n"], [
        f"% Auto-generated by scripts/eval_completion_finegrained.py (variant={variant})",
        r"% Requires \usepackage{booktabs,graphicx,amssymb}", ""]
    scopes = [("all", f"all {summaries['meta']['n_samples']} samples, failed generations count as no completion",
               "Samples with no valid completion are scored as the unmodified input."),
              ("both_ok", "samples where both models produced a valid completion",
               "Restricted to the samples where both the stage-1 init and ours produced a valid completion.")]
    for scope, label, desc in scopes:
        summ = summaries[scope]
        runs = [r for r in ["do_nothing", *RUNS] if r in summ]
        md.append(f"\n## Scope: {label}\n")
        for tid, title, cols, groups, rr, note in make_tables(runs, summ, label, desc, variant):
            if tid == "distance":
                s2 = dict(summ)
                s2["gt_ref"] = {f"dist_{m}": summ["do_nothing"][f"distGT_{m}"] for m in METRIC_KEYS}
                DISPLAY["gt_ref"] = "GT (reference d(I, G))"
                use = s2
            else:
                use = summ
            md.append(markdown_table(title, rr, use, cols, groups, note=note))
            ncols = len(cols)
            tex.append(latex_table(f"tab:s2v12_{variant}_{scope}_{tid}", f"{title}. {note}", rr, use, cols, groups,
                                   bold_exclude=("do_nothing", "gt_ref")))
    (out_dir / f"tables_{variant}.md").write_text("\n".join(md), encoding="utf-8")
    (out_dir / f"tables_{variant}.tex").write_text("\n".join(tex), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["raw", "pp", "relaxed"], default="raw")
    ap.add_argument("--out_dir", default=str(REPO / "figures" / "stage2_v12_finegrained"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--test_dir", default=None, help="eval set root (default eval/stage2_v12)")
    ap.add_argument("--run", action="append", default=[], metavar="NAME=EVAL_RESULTS_DIR",
                    help="replace the built-in run list; repeatable, table order follows the arguments")
    ap.add_argument("--main_run", default=None)
    ap.add_argument("--base_run", default=None)
    args = ap.parse_args()
    global TEST_DIR, MAIN_RUN, BASE_RUN
    if args.test_dir:
        TEST_DIR = Path(args.test_dir) if Path(args.test_dir).is_absolute() else REPO / args.test_dir
    if args.run:
        RUNS.clear()
        for spec in args.run:
            name, d = spec.split("=", 1)
            RUNS[name] = d
            DISPLAY.setdefault(name, name)
        MAIN_RUN = args.main_run or list(RUNS)[-1]
        BASE_RUN = args.base_run or list(RUNS)[0]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ids = read_ids(str(TEST_DIR))
    print(f"{len(ids)} samples, variant={args.variant}, device={args.device}")
    sc = Scorer(args.device)

    per_run = {}
    for name, d in [("do_nothing", None), *[(k, REPO / "eval_results" / v) for k, v in RUNS.items()]]:
        print(f"[{name}]", flush=True)
        rows = run_samples(sc, ids, d, args.variant)
        per_run[name] = rows
        (out_dir / "per_sample").mkdir(exist_ok=True)
        with open(out_dir / "per_sample" / f"{args.variant}_{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    both_ok = {r["id"] for r in per_run[MAIN_RUN] if r["ok"]} & {r["id"] for r in per_run[BASE_RUN] if r["ok"]}
    summaries = {"all": {}, "both_ok": {}}
    for name, rows in per_run.items():
        summaries["all"][name] = aggregate(rows)
        summaries["both_ok"][name] = aggregate([r for r in rows if r["id"] in both_ok])
        # 不补全基线 n_ok 记 0，其余在 both_ok 口径下都是 len(both_ok)
    summaries["meta"] = {"n_samples": len(ids), "n_both_ok": len(both_ok), "variant": args.variant,
                         "dilate_px": DILATE_PX}
    (out_dir / f"summary_{args.variant}.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    write_tables(out_dir, summaries, args.variant)

    g = summaries["all"]
    print("\nglobal check (all):")
    for name in per_run:
        a = g[name]
        print(f"  {name:14s} MSE={a['global_mse']:.5f} SSIM={a['global_ssim']:.5f} LPIPS={a['global_lpips']:.5f} "
              f"ok={a['n_ok']} F1={a['f1']:.3f} R={a['recall']:.3f}")


if __name__ == "__main__":
    main()
