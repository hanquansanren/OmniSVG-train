#!/usr/bin/env python3
"""
把 eval_completion_finegrained.py 的全部指标汇总成论文用的一张表（指标为行、方法为列）。

列: 不补全的输入 | Zero-shot (step_330000) | Few-shot adaptation (best_model)；均为放宽判定口径
行: 整图 / 补全层 / 缺失笔画区域 / 输入笔画区域 / 背景区域 / 像素级 / 有效样本数
口径为全部 80 个样本，生成失败按“不补全”计。放宽判定 = dump_cot_skeleton.py --relax_valid 重跑的结果。

用法: python scripts/make_final_table.py   # 需先跑 eval_completion_finegrained.py --variant raw / relaxed
输出: figures/stage2_v12_final/final_table.{md,tex}
"""

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "figures" / "stage2_v12_finegrained"      # eval_completion_finegrained.py 的输出
OUT = REPO / "figures" / "stage2_v12_final"            # 论文最终版

# (组名, [(summary 键, 指标名, 方向, 小数位)])
GROUPS = [
    ("Global (full image, $P$ vs. $G$)", [
        ("global_mse", "MSE", "↓", 4), ("global_ssim", "SSIM", "↑", 4), ("global_lpips", "LPIPS", "↓", 4)]),
    ("Completion layer ($C$ vs. $M$)", [
        ("layer_mse", "MSE", "↓", 4), ("layer_ssim", "SSIM", "↑", 4), ("layer_lpips", "LPIPS", "↓", 4)]),
    ("Missing-stroke region ($P$ vs. $G$)", [
        ("regionB_mse", "MSE", "↓", 4), ("regionB_ssim", "SSIM", "↑", 4), ("regionB_lpips", "LPIPS", "↓", 4)]),
    ("Input-stroke region ($P$ vs. $I$)", [
        ("regionA_mse", "MSE", "↓", 4), ("regionA_ssim", "SSIM", "↑", 4), ("regionA_lpips", "LPIPS", "↓", 4)]),
    ("Background region ($P$ vs. $G$)", [
        ("regionO_mse", "MSE", "↓", 4), ("regionO_ssim", "SSIM", "↑", 4), ("regionO_lpips", "LPIPS", "↓", 4)]),
    ("Stroke-level (pooled pixels)", [
        ("precision", "Precision", "↑", 3), ("recall", "Recall", "↑", 3), ("f1", "F1", "↑", 3),
        ("iou", "IoU", "↑", 3), ("fp_over_gt", "FP/GT", "↓", 3)]),
]

# 列: (标题, 方法键, 口径)
COLS = [("Input", "do_nothing", "raw"),
        ("Zero-shot", "step_330000", "relaxed"),
        ("Few-shot adaptation", "ours_best", "relaxed")]
MODEL_COLS = [1, 2]             # 参与加粗的列（不含不补全的输入）


def fmt(v, d):
    return "--" if v is None else f"{v:.{d}f}"


def bold_idx(kind, vals):
    cand = [(i, vals[i]) for i in MODEL_COLS if vals[i] is not None]
    return (max if kind == "↑" else min)(cand, key=lambda t: t[1])[0]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summ = {}
    for variant in ("raw", "relaxed"):
        s = json.loads((SRC / f"summary_{variant}.json").read_text())["all"]
        for name, a in s.items():
            summ[(name, variant)] = a

    md = ["| Metric | Input (no completion) | Zero-shot | Few-shot adaptation |", "|---|---:|---:|---:|"]
    tex = [r"\begin{table}[t]", r"\centering", r"\small",
           r"\caption{Fine-grained evaluation of stage-2 completion on the stage2\_v12 test set (80 samples, "
           r"$200\times200$). $I$: input, $G$: ground truth, $P$: prediction (input + predicted completion), "
           r"$C$/$M$: predicted/ground-truth added strokes. Samples without any output count as no completion. "
           r"Best of the two model columns in bold.}",
           r"\label{tab:stage2_finegrained}",
           r"\begin{tabular}{lrrr}",
           r"\toprule",
           r"Metric & Input & Zero-shot & Few-shot adaptation \\",
           r"\midrule"]
    arrow = {"↓": r"$\downarrow$", "↑": r"$\uparrow$"}

    for gname, rows in GROUPS:
        md.append(f"| **{gname.replace('$', '')}** | | | |")
        tex.append(rf"\multicolumn{{4}}{{l}}{{\emph{{{gname}}}}} \\")
        for key, name, kind, d in rows:
            vals = [summ[(m, v)].get(key) for _, m, v in COLS]
            b = bold_idx(kind, vals)
            mdc = [f"**{fmt(x, d)}**" if i == b else fmt(x, d) for i, x in enumerate(vals)]
            txc = [rf"\textbf{{{fmt(x, d)}}}" if i == b else fmt(x, d) for i, x in enumerate(vals)]
            md.append(f"| {name}{kind} | " + " | ".join(mdc) + " |")
            tex.append(rf"\quad {name}{arrow[kind]} & " + " & ".join(txc) + r" \\")
        tex.append(r"\midrule")
    n_ok = [summ[(m, v)]["n_ok"] for _, m, v in COLS]
    md.append("| **#valid outputs (of 80)** | " + " | ".join("--" if x is None else str(x) for x in n_ok) + " |")
    tex.append(r"\#valid outputs (of 80) & " + " & ".join("--" if x is None else str(x) for x in n_ok) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    note = ("\n*All 80 samples, 200x200; samples without any output count as no completion. "
            "Bold = better of the two model columns.*\n")
    (OUT / "final_table.md").write_text("\n".join(md) + "\n" + note, encoding="utf-8")
    (OUT / "final_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print("\n".join(md) + note)


if __name__ == "__main__":
    main()
