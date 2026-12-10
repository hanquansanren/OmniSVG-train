#!/usr/bin/env python3
"""Generate visual analysis figures for P2-multi (step_8000..14000) vs P2a and baselines."""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO = Path("/data/phd23_weiguang_zhang/works/OmniSVG-train")
sys.path.insert(0, str(REPO / "metrics"))
from eval_svg_tasks import load_png_on_canvas, over, render_svg_rgba  # noqa: E402

OUT = REPO / "figures" / "p2_multi_analysis"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "Droid Sans Fallback", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

P2A = "omnisvg_stage2_p2a_fzcao_v12_20261208_021013"
P2M = "omnisvg_stage2_p2_multi17_v12_20261209_185054"
V12R = "omnisvg_stage2v12_4b_a6000_20261122_165503"


def eval_run_pr(dset: str, tag: str):
    tdir = REPO / "eval" / dset
    rd = REPO / "eval_results" / f"{dset}_{tag}"
    sp = rd / "task2_complete_pp/metrics_cand1_overlay/complete_summary.json"
    s = json.loads(sp.read_text())
    ids = [r["id"] for r in csv.DictReader(open(tdir / "test_meta.csv"))]
    tp = fp = fn = tot_m = 0
    for u in ids:
        Iimg = load_png_on_canvas(str(tdir / "png" / f"{u}.png"), 200)
        I = Iimg.mean(2) < 0.5
        G = np.asarray(Image.open(tdir / "gt200" / f"{u}.png").convert("L")) < 128
        M = G & ~I
        f = rd / "task2_complete_pp" / f"{u}_candidate_1_completion.svg"
        layer = render_svg_rgba(f.read_text(encoding="utf-8"), 200) if f.exists() else None
        P = over(Iimg, layer) if layer is not None else Iimg
        C = (P.mean(2) < 0.5) & ~I
        tp += int((C & M).sum()); fp += int((C & ~M).sum()); fn += int((M & ~C).sum()); tot_m += int(M.sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    fpgt = fp / max(1, tot_m)
    return {"lpips": s["lpips"], "mse": s["mse"], "ssim": s["ssim"], "ok": s["num_ok"], "n": s["num_samples"],
            "P": prec, "R": rec, "F1": f1, "FPGT": fpgt}


def make_comp_vis(dset: str, uid: str, tag: str | None):
    """Return (overlay_rgb_uint8, err_map_uint8, sample_f1, has_output).
    Error map: dark-gray=input ink, green=TP, red=FP (over-completed), blue=FN (missed).
    """
    tdir = REPO / "eval" / dset
    Iimg = load_png_on_canvas(str(tdir / "png" / f"{uid}.png"), 200)
    I = Iimg.mean(2) < 0.5
    G = np.asarray(Image.open(tdir / "gt200" / f"{uid}.png").convert("L")) < 128
    M = G & ~I
    has_out = False
    if tag is not None:
        f = REPO / "eval_results" / f"{dset}_{tag}" / "task2_complete_pp" / f"{uid}_candidate_1_completion.svg"
        layer = render_svg_rgba(f.read_text(encoding="utf-8"), 200) if f.exists() else None
        if layer is not None:
            P = over(Iimg, layer)
            has_out = True
        else:
            P = Iimg
    else:
        P = Iimg
    C = (P.mean(2) < 0.5) & ~I
    tp = int((C & M).sum()); fp = int((C & ~M).sum()); fn = int((M & ~C).sum())
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)

    err = np.full((200, 200, 3), 255, dtype=np.uint8)
    err[I] = [135, 135, 135]       # existing input stroke (gray)
    err[C & M] = [34, 160, 65]     # TP (green)
    err[C & ~M] = [225, 48, 65]    # FP (red)
    err[~C & M] = [45, 120, 225]   # FN (blue)
    return (np.clip(P, 0, 1) * 255).astype(np.uint8), err, f1, has_out


def plot_01_metrics():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.6), dpi=160)

    # Left: 3-tier LPIPS comparison
    dsets = ["stage2_fzcao_v12val", "stage2_v12", "real31_2_vt"]
    dlabels = ["同字体+合成残缺\n(fzcao_v12val, n=60)", "真实字形+合成残缺\n(stage2_v12, n=80)", "真实字形+真实残缺\n(real31_2_vt, n=40)"]
    no_comp = {"stage2_fzcao_v12val": 0.0480, "stage2_v12": 0.0872, "real31_2_vt": 0.1130}
    models = [
        ("不补全基线", None, "#bdbdbd"),
        ("step_330000", "svg_step_330000", "#737373"),
        ("V12 RealSVG best", f"{V12R}_best_model", "#9e9ac8"),
        ("P2a (单字体 s8k)", f"{P2A}_step_8000", "#2171b5"),
        ("P2-multi (多字体 s8k)", f"{P2M}_step_8000", "#d94701"),
        ("P2-multi (s12k)", f"{P2M}_step_12000", "#fd8d3c"),
    ]
    x = np.arange(len(dsets))
    w = 0.135
    for idx, (lbl, tag, col) in enumerate(models):
        vals = []
        for ds in dsets:
            if tag is None:
                vals.append(no_comp[ds])
            else:
                vals.append(eval_run_pr(ds, tag)["lpips"])
        bars = ax1.bar(x + (idx - 2.5) * w, vals, w, label=lbl, color=col, edgecolor="#222222", linewidth=0.4)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=6.6, rotation=90)
    ax1.set_xticks(x)
    ax1.set_xticklabels(dlabels, fontsize=9)
    ax1.set_ylim(0, 0.185)
    ax1.set_ylabel("LPIPS ↓ (越低越好)", fontsize=10)
    ax1.set_title("三级测试集 LPIPS 对比：P2-multi vs P2a 与基线", fontsize=11, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=7.8, ncol=2)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    # Right: step 8k..14k Recall & FP/GT trajectory on stage2_v12 and real31_2_vt
    steps = [8000, 10000, 12000, 14000]
    p2a_s2 = [eval_run_pr("stage2_v12", f"{P2A}_step_{st}") for st in steps]
    p2m_s2 = [eval_run_pr("stage2_v12", f"{P2M}_step_{st}") for st in steps]
    p2m_r3 = [eval_run_pr("real31_2_vt", f"{P2M}_step_{st}") for st in steps]
    p2a_r3 = [eval_run_pr("real31_2_vt", f"{P2A}_step_{st}") for st in steps]

    ax2.plot(steps, [d["R"] for d in p2m_s2], "o-", color="#d94701", lw=2.0, label="P2-multi stage2_v12 召回 R↑")
    ax2.plot(steps, [d["R"] for d in p2a_s2], "o--", color="#2171b5", lw=1.8, label="P2a stage2_v12 召回 R↑")
    ax2.plot(steps, [d["FPGT"] for d in p2m_s2], "s-", color="#e31a1c", lw=2.0, label="P2-multi stage2_v12 多补 FP/GT↓")
    ax2.plot(steps, [d["FPGT"] for d in p2a_s2], "s--", color="#6baed6", lw=1.8, label="P2a stage2_v12 多补 FP/GT↓")
    ax2.plot(steps, [d["FPGT"] for d in p2m_r3], "^-", color="#800026", lw=1.6, alpha=0.85, label="P2-multi real31_2_vt 多补 FP/GT↓")
    ax2.plot(steps, [d["FPGT"] for d in p2a_r3], "^--", color="#08306b", lw=1.5, alpha=0.75, label="P2a real31_2_vt 多补 FP/GT↓")
    ax2.set_xticks(steps)
    ax2.set_xticklabels([f"{s//1000}k" for s in steps], fontsize=9.5)
    ax2.set_ylim(0, 1.22)
    ax2.set_xlabel("训练步数（后半段）", fontsize=10)
    ax2.set_ylabel("像素召回 R / 多补比 FP÷GT", fontsize=10)
    ax2.set_title("后半段演进：P2-multi 召回更高，但 10k 后多补 (FP/GT) 明显放大", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=7.6, ncol=2)
    ax2.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    p = OUT / "01_p2_multi_metrics.png"
    plt.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {p}")


def plot_02_stage2_v12_gallery():
    dset = "stage2_v12"
    ids = [r["id"] for r in csv.DictReader(open(REPO / "eval" / dset / "test_meta.csv"))]
    by_char = {}
    for u in ids:
        ch_code = u.split("_")[0]
        by_char.setdefault(ch_code, []).append(u)

    # Pick 1 representative sample per char where P2m_s8k produces output and has clear visual contrast
    chosen = []
    for ch_code in sorted(by_char):
        best_u = None
        best_score = -1e9
        for u in by_char[ch_code]:
            _, _, f1_m, ok_m = make_comp_vis(dset, u, f"{P2M}_step_8000")
            _, _, f1_a, _ = make_comp_vis(dset, u, f"{P2A}_step_8000")
            score = (1.0 if ok_m else 0.0) + f1_m + 0.3 * abs(f1_m - f1_a)
            if score > best_score:
                best_score = score; best_u = u
        chosen.append(best_u)

    titles = ["残缺输入", "GT 完整字形", "step_330000\n(误差图)", "P2a s8k\n(单字体误差图)", "P2-multi s8k\n(多字体补全)", "P2-multi s8k\n(误差:绿TP/红FP/蓝FN)"]
    fig, axes = plt.subplots(len(chosen), 6, figsize=(12.2, 20.5), dpi=140)
    for r, u in enumerate(chosen):
        ch = chr(int(u.split("_")[0], 16))
        inp = (load_png_on_canvas(str(REPO / "eval" / dset / "png" / f"{u}.png"), 200) * 255).astype(np.uint8)
        gt = np.asarray(Image.open(REPO / "eval" / dset / "gt200" / f"{u}.png").convert("RGB"))
        _, err_330, f1_330, _ = make_comp_vis(dset, u, "svg_step_330000")
        _, err_p2a, f1_p2a, _ = make_comp_vis(dset, u, f"{P2A}_step_8000")
        ov_p2m, err_p2m, f1_p2m, _ = make_comp_vis(dset, u, f"{P2M}_step_8000")
        row_imgs = [inp, gt, err_330, err_p2a, ov_p2m, err_p2m]
        row_lbls = [None, None, f"F1 {f1_330:.2f}", f"F1 {f1_p2a:.2f}", None, f"F1 {f1_p2m:.2f}"]
        for c_idx, (img, lbl) in enumerate(zip(row_imgs, row_lbls)):
            ax = axes[r, c_idx]
            ax.imshow(img)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#cccccc"); sp.set_linewidth(0.7)
            if r == 0:
                ax.set_title(titles[c_idx], fontsize=9, fontweight="bold", pad=5)
            if c_idx == 0:
                ax.set_ylabel(f"{ch}\n{u.split('_')[-1]}", fontsize=9.2, rotation=0, labelpad=26, va="center", fontweight="bold")
            if lbl:
                val = float(lbl.split()[-1])
                col = "#006d2c" if val >= 0.70 else ("#b35806" if val >= 0.45 else "#c51b7d")
                ax.set_xlabel(lbl, fontsize=8, color=col, fontweight="bold", labelpad=2)

    fig.suptitle("stage2_v12（真实字形 + 合成残缺）10 字对比：灰=输入 / 绿=补对TP / 红=多补FP / 蓝=漏补FN", fontsize=12, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.988])
    p = OUT / "02_p2_stage2_v12_gallery.png"
    plt.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {p}")


def plot_03_real31_2_vt_gallery():
    dset = "real31_2_vt"
    ids = [r["id"] for r in csv.DictReader(open(REPO / "eval" / dset / "test_meta.csv"))]
    by_char = {}
    for u in ids:
        by_char.setdefault(u.split("_")[0], []).append(u)

    # Pick 1 sample per char: prefer samples where P2m_s8k or P2m_s12k actually generated completion
    chosen = []
    for ch_code in sorted(by_char):
        best_u = None
        best_score = -1e9
        for u in by_char[ch_code]:
            _, _, f1_m8, ok_m8 = make_comp_vis(dset, u, f"{P2M}_step_8000")
            _, _, f1_m12, ok_m12 = make_comp_vis(dset, u, f"{P2M}_step_12000")
            _, _, f1_a8, ok_a8 = make_comp_vis(dset, u, f"{P2A}_step_8000")
            score = (2.0 if ok_m8 else 0.0) + (1.0 if ok_m12 else 0.0) + (0.5 if ok_a8 else 0.0) + f1_m8 + f1_m12
            if score > best_score:
                best_score = score; best_u = u
        chosen.append(best_u)

    titles = ["真实残缺输入", "GT 完整字形", "P2a s8k\n(单字体误差图)", "P2-multi s8k\n(主ckpt误差图)", "P2-multi s12k\n(高召回/高FP误差图)", "P2-multi s8k\n(补全叠加效果)"]
    fig, axes = plt.subplots(len(chosen), 6, figsize=(12.2, 20.5), dpi=140)
    for r, u in enumerate(chosen):
        ch = chr(int(u.split("_")[0][1:], 16))
        inp = (load_png_on_canvas(str(REPO / "eval" / dset / "png" / f"{u}.png"), 200) * 255).astype(np.uint8)
        gt = np.asarray(Image.open(REPO / "eval" / dset / "gt200" / f"{u}.png").convert("RGB"))
        _, err_a8, f1_a8, ok_a8 = make_comp_vis(dset, u, f"{P2A}_step_8000")
        ov_m8, err_m8, f1_m8, ok_m8 = make_comp_vis(dset, u, f"{P2M}_step_8000")
        _, err_m12, f1_m12, ok_m12 = make_comp_vis(dset, u, f"{P2M}_step_12000")
        row_imgs = [inp, gt, err_a8, err_m8, err_m12, ov_m8]
        row_lbls = [
            None, None,
            f"F1 {f1_a8:.2f}" if ok_a8 else "无输出(退回)",
            f"F1 {f1_m8:.2f}" if ok_m8 else "无输出(退回)",
            f"F1 {f1_m12:.2f}" if ok_m12 else "无输出(退回)",
            None,
        ]
        for c_idx, (img, lbl) in enumerate(zip(row_imgs, row_lbls)):
            ax = axes[r, c_idx]
            ax.imshow(img)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#cccccc"); sp.set_linewidth(0.7)
            if r == 0:
                ax.set_title(titles[c_idx], fontsize=9, fontweight="bold", pad=5)
            if c_idx == 0:
                ax.set_ylabel(f"{ch}\n{u.split('_')[-1]}", fontsize=9.2, rotation=0, labelpad=26, va="center", fontweight="bold")
            if lbl:
                if "无输出" in lbl:
                    col = "#666666"
                else:
                    val = float(lbl.split()[-1])
                    col = "#006d2c" if val >= 0.40 else ("#b35806" if val >= 0.20 else "#c51b7d")
                ax.set_xlabel(lbl, fontsize=7.8, color=col, fontweight="bold", labelpad=2)

    fig.suptitle("real31_2_vt（真实残缺）10 字诊断：灰=输入 / 绿=补对TP / 红=多补FP / 蓝=漏补FN", fontsize=12, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.988])
    p = OUT / "03_p2_real31_2_vt_gallery.png"
    plt.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {p}")


if __name__ == "__main__":
    plot_01_metrics()
    plot_02_stage2_v12_gallery()
    plot_03_real31_2_vt_gallery()
