#!/usr/bin/env python3
"""Updated visual analysis for P2-multi: checkpoint selection (8k vs 10k/12k/14k),
stage-2 inference-side trick ablations (blowup guard / relaxed threshold / 5-cand consensus),
and qualitative error maps.
"""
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


def eval_run_pr(dset: str, tag: str):
    tdir = REPO / "eval" / dset
    rd = REPO / "eval_results" / f"{dset}_{tag}"
    s = json.loads((rd / "task2_complete_pp/metrics_cand1_overlay/complete_summary.json").read_text())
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
    prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {"lpips": s["lpips"], "mse": s["mse"], "P": prec, "R": rec, "F1": f1, "FPGT": fp / max(1, tot_m)}


def make_err_map(I, C, M):
    err = np.full((200, 200, 3), 255, dtype=np.uint8)
    err[I] = [135, 135, 135]       # existing input
    err[C & M] = [34, 160, 65]     # TP green
    err[C & ~M] = [225, 48, 65]    # FP red
    err[~C & M] = [45, 120, 225]   # FN blue
    return err


def plot_01_updated():
    """Left: why step_8000 is chosen (8k/10k/12k/14k on stage2_v12 & real31_2_vt).
    Right: real31_2_vt inference-side trick ablations (guard / relax / 5-cand vote).
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 5.6), dpi=160)

    # Left: checkpoint selection curve (8k..14k)
    steps = [8000, 10000, 12000, 14000]
    x = np.arange(len(steps))
    w = 0.24
    s2_lp = [eval_run_pr("stage2_v12", f"{P2M}_step_{st}")["lpips"] for st in steps]
    r3_lp = [eval_run_pr("real31_2_vt", f"{P2M}_step_{st}")["lpips"] for st in steps]
    s2_f1 = [eval_run_pr("stage2_v12", f"{P2M}_step_{st}")["F1"] for st in steps]
    s2_fpgt = [eval_run_pr("stage2_v12", f"{P2M}_step_{st}")["FPGT"] for st in steps]

    b1 = ax1.bar(x - w / 2, s2_lp, w, color=["#006d2c", "#fd8d3c", "#fd8d3c", "#fd8d3c"],
                 edgecolor="#222222", lw=0.6, label="stage2_v12 LPIPS↓ (选ckpt依据)")
    b2 = ax1.bar(x + w / 2, r3_lp, w, color=["#2171b5", "#9ecae1", "#9ecae1", "#9ecae1"],
                 edgecolor="#222222", lw=0.6, label="real31_2_vt LPIPS↓ (仅参考)")
    ax1.axhline(0.0872, color="#006d2c", ls=":", lw=1.1, alpha=0.8, label="stage2_v12 不补全 (0.087)")
    ax1.axhline(0.1130, color="#d62728", ls="--", lw=1.2, alpha=0.85, label="real31_2_vt 不补全 (0.113)")
    for b, v, f1, fg in zip(b1, s2_lp, s2_f1, s2_fpgt):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.003, f"{v:.3f}\nFP {fg:.2f}",
                 ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    for b, v in zip(b2, r3_lp):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.003, f"{v:.3f}",
                 ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["step_8000\n(选中主ckpt)", "step_10000", "step_12000", "step_14000"], fontsize=9)
    ax1.set_ylim(0, 0.185)
    ax1.set_ylabel("LPIPS ↓ (越低越好)", fontsize=10)
    ax1.set_title("为什么选 step_8000：后半段合成集与真实集双料最优", fontsize=11, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=7.8, ncol=2)
    ax1.grid(axis="y", ls=":", alpha=0.5)

    # Right: real31_2_vt inference-side trick ablations (verified numbers from task-220 & task-208)
    labels = [
        "P2a s8k\nraw",
        "P2a s8k\n+防爆屏",
        "P2a s8k\n+5候选投票",
        "P2-multi\ns8k raw",
        "P2-multi\n+放宽阈值\n+防爆屏",
        "P2-multi\n+5候选投票",
        "P2-multi\n+防爆屏\n(最优)",
    ]
    lpips_v = [0.1289, 0.1233, 0.1174, 0.1263, 0.1151, 0.1148, 0.1131]
    prec_v  = [0.243,  0.254,  0.356,  0.238,  0.409,  0.390,  0.452]
    cols    = ["#9ecae1", "#6baed6", "#2171b5", "#fdae6b", "#fd8d3c", "#e6550d", "#006d2c"]

    x2 = np.arange(len(labels))
    bars2 = ax2.bar(x2, lpips_v, color=cols, width=0.62, edgecolor="#222222", lw=0.5)
    ax2.axhline(0.1130, color="#d62728", ls="--", lw=1.3, label="不补全验收线 (LPIPS 0.1130)")
    for b, lp, pr in zip(bars2, lpips_v, prec_v):
        ax2.text(b.get_x() + b.get_width() / 2, lp + 0.0012, f"{lp:.4f}\n(P {pr:.2f})",
                 ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels, fontsize=8.2)
    ax2.set_ylim(0.095, 0.142)
    ax2.set_ylabel("real31_2_vt LPIPS ↓ (括号为 Precision ↑)", fontsize=9.5)
    ax2.set_title("二阶段推理侧 Trick 消融（real31_2_vt，全程零 GT）", fontsize=11, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(axis="y", ls=":", alpha=0.5)

    plt.tight_layout()
    p = OUT / "01_p2_multi_metrics.png"
    plt.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {p}")


def plot_04_trick_demo():
    """Visual demo of Trick 1 (blowup guard |C|/|I|<=0.50) & Trick 3 (5-cand pixel vote >=3/5)
    on the 3 caught blowups + 3 clean completions in real31_2_vt for P2-multi s8k.
    """
    dset = "real31_2_vt"
    tdir = REPO / "eval" / dset
    tag = f"{P2M}_step_8000"
    d_def = REPO / f"eval_results/{dset}_{tag}/task2_complete_pp"
    d_s4  = REPO / f"eval_results/{dset}_s4t0.3_{tag}/task2_complete_pp"

    samples = [
        ("U4ED8_real_v02", "爆屏被拦截"),
        ("U706B_real_v04", "爆屏被拦截"),
        ("U706B_real_v03", "爆屏被拦截"),
        ("U5949_real_v02", "正常补全保留"),
        ("U5B98_real_v04", "正常补全保留"),
        ("U9ED1_real_v04", "正常补全保留"),
    ]

    titles = ["真实残缺输入", "GT 完整字形", "P2-multi s8k\n原始输出(误差图)", "Trick 1: 防爆屏\n(|C|/|I|≤0.50)", "Trick 3: 5候选\n像素多数票(≥3/5)"]
    fig, axes = plt.subplots(len(samples), 5, figsize=(11.2, 13.0), dpi=140)

    for r, (u, role) in enumerate(samples):
        ch = chr(int(u.split("_")[0][1:], 16))
        Iimg = load_png_on_canvas(str(tdir / "png" / f"{u}.png"), 200)
        I = Iimg.mean(2) < 0.5
        G = np.asarray(Image.open(tdir / "gt200" / f"{u}.png").convert("L")) < 128
        M = G & ~I
        inp_rgb = (Iimg * 255).astype(np.uint8)
        gt_rgb = np.asarray(Image.open(tdir / "gt200" / f"{u}.png").convert("RGB"))

        # Load 5 slots
        paths = [d_def / f"{u}_candidate_1_completion.svg"] + [d_s4 / f"{u}_candidate_{k}_completion.svg" for k in range(1, 5)]
        Cs, blows = [], []
        for pth in paths:
            layer = render_svg_rgba(pth.read_text(encoding="utf-8"), 200) if pth.exists() else None
            if layer is None:
                Cs.append(np.zeros_like(I)); blows.append(False)
            else:
                P = over(Iimg, layer)
                C = (P.mean(2) < 0.5) & ~I
                Cs.append(C); blows.append((C.sum() / max(1, I.sum())) > 0.50)

        C_raw = Cs[0]
        ratio = C_raw.sum() / max(1, I.sum())
        C_guard = np.zeros_like(I) if blows[0] else C_raw

        valid_Cs = [c for c, b in zip(Cs, blows) if not b]
        C_vote = (np.sum([c.astype(np.int32) for c in valid_Cs], axis=0) >= 3) if valid_Cs else np.zeros_like(I)

        def f1_of(C):
            tp = int((C & M).sum()); fp = int((C & ~M).sum()); fn = int((M & ~C).sum())
            return 2 * tp / max(1, 2 * tp + fp + fn)

        row_imgs = [inp_rgb, gt_rgb, make_err_map(I, C_raw, M), make_err_map(I, C_guard, M), make_err_map(I, C_vote, M)]
        row_lbls = [
            None, None,
            f"|C|/|I|={ratio:.2f} | F1 {f1_of(C_raw):.2f}",
            ("已拦截退回 (安全)" if blows[0] else f"放行保留 | F1 {f1_of(C_guard):.2f}"),
            f"有效票 {len(valid_Cs)}/5 | F1 {f1_of(C_vote):.2f}",
        ]
        for c_idx, (img, lbl) in enumerate(zip(row_imgs, row_lbls)):
            ax = axes[r, c_idx]
            ax.imshow(img)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#cccccc"); sp.set_linewidth(0.7)
            if r == 0:
                ax.set_title(titles[c_idx], fontsize=9.2, fontweight="bold", pad=5)
            if c_idx == 0:
                ax.set_ylabel(f"{ch} {u.split('_')[-1]}\n({role})", fontsize=8.5, rotation=0, labelpad=40, va="center", fontweight="bold",
                              color="#c51b7d" if "拦截" in role else "#006d2c")
            if lbl:
                col = "#c51b7d" if (c_idx == 2 and blows[0]) else ("#006d2c" if ("拦截" in lbl or "保留" in lbl) else "#333333")
                ax.set_xlabel(lbl, fontsize=7.6, color=col, fontweight="bold", labelpad=2)

    fig.suptitle("二阶段推理侧 Trick 直观效果：防爆屏拦截（前 3 行）与正常放行（后 3 行）", fontsize=12, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    p = OUT / "04_p2_guard_and_consensus_demo.png"
    plt.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {p}")


if __name__ == "__main__":
    plot_01_updated()
    plot_04_trick_demo()
