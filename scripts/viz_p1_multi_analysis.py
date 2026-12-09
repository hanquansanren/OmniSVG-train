#!/usr/bin/env python3
"""Generate updated visual analysis figures for P1-multi (step_14000) Wave 1 + Wave 2."""
import csv
import io
import json
from pathlib import Path

import cairosvg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO = Path("/data/phd23_weiguang_zhang/works/OmniSVG-train")
OUT = REPO / "figures" / "p1_multi_analysis"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "Droid Sans Fallback", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

P1M = "omnisvg_p1_multi17_v12_20261209_021710_step_14000"
OFZ = "omnisvg_4b_a6000_20261123_004036_step_14000"

DIRS = {
    "ofz_greedy": REPO / f"eval_results/real31_{OFZ}/task1_img2svg_pp",
    "ofz_b1": REPO / f"eval_results/real31_b1_t0.5_{OFZ}/strategy_final_notrunc",
    "ofz_b2b": REPO / f"eval_results/real31_b2b_t0.3_{OFZ}/strategy_final_notrunc",
    "ofz_dvt": REPO / f"eval_results/real31_bin_vt_{OFZ}/task1_img2svg_pp",
    "p1m_greedy": REPO / f"eval_results/real31_{P1M}/task1_img2svg_pp",
    "p1m_b2a": REPO / f"eval_results/real31_b2a_t0.01_{P1M}/strategy_final_notrunc",
    "p1m_b2b": REPO / f"eval_results/real31_b2b_t0.3_{P1M}/strategy_final_notrunc",
    "p1m_b1": REPO / f"eval_results/real31_b1_t0.5_{P1M}/strategy_final_notrunc",
    "p1m_csynth": REPO / f"eval_results/real31_bin_synthlike_{P1M}/task1_img2svg_pp",
    "p1m_cbin": REPO / f"eval_results/real31_bin_{P1M}/task1_img2svg_pp",
    "p1m_cbin_b1": REPO / f"eval_results/real31_bin_b1_t0.5_{P1M}/strategy_final_notrunc",
    "p1m_dvt": REPO / f"eval_results/real31_bin_vt_{P1M}/task1_img2svg_pp",
    "p1m_dvt_b1": REPO / f"eval_results/real31_bin_vt_b1_t0.5_{P1M}/strategy_final_notrunc",
}


def load_summary(d: Path):
    m = json.loads((d / "metrics_cand1/img2svg_summary.json").read_text())
    a = json.loads((d / "metrics_cand1/aux_summary.json").read_text())
    return m, a


def load_per_sample(d: Path):
    m = {r["id"]: float(r["lpips"]) for r in csv.DictReader(open(d / "metrics_cand1/img2svg_per_sample.csv"))}
    a = {r["id"]: float(r["ink_iou"]) for r in csv.DictReader(open(d / "metrics_cand1/aux_per_sample.csv"))}
    return m, a


def render_svg(svg_path: Path, size=200):
    if not svg_path.exists():
        return np.full((size, size, 3), 245, dtype=np.uint8)
    png = cairosvg.svg2png(url=str(svg_path), output_width=size, output_height=size, background_color="white")
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))


def load_img(path: Path, size=200):
    return np.asarray(Image.open(path).convert("RGB").resize((size, size), Image.Resampling.LANCZOS))


def make_error_map(pred_rgb: np.ndarray, gt_rgb: np.ndarray):
    p = pred_rgb.mean(axis=2) < 128
    g = gt_rgb.mean(axis=2) < 128
    out = np.full_like(pred_rgb, 255)
    out[p & g] = [46, 160, 67]     # TP green
    out[p & ~g] = [220, 53, 69]    # FP red
    out[~p & g] = [45, 118, 220]   # FN blue
    return out


def plot_01_metrics():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.8), dpi=160)

    items = [
        ("旧FZCao\n原图greedy", "ofz_greedy", "#9aa0a6"),
        ("旧FZCao\nd-vt greedy", "ofz_dvt", "#bdbdbd"),
        ("旧FZCao\n原图b1", "ofz_b1", "#5f6368"),
        ("P1-multi\n原图greedy", "p1m_greedy", "#6baed6"),
        ("P1-multi\n原图b2(T=0.3)", "p1m_b2b", "#2171b5"),
        ("P1-multi\n原图b1", "p1m_b1", "#006d2c"),
        ("P1-multi\nc-bin greedy", "p1m_cbin", "#fdae6b"),
        ("P1-multi\nc-bin+b1", "p1m_cbin_b1", "#f16913"),
        ("P1-multi\nd-vt greedy", "p1m_dvt", "#fd8d3c"),
        ("P1-multi\nd-vt+b1", "p1m_dvt_b1", "#a63603"),
    ]
    labels, lpips_vals, iou_vals, colors = [], [], [], []
    for lbl, key, col in items:
        if not (DIRS[key] / "metrics_cand1/img2svg_summary.json").exists():
            continue
        m, a = load_summary(DIRS[key])
        labels.append(lbl)
        lpips_vals.append(m["lpips"])
        iou_vals.append(a["mean_ink_iou"])
        colors.append(col)

    x = np.arange(len(labels))
    bars = ax1.bar(x, lpips_vals, color=colors, width=0.68, edgecolor="#222222", linewidth=0.5)
    ax1.axhline(0.20, color="#d62728", linestyle="--", linewidth=1.2, label="暂定验收线 (LPIPS ≤ 0.20)")
    ax1.axhline(0.10, color="#2ca25f", linestyle=":", linewidth=1.3, label="LPIPS = 0.10 标杆线")
    for b, lp, iou in zip(bars, lpips_vals, iou_vals):
        ax1.text(b.get_x() + b.get_width() / 2, lp + 0.006, f"{lp:.3f}\n({iou:.2f})",
                 ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.8, rotation=22, ha="right")
    ax1.set_ylim(0, 0.43)
    ax1.set_ylabel("LPIPS ↓ (柱顶括号内为 Ink IoU ↑)", fontsize=9.5)
    ax1.set_title("real31 Wave 1 + Wave 2 完整策略对比 (n=40)", fontsize=11, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.2)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    # Right: per-char LPIPS breakdown
    per_ofz, _ = load_per_sample(DIRS["ofz_greedy"])
    per_p1g, _ = load_per_sample(DIRS["p1m_greedy"])
    per_p1b1, _ = load_per_sample(DIRS["p1m_b1"])
    per_p1vtb1, _ = load_per_sample(DIRS["p1m_dvt_b1"])

    chars = sorted(set(u.split("_")[0] for u in per_p1g))
    char_labels = [chr(int(c[1:], 16)) for c in chars]
    def grp_mean(d):
        return [np.mean([v for k, v in d.items() if k.startswith(c + "_")]) for c in chars]

    x2 = np.arange(len(chars))
    w = 0.20
    ax2.bar(x2 - 1.5 * w, grp_mean(per_ofz), w, label="旧FZCao 原图greedy", color="#9aa0a6")
    ax2.bar(x2 - 0.5 * w, grp_mean(per_p1g), w, label="P1-multi 原图greedy", color="#6baed6")
    ax2.bar(x2 + 0.5 * w, grp_mean(per_p1b1), w, label="P1-multi 原图b1", color="#006d2c")
    ax2.bar(x2 + 1.5 * w, grp_mean(per_p1vtb1), w, label="P1-multi d-vt+b1", color="#a63603")
    ax2.axhline(0.20, color="#d62728", linestyle="--", linewidth=1.1, alpha=0.8)
    ax2.axhline(0.10, color="#2ca25f", linestyle=":", linewidth=1.1, alpha=0.8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(char_labels, fontsize=11)
    ax2.set_ylim(0, 0.48)
    ax2.set_ylabel("按字平均 LPIPS ↓", fontsize=10)
    ax2.set_title("real31 分字对比：10 个字全线压低（仅“火”因 v03 偏高）", fontsize=11, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    p = OUT / "01_strategy_metrics.png"
    plt.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {p}")


def plot_02_gallery():
    per_ofz, iou_ofz = load_per_sample(DIRS["ofz_greedy"])
    per_p1g, iou_p1g = load_per_sample(DIRS["p1m_greedy"])
    per_p1b1, iou_p1b1 = load_per_sample(DIRS["p1m_b1"])
    per_p1vtb1, iou_p1vtb1 = load_per_sample(DIRS["p1m_dvt_b1"])

    chars = sorted(set(u.split("_")[0] for u in per_p1g))
    chosen = []
    for c in chars:
        cands = [u for u in sorted(per_p1g) if u.startswith(c + "_")]
        best_u = max(cands, key=lambda u: per_ofz[u] - per_p1vtb1[u])
        chosen.append(best_u)

    cols = [
        ("原始照片", None, None, None),
        ("GT 完整字形", None, None, None),
        ("旧FZCao greedy", DIRS["ofz_greedy"], per_ofz, iou_ofz),
        ("P1-multi greedy", DIRS["p1m_greedy"], per_p1g, iou_p1g),
        ("P1-multi 原图b1", DIRS["p1m_b1"], per_p1b1, iou_p1b1),
        ("P1-multi d-vt+b1", DIRS["p1m_dvt_b1"], per_p1vtb1, iou_p1vtb1),
    ]

    fig, axes = plt.subplots(len(chosen), len(cols), figsize=(12.2, 20.5), dpi=140)
    for r, uid in enumerate(chosen):
        ch = chr(int(uid.split("_")[0][1:], 16))
        for c_idx, (title, d, lp_d, iou_d) in enumerate(cols):
            ax = axes[r, c_idx]
            if c_idx == 0:
                img = load_img(REPO / "eval/real31/png" / f"{uid}.png")
                ax.set_ylabel(f"{ch}\n{uid.split('_')[-1]}", fontsize=9.5, rotation=0, labelpad=26, va="center", fontweight="bold")
            elif c_idx == 1:
                img = load_img(REPO / "eval/real31/gt200" / f"{uid}.png")
            else:
                img = render_svg(d / f"{uid}_candidate_1.svg")
                lp, iou = lp_d[uid], iou_d[uid]
                col = "#006d2c" if lp <= 0.12 else ("#b35806" if lp <= 0.22 else "#c51b7d")
                ax.set_xlabel(f"LPIPS {lp:.3f} | IoU {iou:.2f}", fontsize=7.5, color=col, fontweight="bold", labelpad=2)
            ax.imshow(img)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#cccccc"); sp.set_linewidth(0.7)
            if r == 0:
                ax.set_title(title, fontsize=9.5, fontweight="bold", pad=6)

    fig.suptitle("P1-multi 真实集 (real31) 10 字演进图：单字体 → 多字体 → 原图 b1 → d-vt + b1", fontsize=12.5, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.988])
    p = OUT / "02_real31_gallery_10chars.png"
    plt.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {p}")


def plot_03_worst6():
    per_p1b1, iou_p1b1 = load_per_sample(DIRS["p1m_b1"])
    per_p1vtb1, iou_p1vtb1 = load_per_sample(DIRS["p1m_dvt_b1"])
    per_p1binb1, iou_p1binb1 = load_per_sample(DIRS["p1m_cbin_b1"])

    # Show the 6 hardest samples under original b1, and how d-vt+b1 rescues them
    worst = sorted(per_p1b1.keys(), key=lambda u: -per_p1b1[u])[:6]
    print("\n=== WAVE 2 RESCUE ON ORIGINAL-b1 WORST 6 ===")
    for u in worst:
        ch = chr(int(u.split("_")[0][1:], 16))
        print(f"  {u:16s} ({ch}) | orig_b1: {per_p1b1[u]:.3f} (IoU {iou_p1b1[u]:.2f}) -> "
              f"c-bin+b1: {per_p1binb1[u]:.3f} (IoU {iou_p1binb1[u]:.2f}) | "
              f"d-vt+b1: {per_p1vtb1[u]:.3f} (IoU {iou_p1vtb1[u]:.2f})")

    worst_vtb1 = sorted(per_p1vtb1.keys(), key=lambda u: -per_p1vtb1[u])[:5]
    print("\n=== TOP 5 REMAINING WORST IN d-vt+b1 ===")
    for u in worst_vtb1:
        ch = chr(int(u.split("_")[0][1:], 16))
        print(f"  {u:16s} ({ch}) | d-vt+b1: LPIPS={per_p1vtb1[u]:.3f} IoU={iou_p1vtb1[u]:.3f}")

    titles = ["原始照片", "无监督二值化参考", "GT 完整字形", "P1-multi 原图b1", "P1-multi d-vt+b1", "d-vt+b1 误差图(绿/红/蓝)"]
    fig, axes = plt.subplots(len(worst), 6, figsize=(12.2, 12.6), dpi=140)
    for r, uid in enumerate(worst):
        ch = chr(int(uid.split("_")[0][1:], 16))
        gt = load_img(REPO / "eval/real31/gt200" / f"{uid}.png")
        pred_b1 = render_svg(DIRS["p1m_b1"] / f"{uid}_candidate_1.svg")
        pred_vtb1 = render_svg(DIRS["p1m_dvt_b1"] / f"{uid}_candidate_1.svg")
        err = make_error_map(pred_vtb1, gt)
        imgs = [
            load_img(REPO / "eval/real31/png" / f"{uid}.png"),
            load_img(REPO / "eval/real31_bin/png" / f"{uid}.png"),
            gt,
            pred_b1,
            pred_vtb1,
            err,
        ]
        for c_idx, img in enumerate(imgs):
            ax = axes[r, c_idx]
            ax.imshow(img)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#cccccc"); sp.set_linewidth(0.7)
            if r == 0:
                ax.set_title(titles[c_idx], fontsize=9.2, fontweight="bold", pad=5)
            if c_idx == 0:
                ax.set_ylabel(f"{ch}\n{uid.split('_')[-1]}", fontsize=9.5, rotation=0, labelpad=26, va="center", fontweight="bold")
            elif c_idx == 3:
                ax.set_xlabel(f"LPIPS {per_p1b1[uid]:.3f} | IoU {iou_p1b1[uid]:.2f}", fontsize=7.8, color="#c51b7d", fontweight="bold", labelpad=2)
            elif c_idx == 4:
                col = "#006d2c" if per_p1vtb1[uid] <= 0.15 else ("#b35806" if per_p1vtb1[uid] <= 0.25 else "#c51b7d")
                ax.set_xlabel(f"LPIPS {per_p1vtb1[uid]:.3f} | IoU {iou_p1vtb1[uid]:.2f}", fontsize=7.8, color=col, fontweight="bold", labelpad=2)

    fig.suptitle("Wave 2 诊断：原图 b1 最差 6 例在 d-vt + b1 下的救回情况（仅剩 火v03 孤例 IoU<0.7）", fontsize=12, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    p = OUT / "03_real31_worst6_error_map.png"
    plt.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {p}")


if __name__ == "__main__":
    plot_01_metrics()
    plot_02_gallery()
    plot_03_worst6()
