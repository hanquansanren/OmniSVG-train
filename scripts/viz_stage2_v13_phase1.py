#!/usr/bin/env python3
"""Phase 1 visual verification figures for V13 stage-2 synthetic data improvements.

Outputs under figures/v13_phase1/:
  01_real31_vs_stage2_v13_10chars.png
  02_v13_multifont_10testchars_preview.png
  03_v13_topology_and_smoketest_charts.png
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
from scipy import ndimage

REPO = Path("/data/phd23_weiguang_zhang/works/OmniSVG-train")
sys.path.insert(0, str(REPO / "metrics"))
from eval_svg_tasks import load_png_on_canvas, over, render_svg_rgba  # noqa: E402

OUT = REPO / "figures" / "v13_phase1"
OUT.mkdir(parents=True, exist_ok=True)
PREVIEW_CACHE = Path(
    "/home/phd23_weiguang_zhang/.t3/userdata/providers/antigravity/"
    "ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/"
    "antigravity-acp/brain/c6ec41b9-c22e-4fb5-ab25-3b670669f139/scratch/v13_multifont_preview"
)

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "Droid Sans Fallback", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

P2M = "omnisvg_stage2_p2_multi17_v12_20261209_185054_step_8000"


def make_missing_mask_map(I: np.ndarray, G: np.ndarray) -> np.ndarray:
    vis = np.full((200, 200, 3), 255, dtype=np.uint8)
    vis[I] = [130, 130, 130]
    vis[G & ~I] = [45, 120, 225]
    return vis


def make_err_map(I: np.ndarray, C: np.ndarray, M: np.ndarray) -> np.ndarray:
    err = np.full((200, 200, 3), 255, dtype=np.uint8)
    err[I] = [135, 135, 135]
    err[C & M] = [34, 160, 65]     # TP green
    err[C & ~M] = [225, 48, 65]    # FP red
    err[~C & M] = [45, 120, 225]   # FN blue
    return err


def eval_sample(dset: str, uid: str):
    d = REPO / "eval" / dset
    rd = REPO / f"eval_results/{dset}_{P2M}/task2_complete_pp"
    Iimg = load_png_on_canvas(str(d / "png" / f"{uid}.png"), 200)
    I = Iimg.mean(2) < 0.5
    G = np.asarray(Image.open(d / "gt200" / f"{uid}.png").convert("L")) < 128
    M = G & ~I
    f = rd / f"{uid}_candidate_1_completion.svg"
    layer = render_svg_rgba(f.read_text(encoding="utf-8"), 200) if f.exists() else None
    P = over(Iimg, layer) if layer is not None else Iimg
    C = (P.mean(2) < 0.5) & ~I
    tp = int((C & M).sum())
    fp = int((C & ~M).sum())
    fn = int((M & ~C).sum())
    rec = tp / max(1, int(M.sum()))
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    inp_rgb = (Iimg * 255).astype(np.uint8)
    return inp_rgb, make_missing_mask_map(I, G), make_err_map(I, C, M), layer is not None, rec, f1


def plot_01_real_vs_v13():
    m13 = json.loads((REPO / "eval/v13_eval_manifest.json").read_text())["eval_info"]
    pairs = [
        ("付", "U4ED8_real_v03", "4ED8_RealSVG_g02_v02"),
        ("光", "U5149_real_v01", "5149_RealSVG_g04_v15"),
        ("夫", "U592B_real_v02", "592B_RealSVG_g02_v04"),
        ("奉", "U5949_real_v04", "5949_RealSVG_g02_v12"),
        ("官", "U5B98_real_v02", "5B98_RealSVG_g01_v04"),
        ("干", "U5E72_real_v06", "5E72_RealSVG_g07_v12"),
        ("火", "U706B_real_v01", "706B_RealSVG_g02_v03"),
        ("負", "U8CA0_real_v02", "8CA0_RealSVG_g02_v04"),
        ("黃", "U9EC3_real_v03", "9EC3_RealSVG_g01_v06"),
        ("黑", "U9ED1_real_v01", "9ED1_RealSVG_g01_v04"),
    ]
    titles = [
        "real31_2_vt\n真实残缺输入",
        "real31_2_vt\n缺失 Mask (蓝)",
        "real31_2_vt\nP2-multi 8k 误差",
        "stage2_v13\nV13 合成输入",
        "stage2_v13\n缺失 Mask (蓝)",
        "stage2_v13\nP2-multi 8k 误差",
    ]

    fig, axes = plt.subplots(len(pairs), 6, figsize=(13.2, 20.5), dpi=140)
    for r, (ch, r_uid, v13_uid) in enumerate(pairs):
        r_inp, r_msk, r_err, r_ok, r_rec, r_f1 = eval_sample("real31_2_vt", r_uid)
        v_inp, v_msk, v_err, v_ok, v_rec, v_f1 = eval_sample("stage2_v13", v13_uid)
        st = m13[v13_uid]["strategy"]
        imgs = [r_inp, r_msk, r_err, v_inp, v_msk, v_err]
        lbls = [
            r_uid,
            None,
            f"{'无输出' if not r_ok else f'R {r_rec:.2f} | F1 {r_f1:.2f}'}",
            f"{v13_uid.replace('_RealSVG_', '_')}",
            st,
            f"{'无输出' if not v_ok else f'R {v_rec:.2f} | F1 {v_f1:.2f}'}",
        ]
        for c_idx, (img, lbl) in enumerate(zip(imgs, lbls)):
            ax = axes[r, c_idx]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#444444" if c_idx in (2, 5) else "#cccccc")
                sp.set_linewidth(0.8)
            if r == 0:
                ax.set_title(titles[c_idx], fontsize=9.2, fontweight="bold", pad=5)
            if c_idx == 0:
                ax.set_ylabel(f"{ch}", fontsize=13, rotation=0, labelpad=18, va="center", fontweight="bold")
            if lbl:
                ax.set_xlabel(lbl, fontsize=7.6, color="#222222", labelpad=2)

    fig.suptitle(
        "真实残缺 (real31_2_vt) vs V13 合成 (stage2_v13) 10 字对照及 P2-multi step_8000 因果失败映射\n"
        "灰=已有输入  蓝=缺失/漏补(FN)  绿=补对(TP)  红=多补(FP)",
        fontsize=12.0,
        fontweight="bold",
        y=0.996,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    p = OUT / "01_real31_vs_stage2_v13_10chars.png"
    plt.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {p}")


def plot_02_multifont_preview():
    meta = json.loads((PREVIEW_CACHE / "meta.json").read_text(encoding="utf-8"))
    # 10 rows (1 per test char) x 6 cols (2 font variants per char: [S_d input, Mask, S_e GT] x 2)
    by_code = {}
    for item in meta:
        by_code.setdefault(item["code"], []).append(item)
    codes = sorted(by_code.keys())

    fig, axes = plt.subplots(len(codes), 6, figsize=(13.2, 20.5), dpi=140)
    titles = [
        "样本 A: S_d 输入", "样本 A: 缺失 Mask", "样本 A: S_e GT",
        "样本 B: S_d 输入", "样本 B: 缺失 Mask", "样本 B: S_e GT",
    ]
    for r, code in enumerate(codes):
        items = by_code[code][:2]
        ch = items[0]["char"]
        for slot_i, item in enumerate(items):
            tag = item["tag"]
            se = np.asarray(Image.open(PREVIEW_CACHE / f"{tag}_se.png").convert("L").resize((200, 200), Image.BILINEAR))
            sd = np.asarray(Image.open(PREVIEW_CACHE / f"{tag}_sd.png").convert("L").resize((200, 200), Image.BILINEAR))
            G = se < 128
            I = sd < 128
            sd_rgb = np.stack([sd, sd, sd], axis=-1)
            se_rgb = np.stack([se, se, se], axis=-1)
            msk = make_missing_mask_map(I, G)

            base_col = slot_i * 3
            imgs = [sd_rgb, msk, se_rgb]
            lbls = [
                f"{item['font']}",
                f"{item['strategy']}",
                f"v{item['vidx']:02d}",
            ]
            for k, (img, lbl) in enumerate(zip(imgs, lbls)):
                ax = axes[r, base_col + k]
                ax.imshow(img)
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_edgecolor("#cccccc")
                    sp.set_linewidth(0.8)
                if r == 0:
                    ax.set_title(titles[base_col + k], fontsize=9.2, fontweight="bold", pad=5)
                if base_col + k == 0:
                    ax.set_ylabel(f"{ch}", fontsize=13, rotation=0, labelpad=18, va="center", fontweight="bold")
                ax.set_xlabel(lbl, fontsize=7.6, color="#222222", labelpad=2)

    fig.suptitle(
        "Phase 2 17 字体训练集 V13 残缺预览（覆盖测试集全部 10 个汉字：付光夫奉官干火負黃黑）\n"
        "灰=保留墨迹  蓝=V13 合成缺失（平顺齐根截断 / 孤立偏旁点画 / 跨折角）",
        fontsize=12.0,
        fontweight="bold",
        y=0.996,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    p = OUT / "02_v13_multifont_10testchars_preview.png"
    plt.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {p}")


def plot_03_charts():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.4), dpi=150)

    # Left: E0.5 topology pixel share breakdown across 4 datasets
    datasets = ["multi17 V12\n(旧训练集)", "stage2_v12\n(V12 诊断集)", "stage2_v13\n(V13 诊断集)", "real31_2_vt\n(真实残缺集)"]
    iso = np.array([6.0, 5.7, 15.3, 17.0])
    ext = np.array([28.6, 23.4, 65.3, 61.8])
    mid = np.array([43.9, 41.0, 13.5, 17.4])
    emb = np.array([21.6, 29.9, 5.9, 3.8])

    x = np.arange(len(datasets))
    w = 0.56
    ax1.bar(x, iso, w, label="isolated (<0.05) 孤立笔段", color="#1b9e77", edgecolor="#222", lw=0.6)
    ax1.bar(x, ext, w, bottom=iso, label="flush/ext (0.05-0.30) 外伸/齐根", color="#66c2a5", edgecolor="#222", lw=0.6)
    ax1.bar(x, mid, w, bottom=iso + ext, label="mid_gap (0.30-0.55) 中段缺口", color="#fc8d62", edgecolor="#222", lw=0.6)
    ax1.bar(x, emb, w, bottom=iso + ext + mid, label="embedded (>=0.55) 内嵌/窄缝", color="#8da0cb", edgecolor="#222", lw=0.6)

    low_totals = iso + ext
    unb_shares = [10.4, 10.0, 63.7, 55.0]
    for xi, lt, unb in zip(x, low_totals, unb_shares):
        ax1.text(xi, lt / 2, f"contact<0.30\n{lt:.1f}%\n(纯图 {unb:.0f}%)",
                 ha="center", va="center", fontsize=8.0, fontweight="bold", color="#111111")

    ax1.set_xticks(x)
    ax1.set_xticklabels(datasets, fontsize=9.0)
    ax1.set_ylim(0, 106)
    ax1.set_ylabel("缺失像素占比 (%)", fontsize=10)
    ax1.set_title("E0.5 残缺拓扑分布：V13 彻底逆转 V12 倒挂，对齐真实分布", fontsize=11, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.0, framealpha=0.92)
    ax1.grid(axis="y", ls=":", alpha=0.5)

    # Right: P2-multi step_8000 causal smoke test across stage2_v12 -> stage2_v13 -> real31_2_vt
    def compute_recalls(dname: str):
        d = REPO / "eval" / dname
        rd = REPO / f"eval_results/{dname}_{P2M}/task2_complete_pp"
        ids = [r["id"] for r in csv.DictReader(open(d / "test_meta.csv"))]
        tp_r = tp_g = tot_m = tp_iso = m_iso = tp_15 = m_15 = 0
        for u in ids:
            Iimg = load_png_on_canvas(str(d / "png" / f"{u}.png"), 200)
            I = Iimg.mean(2) < 0.5
            G = np.asarray(Image.open(d / "gt200" / f"{u}.png").convert("L")) < 128
            M = G & ~I
            f = rd / f"{u}_candidate_1_completion.svg"
            layer = render_svg_rgba(f.read_text(encoding="utf-8"), 200) if f.exists() else None
            P = over(Iimg, layer) if layer is not None else Iimg
            Cp = (P.mean(2) < 0.5) & ~I
            Cg = np.zeros_like(Cp) if ((Cp.sum() / max(1, I.sum())) > 0.50) else Cp
            tp_r += int((Cp & M).sum())
            tp_g += int((Cg & M).sum())
            tot_m += int(M.sum())
            dtI = ndimage.distance_transform_edt(I)
            sw = 2 * np.percentile(dtI[I], 90) if I.any() else 1.0
            Idil = ndimage.binary_dilation(I, np.ones((3, 3)))
            lab, n = ndimage.label(M, np.ones((3, 3)))
            for k in range(1, n + 1):
                C = lab == k
                a = int(C.sum())
                if 2 * ndimage.distance_transform_edt(C).max() / sw < 0.6 or a < 40:
                    continue
                border = C & ~ndimage.binary_erosion(C, np.ones((3, 3)))
                cpx = int((border & Idil).sum())
                contact = cpx / max(1, int(border.sum()))
                if contact < 0.05:
                    m_iso += a
                    tp_iso += int((Cp & C).sum())
                elif contact < 0.30 and (cpx / sw) < 1.5:
                    m_15 += a
                    tp_15 += int((Cp & C).sum())
        return [
            tp_r / max(1, tot_m),
            tp_g / max(1, tot_m),
            tp_iso / max(1, m_iso),
            tp_15 / max(1, m_15),
        ]

    v12_r = compute_recalls("stage2_v12")
    v13_r = compute_recalls("stage2_v13")
    real_r = compute_recalls("real31_2_vt")

    cats_r = ["整集像素召回\n(raw_pp)", "整集像素召回\n(防爆屏 ≤0.50)", "isolated\n(<0.05) 召回", "平顺单切面\n(c_sw<1.5) 召回"]
    x2 = np.arange(len(cats_r))
    bw = 0.25
    b1 = ax2.bar(x2 - bw, v12_r, bw, label="stage2_v12 (旧合成)", color="#2171b5", edgecolor="#222", lw=0.5)
    b2 = ax2.bar(x2, v13_r, bw, label="stage2_v13 (V13 合成)", color="#1b9e77", edgecolor="#222", lw=0.5)
    b3 = ax2.bar(x2 + bw, real_r, bw, label="real31_2_vt (真实)", color="#d95f02", edgecolor="#222", lw=0.5)

    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")

    s_v12 = json.loads((REPO / f"eval_results/stage2_v12_{P2M}/task2_complete_pp/metrics_cand1_overlay/complete_summary.json").read_text())["lpips"]
    s_v13 = json.loads((REPO / f"eval_results/stage2_v13_{P2M}/task2_complete_pp/metrics_cand1_overlay/complete_summary.json").read_text())["lpips"]
    s_real = json.loads((REPO / f"eval_results/real31_2_vt_{P2M}/task2_complete_pp/metrics_cand1_overlay/complete_summary.json").read_text())["lpips"]
    ax2.annotate(
        "LPIPS ↓ (raw_pp / 防爆屏 / 不补全):\n"
        f"• stage2_v12:  {s_v12:.4f} / — / 0.0872\n"
        f"• stage2_v13:  {s_v13:.4f} / 0.1004 / 0.1212\n"
        f"• real31_2_vt: {s_real:.4f} / 0.1131 / 0.1130",
        xy=(0.98, 0.96),
        xycoords="axes fraction",
        ha="right",
        va="top",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8f9fa", edgecolor="#bbbbbb"),
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats_r, fontsize=8.8)
    ax2.set_ylim(0, 1.02)
    ax2.set_ylabel("像素召回率 (Recall)", fontsize=10)
    ax2.set_title("Gate 2 因果冒烟：同一模型 P2-multi 8k 在 V13 上显著掉点", fontsize=11, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.2)
    ax2.grid(axis="y", ls=":", alpha=0.5)

    plt.tight_layout()
    p = OUT / "03_v13_topology_and_smoketest_charts.png"
    plt.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {p}")


if __name__ == "__main__":
    plot_01_real_vs_v13()
    plot_02_multifont_preview()
    plot_03_charts()
