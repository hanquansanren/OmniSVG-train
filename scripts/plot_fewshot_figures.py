#!/usr/bin/env python3
"""
few-shot 补全实验的论文插图（stage2_v10id）：

  图 1  fewshot_qualitative（PDF / PNG / PPTX）：定性对比网格。
        行 = 第一阶段带噪声输入 / 第二阶段残缺输入 / 0-shot / 1~4-shot / GT，列 = 样本。
        补全部分按误差着色：补对 = 绿，多补 = 红，漏补 = 浅蓝，残存墨迹 = 黑。
        该字形在 k-shot 微调中出现过（seen）时，格子右上角标 "seen"。
        默认样本为 SAMPLES（按 --rank 打分挑出：随 k 增大红/蓝单调减少、绿单调增加）；
        --all 改为 10 个字统一取第 --glyph_rank 个字形的 --variant 变体（不挑样本）。
        PPTX 中每格是单独的图片，文字、图例、seen 标记均为可编辑的文本框/形状。
  图 2  fewshot_curve（PDF / PNG）：k-指标曲线。点为组内中位数，阴影为四分位距（25%~75%），
        实线 unseen、虚线 seen，水平虚线为不补全基线。

着色所用的预测/GT 图像与评测脚本 metrics/eval_svg_tasks.py 完全相同（残缺输入 PNG 叠加补全 SVG），
生成失败（status != ok）的样本按评测的 fallback 规则视为不补全。

用法（在仓库根目录）:
  python scripts/plot_fewshot_figures.py              # 输出到 figures/
  python scripts/plot_fewshot_figures.py --rank       # 打印全部 80 个样本的单调性打分表，用于重新挑样本
  python scripts/plot_fewshot_figures.py --samples 592B_RealSVG_g03_v00 ...   # 指定图 1 样本
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from PIL import Image  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "metrics"))
sys.path.insert(0, str(REPO / "scripts"))
from eval_svg_tasks import load_gt_image, load_png_on_canvas, over, render_svg_rgba  # noqa: E402
from fewshot_report_v10id import RUNS, TAG, ckpt_order, glyph_key, queue_runs  # noqa: E402
from fewshot_summary import per_sample_csv  # noqa: E402

TEST_DIR = REPO / "eval" / TAG
# 第一阶段输入：生成 stage2_v10id 时同一残缺样本再做边缘抖动、墨色纹理与背景噪声得到的图（与第二行残缺一致）
STAGE1_DIR = Path("/data/phd23_weiguang_zhang/works/svg_generation/phd23_weiguang_zhang_3/"
                  "noisy_stage_real_v10id/RealSVG/stage1_old2new/png")
# STAGE1_DIR 的前景/背景重新融合后的版本（scripts/harmonize_stage1.py 生成），仅用于插图
HARMONIZED_DIR = REPO / "figures" / "stage1_harmonized"
# 第一阶段 img2svg 测试集的真实古文字原图（同一字形，但残缺是真实残损，与第二行不同），U{字}_real_v{字形号}.png
REAL_DIR = REPO / "eval" / "real31" / "png"
CJK_FONT = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"
PPT_CJK_FONT = "SimSun"      # PPT 中列标题汉字的字体
PPT_LATIN_FONT = "Arial"

# 按 --rank 挑出：随 k 增大，补对（绿）单调上升，多补（红）、漏补（蓝）单调下降，每列一个不同的字
SAMPLES = [
    "592B_RealSVG_g03_v00",
    "5B98_RealSVG_g03_v00",
    "706B_RealSVG_g04_v01",
    "8CA0_RealSVG_g04_v01",
    "9EC3_RealSVG_g03_v00",
    "9ED1_RealSVG_g04_v00",
]
METHODS = ["0-shot", "1-shot", "2-shot", "3-shot", "4-shot"]

# 颜色（RGB 0~1），可按论文配色修改
INK = (0.10, 0.10, 0.10)
CORRECT = (0.17, 0.63, 0.17)
WRONG = (0.84, 0.15, 0.16)
MISSED = (0.55, 0.75, 0.92)
GT_MISSING = CORRECT
LEGEND = [
    (INK, "Remaining ink"),
    (CORRECT, "Correct completion / GT missing strokes"),
    (WRONG, "Wrongly added"),
    (MISSED, "Missed"),
]

# 图 1 版式（英寸），PDF 与 PPTX 共用
LABEL_W = 0.95
HEADER_H = 0.28
LEGEND_H = 0.32
GAP = 0.04

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "pdf.fonttype": 42,   # 嵌入 TrueType，PDF 中文字可编辑
    "ps.fonttype": 42,
    "axes.linewidth": 0.6,
})


# ---------------------------------------------------------------------------
# 数据定位
# ---------------------------------------------------------------------------

def eval_dirs():
    """{方法名: 评测结果目录}；k-shot 取训练结束时的最后一个 step checkpoint。"""
    dirs = {"0-shot": REPO / f"eval_results/{TAG}_svg_step_330000"}
    for k, _, project in sorted(RUNS + queue_runs()):
        evs = list(REPO.glob(f"eval_results/{TAG}_{project}_step_*"))
        if evs:
            dirs[f"{k}-shot"] = sorted(evs, key=lambda p: ckpt_order(p.name))[-1]
    return dirs


def load_df(eval_dir):
    return pd.read_csv(per_sample_csv(str(eval_dir))).set_index("id")


def glyph_ranks(ids):
    """{样本 ID: 该字形在本字内按编号排序的序号（1 起）}；k-shot 微调用的是序号 <= k 的字形。"""
    glyphs = {}
    for i in ids:
        c, g = glyph_key(i)
        glyphs.setdefault(c, set()).add(g)
    return {i: sorted(glyphs[glyph_key(i)[0]]).index(glyph_key(i)[1]) + 1 for i in ids}


def pick_samples(ids, glyph_rank, variant):
    """每个字取第 glyph_rank 个字形的指定变体。"""
    rank = glyph_ranks(ids)
    return sorted(i for i in ids if rank[i] == glyph_rank and i.endswith(f"_{variant}"))


# ---------------------------------------------------------------------------
# 补全着色
# ---------------------------------------------------------------------------

def ink(img):
    return img.mean(axis=2) < 0.5


def colorize(base_ink, add, gt_add=None):
    """残存墨迹黑色；有 gt_add 时补全部分按 补对/多补/漏补 着色，否则 add 视为 GT 缺失部分。"""
    out = np.ones(base_ink.shape + (3,))
    out[base_ink] = INK
    if gt_add is None:
        out[add] = GT_MISSING
        return out
    out[add & gt_add] = CORRECT
    out[add & ~gt_add] = WRONG
    out[~add & gt_add] = MISSED
    return out


def prediction(eval_dir, df, uid, base, size):
    if df.loc[uid, "status"] != "ok":
        return base
    svg = Path(eval_dir) / "task2_complete" / f"{uid}_candidate_1_completion.svg"
    if not svg.exists():
        return base
    layer = render_svg_rgba(svg.read_text(encoding="utf-8"), size)
    return base if layer is None else over(base, layer)


def completion_masks(dirs, dfs, methods, uid, size):
    base = load_png_on_canvas(str(TEST_DIR / "png" / f"{uid}.png"), size)
    base_ink = ink(base)
    gt_add = ink(load_gt_image("complete", str(TEST_DIR), uid, size)) & ~base_ink
    adds = {m: ink(prediction(dirs[m], dfs[m], uid, base, size)) & ~base_ink for m in methods}
    return base_ink, gt_add, adds


def crop_box(masks, size, margin=0.12):
    ys, xs = np.nonzero(np.any(masks, axis=0))
    if len(ys) == 0:
        return 0, size, 0, size
    pad = int(margin * size)
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    half = max(ys.max() - ys.min(), xs.max() - xs.min()) / 2 + pad
    half = min(max(half, 0.2 * size), size / 2)
    y0 = int(np.clip(cy - half, 0, size - 2 * half))
    x0 = int(np.clip(cx - half, 0, size - 2 * half))
    return y0, int(y0 + 2 * half), x0, int(x0 + 2 * half)


def stage1_image(uid, size, source):
    if source == "real":
        c, g = glyph_key(uid)
        path = REAL_DIR / f"U{c}_real_v{g:02d}.png"
    elif source == "harmonized":
        path = HARMONIZED_DIR / f"{uid}.png"
    else:
        path = STAGE1_DIR / f"{uid}.png"
    return load_png_on_canvas(str(path), size) if path.exists() else np.ones((size, size, 3))


# ---------------------------------------------------------------------------
# 挑样本：单调性打分
# ---------------------------------------------------------------------------

def rank_candidates(args):
    """全部样本按 0→4-shot 的单调性打分。G = 补对面积、R = 多补面积、B = 漏补面积，均以 GT 缺失面积归一。
    viol = 相邻 k 间 G 下降或 R/B 上升超过 tol 的累计量（越小越单调），gain = 0-shot 到 3-shot 的总改善。"""
    dirs = eval_dirs()
    dfs = {m: load_df(d) for m, d in dirs.items()}
    ids = list(dfs["0-shot"].index)
    rank = glyph_ranks(ids)
    methods = [m for m in METHODS if m in dirs]
    rows = []
    for uid in ids:
        _, gt_add, adds = completion_masks(dirs, dfs, methods, uid, 200)
        area = max(1, gt_add.sum())
        g = np.array([(adds[m] & gt_add).sum() / area for m in methods])
        r = np.array([(adds[m] & ~gt_add).sum() / area for m in methods])
        b = 1 - g
        viol = sum(max(0, x[i] - x[i + 1] - args.tol) for x in (-g, r, b) for i in range(len(methods) - 1))
        gain = (g[3] - g[0]) + (r[0] - r[3])
        rows.append((viol > args.max_viol, -gain, uid, rank[uid], g, r, viol, gain))
    rows.sort()
    print(f"{'样本':24}{'字形序号':>6}  {'viol':>5} {'gain':>5}   G(0→4-shot) / R(0→4-shot)")
    for _, _, uid, rk, g, r, viol, gain in rows[:args.top]:
        print(f"{uid:24}{rk:>6}  {viol:5.2f} {gain:5.2f}   G " + " ".join(f"{x:.2f}" for x in g)
              + "  /  R " + " ".join(f"{x:.2f}" for x in r))


# ---------------------------------------------------------------------------
# 图 1：定性网格
# ---------------------------------------------------------------------------

def build_grid(args):
    dirs = eval_dirs()
    dfs = {m: load_df(d) for m, d in dirs.items()}
    ids = list(next(iter(dfs.values())).index)
    rank = glyph_ranks(ids)
    if args.samples:
        samples = args.samples
    elif args.all:
        samples = pick_samples(ids, args.glyph_rank, args.variant)
    else:
        samples = SAMPLES
    methods = [m for m in METHODS if m in dirs]
    rows = ["stage1", "input"] + methods + ["GT"]
    labels = {
        "stage1": "Real image\n(stage-1 input)" if args.stage1_source == "real" else "Noisy image\n(stage-1 input)",
        "input": "Damaged\n(stage-2 input)",
        "GT": "GT",
        **{m: m for m in methods},
    }

    size = args.render_size
    tiles = {r: [] for r in rows}
    seen = {}
    for ci, uid in enumerate(samples):
        base_ink, gt_add, adds = completion_masks(dirs, dfs, methods, uid, size)
        y0, y1, x0, x1 = crop_box([gt_add, *adds.values()], size) if args.crop else (0, size, 0, size)
        tiles["stage1"].append(stage1_image(uid, size, args.stage1_source)[y0:y1, x0:x1])
        tiles["input"].append(colorize(base_ink, np.zeros_like(base_ink))[y0:y1, x0:x1])
        for m in methods:
            tiles[m].append(colorize(base_ink, adds[m], gt_add)[y0:y1, x0:x1])
            k = int(m[0])
            seen[(m, ci)] = k > 0 and rank[uid] <= k
        tiles["GT"].append(colorize(base_ink, gt_add)[y0:y1, x0:x1])
    headers = [chr(int(uid[:4], 16)) for uid in samples]
    return {"samples": samples, "rows": rows, "labels": labels, "tiles": tiles, "seen": seen, "headers": headers}


def plot_qualitative(grid, args, out_dir):
    rows, samples, tiles = grid["rows"], grid["samples"], grid["tiles"]
    n_r, n_c = len(rows), len(samples)
    t = args.tile_inch
    w = LABEL_W + n_c * t + (n_c - 1) * GAP + 0.05
    h = HEADER_H + n_r * t + (n_r - 1) * GAP + LEGEND_H
    fig = plt.figure(figsize=(w, h))
    cjk = font_manager.FontProperties(fname=CJK_FONT, size=10)
    for ri, r in enumerate(rows):
        for ci in range(n_c):
            left = LABEL_W + ci * (t + GAP)
            top = HEADER_H + ri * (t + GAP)
            ax = fig.add_axes([left / w, 1 - (top + t) / h, t / w, t / h])
            ax.imshow(tiles[r][ci], interpolation="lanczos")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color("0.8")
                s.set_linewidth(0.4)
            if grid["seen"].get((r, ci)):
                ax.text(0.97, 0.97, "seen", transform=ax.transAxes, ha="right", va="top", fontsize=5.5,
                        color="0.35", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="0.75", lw=0.3, alpha=0.9))
            if ri == 0:
                ax.set_title(grid["headers"][ci], fontproperties=cjk, pad=2)
            if ci == 0:
                ax.set_ylabel(grid["labels"][r], rotation=0, ha="right", va="center", labelpad=4, fontsize=7.5)
    fig.legend(handles=[Patch(color=c, label=s) for c, s in LEGEND], loc="lower center", ncol=4, frameon=False,
               fontsize=7, handlelength=1.2, bbox_to_anchor=(0.5, 0.0))
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fewshot_qualitative.{ext}", dpi=300)
    plt.close(fig)


def write_pptx(grid, args, out_dir):
    """单页 PPTX：每格为单独图片，行/列标签、seen 标记、图例均为可编辑对象，版式与 PDF 一致。"""
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
    from pptx.util import Inches, Pt

    rows, samples, tiles = grid["rows"], grid["samples"], grid["tiles"]
    n_r, n_c = len(rows), len(samples)
    t = args.tile_inch
    w = LABEL_W + n_c * t + (n_c - 1) * GAP + 0.05
    h = HEADER_H + n_r * t + (n_r - 1) * GAP + LEGEND_H
    tile_dir = out_dir / "fewshot_qualitative_tiles"
    tile_dir.mkdir(exist_ok=True)

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(w), Inches(h)
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    def rgb(c):
        return RGBColor(*(int(round(v * 255)) for v in c))

    def textbox(x, y, bw, bh, text, size, align=PP_ALIGN.CENTER, font=PPT_LATIN_FONT, color=(0, 0, 0)):
        tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(bw), Inches(bh))
        tf = tb.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.word_wrap = True
        for li, line in enumerate(text.split("\n")):
            p = tf.paragraphs[0] if li == 0 else tf.add_paragraph()
            p.alignment = align
            run = p.add_run()
            run.text = line
            run.font.size = Pt(size)
            run.font.name = font
            run.font.color.rgb = rgb(color)
            rpr = run._r.get_or_add_rPr()
            ea = rpr.makeelement("{http://schemas.openxmlformats.org/drawingml/2006/main}ea", {"typeface": font})
            rpr.append(ea)
        return tb

    for ci, head in enumerate(grid["headers"]):
        textbox(LABEL_W + ci * (t + GAP), 0, t, HEADER_H, head, 12, font=PPT_CJK_FONT)
    for ri, r in enumerate(rows):
        top = HEADER_H + ri * (t + GAP)
        textbox(0, top, LABEL_W - 0.06, t, grid["labels"][r], 7.5, align=PP_ALIGN.RIGHT)
        for ci in range(n_c):
            left = LABEL_W + ci * (t + GAP)
            path = tile_dir / f"r{ri}_{r}_c{ci}_{samples[ci]}.png"
            Image.fromarray((np.clip(tiles[r][ci], 0, 1) * 255).astype(np.uint8)).save(path)
            pic = slide.shapes.add_picture(str(path), Inches(left), Inches(top), Inches(t), Inches(t))
            pic.line.color.rgb = RGBColor(0xCC, 0xCC, 0xCC)
            pic.line.width = Pt(0.4)
            if grid["seen"].get((r, ci)):
                bw, bh = 0.27, 0.12
                box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left + t - bw - 0.02),
                                             Inches(top + 0.02), Inches(bw), Inches(bh))
                box.fill.solid()
                box.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                box.line.color.rgb = RGBColor(0xBF, 0xBF, 0xBF)
                box.line.width = Pt(0.3)
                box.shadow.inherit = False
                tf = box.text_frame
                tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
                p = tf.paragraphs[0]
                p.alignment = PP_ALIGN.CENTER
                run = p.add_run()
                run.text = "seen"
                run.font.size = Pt(5.5)
                run.font.name = PPT_LATIN_FONT
                run.font.color.rgb = RGBColor(0x59, 0x59, 0x59)

    y = h - LEGEND_H + 0.08
    widths = [1.0, 2.25, 0.95, 0.6]
    x = (w - sum(widths)) / 2
    for (c, s), iw in zip(LEGEND, widths):
        sq = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y + 0.04), Inches(0.12), Inches(0.09))
        sq.fill.solid()
        sq.fill.fore_color.rgb = rgb(c)
        sq.line.fill.background()
        sq.shadow.inherit = False
        textbox(x + 0.16, y, iw - 0.16, 0.17, s, 7, align=PP_ALIGN.LEFT)
        x += iw
    prs.save(out_dir / "fewshot_qualitative.pptx")


# ---------------------------------------------------------------------------
# 图 2：k-指标曲线
# ---------------------------------------------------------------------------

def quantiles(df, ids, metric):
    v = df.loc[[i for i in ids if i in df.index], metric]
    return v.quantile(0.25), v.median(), v.quantile(0.75)


def plot_curve(args, out_dir):
    dirs = eval_dirs()
    dfs = {m: load_df(d) for m, d in dirs.items()}
    base = load_df(REPO / f"eval_results/donothing_{TAG}")
    ids = list(base.index)
    rank = glyph_ranks(ids)
    metrics = [("mse", "MSE ↓"), ("lpips", "LPIPS ↓")] + ([("ssim", "SSIM ↑")] if args.with_ssim else [])

    fig, axes = plt.subplots(1, len(metrics), figsize=(args.curve_width, 1.75), squeeze=False)
    for ax, (m, label) in zip(axes[0], metrics):
        series = {"unseen": [(0, *quantiles(dfs["0-shot"], ids, m))], "seen": []}
        for k in (1, 2, 3, 4):
            name = f"{k}-shot"
            if name not in dfs:
                continue
            seen = [i for i in ids if rank[i] <= k]
            unseen = [i for i in ids if rank[i] > k]
            series["seen"].append((k, *quantiles(dfs[name], seen, m)))
            if unseen:
                series["unseen"].append((k, *quantiles(dfs[name], unseen, m)))
        for grp, style, color in (("unseen", "-", "#1f77b4"), ("seen", "--", "#ff7f0e")):
            pts = np.array(series[grp])
            if len(pts) == 0:
                continue
            ax.fill_between(pts[:, 0], pts[:, 1], pts[:, 3], color=color, alpha=0.15, linewidth=0)
            ax.plot(pts[:, 0], pts[:, 2], style, marker="o", ms=3, lw=1.2, color=color, label=grp)
        ax.axhline(base[m].median(), color="0.4", ls=":", lw=1.0, label="no completion")
        ax.set_xticks([0, 1, 2, 3, 4])
        ax.set_xlabel("k (shots per character)")
        ax.set_title(label, fontsize=8, pad=3)
        ax.grid(alpha=0.25, lw=0.4)
        ax.tick_params(length=2, width=0.5)
    axes[0][0].legend(frameon=False, fontsize=6.5, loc="upper right")
    fig.tight_layout(pad=0.4, w_pad=1.0)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fewshot_curve.{ext}", dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", default=str(REPO / "figures"))
    ap.add_argument("--samples", nargs="+", help="图 1 的样本 ID 列表（覆盖 SAMPLES）")
    ap.add_argument("--all", action="store_true", help="图 1 用全部 10 个字的同一字形/变体，不挑样本")
    ap.add_argument("--glyph_rank", type=int, default=4, help="--all 时每个字取第几个字形（默认 4）")
    ap.add_argument("--variant", default="v00", help="--all 时的残缺变体：v00 或 v01")
    ap.add_argument("--rank", action="store_true", help="只打印候选样本的单调性打分表，不画图")
    ap.add_argument("--tol", type=float, default=0.03, help="--rank：相邻 k 间允许的小幅反向波动")
    ap.add_argument("--max_viol", type=float, default=0.05, help="--rank：viol 不超过该值视为单调")
    ap.add_argument("--top", type=int, default=30, help="--rank：打印前多少个")
    ap.add_argument("--stage1_source", choices=["harmonized", "synthetic", "real"],
                    default="harmonized",
                    help="第一行：harmonized = 同一残缺样本的第一阶段带噪声输入（前景背景重新融合，见 harmonize_stage1.py）；"
                         "synthetic = 原始合成图；real = real31 真实古文字原图")
    ap.add_argument("--crop", action="store_true", help="每格裁到缺失/补全区域附近放大")
    ap.add_argument("--render_size", type=int, default=400, help="渲染分辨率（像素）")
    ap.add_argument("--tile_inch", type=float, default=0.8, help="每格边长（英寸），双栏论文全宽约 7in")
    ap.add_argument("--curve_width", type=float, default=3.4, help="图 2 宽度（英寸），单栏约 3.4in")
    ap.add_argument("--with_ssim", action="store_true", help="图 2 增加 SSIM 子图")
    ap.add_argument("--no_pptx", action="store_true", help="不输出图 1 的 PPTX")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(REPO)
    if args.rank:
        rank_candidates(args)
        return
    grid = build_grid(args)
    plot_qualitative(grid, args, out_dir)
    if not args.no_pptx:
        write_pptx(grid, args, out_dir)
    plot_curve(args, out_dir)
    print("图 1 样本:", ", ".join(grid["samples"]))
    print("输出:", *sorted(str(p) for p in out_dir.glob("fewshot_*") if p.is_file()), sep="\n  ")


if __name__ == "__main__":
    main()
