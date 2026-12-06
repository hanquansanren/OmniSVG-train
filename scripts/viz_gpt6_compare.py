#!/usr/bin/env python3
"""
GPT-6-Astra vs 我们的模型 定性对比图（PDF / PNG / PPTX），列 = 样本（8 个字，表头为字符），行:

  1      Input：eval/eval_task1_2/png（带背景噪声的输入图）
  2-4    Task 1-1（eval/eval_task1_1）: GPT-6-Astra / Ours (omnisvg_4b_20261015_235508/step_22500) / GT
  5-7    Task 1-2（eval/eval_task1_2）: GPT-6-Astra / Ours (step_15000) / GT
  8-10   Task 2  （eval/eval_task2）  : GPT-6-Astra / Ours (step_330000) / GT

渲染口径与评测一致：task1 为预测 SVG 渲染到白底（GT = gt200/）；task2 为残缺输入 PNG 叠加补全路径
（GT = 输入 + json 中的 GT 补全），补全层着色（COMPLETION），残存墨迹为黑色。生成失败按评测 fallback 显示
（task1 白图，task2 未补全的输入）并标注 "no valid output"；默认要求所有格子都是有效输出，否则报错。

样本：FIXED_CHARS（或 --samples 指定的 id），可再从其余样本中按 --seed 随机抽取 --n_random 个（写入 selection.csv）。
输出（--out_dir）: gpt6_compare.{pdf,png}, gpt6_compare.pptx, selection.csv
"""

import argparse
import csv
import io
import random
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from PIL import Image  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "metrics"))
from eval_svg_tasks import (load_gt_image, load_gt_replacement_paths, load_png_on_canvas, over,  # noqa: E402
                            paths_to_svg, read_ids, render_svg_rgba, white_canvas)

GPT_DIR = REPO / "api_eval" / "results" / "gpt-6-astra"
RES = REPO / "eval_results"
INPUT_DIR = REPO / "eval" / "eval_task1_2" / "png"
_T11 = RES / "gpt6cmp_task1_1_subset8"
TASKS = [
    # (key, 组标题, 测试集, 我们的推理结果目录（按顺序取第一个存在该样本的）)
    ("task1_1", "Task 1-1", REPO / "eval" / "eval_task1_1",
     [RES / "gpt6cmp_task1_1_step_22500" / "task1_img2svg", _T11 / "task1_img2svg", _T11 / "task1_img2svg_b2"]),
    ("task1_2", "Task 1-2", REPO / "eval" / "eval_task1_2", [RES / "gpt6cmp_task1_2_step_15000" / "task1_img2svg"]),
    ("task2", "Task 2", REPO / "eval" / "eval_task2", [RES / "gpt6cmp_task2_step_330000" / "task2_complete"]),
]
METHODS = ["GPT-6-Astra", "Ours", "GT"]
INPUT_LABEL = "Input"
FIXED_CHARS = "派渠钧抗塄毗歧金"

VIS_SIZE = 400
CJK_FONT = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"
PPT_CJK_FONT = "SimSun"
PPT_LATIN_FONT = "Arial"
INK = (0.10, 0.10, 0.10)
COMPLETION = (0.17, 0.63, 0.17)
LEGEND = [(INK, "Input / observed strokes"), (COMPLETION, "Completed strokes (Task 2)")]

GROUP_W, ROW_W, HEAD_H, GAP, GROUP_GAP, LEGEND_H = 0.32, 0.92, 0.50, 0.04, 0.14, 0.30

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42})


# ---------------------------------------------------------------------------
# 单个格子
# ---------------------------------------------------------------------------

def render_file(path, size):
    if path is None or not Path(path).exists():
        return None
    return render_svg_rgba(Path(path).read_text(encoding="utf-8"), size)


def tint(base, layer, color):
    """把补全层的 alpha 用 color 叠到 base 上。"""
    rgba = layer.copy()
    rgba[:, :, :3] = color
    return over(base, rgba)


def img2svg_tile(svg_path, size):
    layer = render_file(svg_path, size)
    if layer is None:
        return white_canvas(size), False
    return over(white_canvas(size), layer), True


def complete_tile(base, svg_path, size):
    layer = render_file(svg_path, size)
    if layer is None:
        return base, False
    return tint(base, layer, COMPLETION), True


def first_existing(dirs, name):
    for d in dirs:
        if (d / name).exists():
            return d / name
    return None


def build_column(uid):
    """tiles[0] = 输入，tiles[1 + 3 * 任务 + 方法]。"""
    S = VIS_SIZE
    tiles, ok = [load_png_on_canvas(str(INPUT_DIR / f"{uid}.png"), S)], [True]
    for key, _, test_dir, ours_dirs in TASKS:
        gpt_svg = GPT_DIR / key / "metrics" / "pred_svg" / f"{uid}.svg"
        if key == "task2":
            base = load_png_on_canvas(str(test_dir / "png" / f"{uid}.png"), S)
            g, g_ok = complete_tile(base, gpt_svg, S)
            o, o_ok = complete_tile(base, first_existing(ours_dirs, f"{uid}_candidate_1_completion.svg"), S)
            gt_layer = render_svg_rgba(paths_to_svg(load_gt_replacement_paths(test_dir / "json" / f"{uid}.json")), S)
            gt = tint(base, gt_layer, COMPLETION)
        else:
            g, g_ok = img2svg_tile(gpt_svg, S)
            o, o_ok = img2svg_tile(first_existing(ours_dirs, f"{uid}_candidate_1.svg"), S)
            gt = load_gt_image("img2svg", str(test_dir), uid, S)
        tiles += [g, o, gt]
        ok += [g_ok, o_ok, True]
    return {"id": uid, "tiles": tiles, "ok": ok}


def row_label(ri):
    return INPUT_LABEL if ri == 0 else METHODS[(ri - 1) % len(METHODS)]


# ---------------------------------------------------------------------------
# 选样本
# ---------------------------------------------------------------------------

def select_samples(n_random, seed):
    ids = read_ids(str(TASKS[0][2]))
    for _, _, test_dir, _ in TASKS[1:]:
        ids = [i for i in ids if i in set(read_ids(str(test_dir)))]
    by_char = {chr(int(i[:4], 16)): i for i in ids}
    chosen = [(by_char[c], "fixed") for c in FIXED_CHARS]
    rest = sorted(i for i in ids if i not in {c[0] for c in chosen})
    if n_random:
        chosen += [(i, f"random (seed={seed})") for i in random.Random(seed).sample(rest, n_random)]
    return chosen


# ---------------------------------------------------------------------------
# 版式（行 = 输入 + 任务 × 方法，列 = 样本）
# ---------------------------------------------------------------------------

def row_tops(tile_in):
    tops, y = [HEAD_H], HEAD_H + tile_in + GROUP_GAP
    for gi in range(len(TASKS)):
        for mi in range(len(METHODS)):
            tops.append(y)
            y += tile_in + (GAP if mi < len(METHODS) - 1 else 0)
        y += GROUP_GAP if gi < len(TASKS) - 1 else 0
    return tops, y


def group_span(tops, gi, tile_in):
    n_m = len(METHODS)
    return tops[1 + gi * n_m], tops[gi * n_m + n_m] + tile_in


def page_size(n_cols, tile_in):
    _, body_h = row_tops(tile_in)
    w = GROUP_W + ROW_W + n_cols * tile_in + (n_cols - 1) * GAP + 0.05
    return w, body_h + LEGEND_H


def col_left(ci, tile_in):
    return GROUP_W + ROW_W + ci * (tile_in + GAP)


def label_of(uid):
    return chr(int(uid[:4], 16)), f"U+{uid[:4]}"


def draw(cols, tile_in, out_pdf, out_png):
    w, h = page_size(len(cols), tile_in)
    tops, _ = row_tops(tile_in)
    fig = plt.figure(figsize=(w, h))
    cjk = font_manager.FontProperties(fname=CJK_FONT, size=13)
    for gi, (_, title, _, _) in enumerate(TASKS):
        g_top, g_bot = group_span(tops, gi, tile_in)
        fig.text((GROUP_W * 0.5) / w, 1 - (g_top + g_bot) / 2 / h, title, ha="center", va="center", rotation=90,
                 fontsize=9, fontweight="bold")
        fig.add_artist(plt.Line2D([(GROUP_W - 0.02) / w] * 2, [1 - (g_top + 0.05) / h, 1 - (g_bot - 0.05) / h],
                                  color="0.4", lw=0.8))
        y = 1 - (g_top - GROUP_GAP / 2) / h
        fig.add_artist(plt.Line2D([0.08 / w, 1 - 0.05 / w], [y, y], color="0.6", lw=0.6, ls=(0, (3, 2))))
    for ri, top in enumerate(tops):
        fig.text((GROUP_W + ROW_W - 0.08) / w, 1 - (top + tile_in / 2) / h, row_label(ri), ha="right",
                 va="center", fontsize=8, fontweight="bold" if ri == 0 else "normal")
        for ci, col in enumerate(cols):
            left = col_left(ci, tile_in)
            ax = fig.add_axes([left / w, 1 - (top + tile_in) / h, tile_in / w, tile_in / h])
            ax.imshow(col["tiles"][ri], interpolation="lanczos")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("0.8")
                sp.set_linewidth(0.4)
            if not col["ok"][ri]:
                ax.text(0.03, 0.03, "no valid output", transform=ax.transAxes, ha="left", va="bottom", fontsize=5.5,
                        color="0.25", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="0.75", lw=0.3, alpha=0.9))
    for ci, col in enumerate(cols):
        ch, code = label_of(col["id"])
        cx = (col_left(ci, tile_in) + tile_in / 2) / w
        fig.text(cx, 1 - 0.18 / h, ch, ha="center", va="center", fontproperties=cjk)
        fig.text(cx, 1 - 0.40 / h, code, ha="center", va="center", fontsize=6.5)
    fig.legend(handles=[Patch(color=c, label=s) for c, s in LEGEND], loc="lower center", ncol=len(LEGEND),
               frameon=False, fontsize=7, handlelength=1.1, columnspacing=1.5, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(out_pdf, dpi=300)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def write_pptx(cols, tile_in, out_path):
    """每格单独的图片；字符表头、任务/方法标签、失败标注、图例均为可编辑文本框。"""
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.dml import MSO_LINE_DASH_STYLE
    from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
    from pptx.util import Inches, Pt

    w, h = page_size(len(cols), tile_in)
    tops, _ = row_tops(tile_in)
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(w), Inches(h)
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    def rgb(c):
        return RGBColor(*(int(round(v * 255)) for v in c))

    def textbox(x, y, bw, bh, text, size, align=PP_ALIGN.CENTER, font=PPT_LATIN_FONT, color=(0, 0, 0), bold=False,
                rotation=0):
        tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(bw), Inches(bh))
        tb.rotation = rotation
        tf = tb.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.alignment = align
        run = p.add_run()
        run.text = text
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.name = font
        run.font.color.rgb = rgb(color)
        rpr = run._r.get_or_add_rPr()
        rpr.append(rpr.makeelement("{http://schemas.openxmlformats.org/drawingml/2006/main}ea", {"typeface": font}))

    def line(x0, y0, x1, y1, color, width, dash=False):
        ln = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x0), Inches(y0), Inches(x1), Inches(y1))
        ln.line.color.rgb = rgb(color)
        ln.line.width = Pt(width)
        if dash:
            ln.line.dash_style = MSO_LINE_DASH_STYLE.DASH

    for gi, (_, title, _, _) in enumerate(TASKS):
        g_top, g_bot = group_span(tops, gi, tile_in)
        gh = g_bot - g_top
        cx, cy = GROUP_W * 0.5, (g_top + g_bot) / 2
        textbox(cx - gh / 2, cy - 0.1, gh, 0.2, title, 10, bold=True, rotation=270)
        line(GROUP_W - 0.02, g_top + 0.05, GROUP_W - 0.02, g_bot - 0.05, (0.4, 0.4, 0.4), 0.8)
        y = g_top - GROUP_GAP / 2
        line(0.08, y, w - 0.05, y, (0.6, 0.6, 0.6), 0.6, dash=True)
    for ri, top in enumerate(tops):
        textbox(GROUP_W + 0.02, top, ROW_W - 0.1, tile_in, row_label(ri), 9, align=PP_ALIGN.RIGHT, bold=ri == 0)
    for ci, col in enumerate(cols):
        left = col_left(ci, tile_in)
        ch, code = label_of(col["id"])
        textbox(left, 0.04, tile_in, 0.28, ch, 16, font=PPT_CJK_FONT)
        textbox(left, 0.32, tile_in, 0.16, code, 7)
        for ri, top in enumerate(tops):
            buf = io.BytesIO()
            Image.fromarray((np.clip(col["tiles"][ri], 0, 1) * 255).astype(np.uint8)).save(buf, format="PNG")
            pic = slide.shapes.add_picture(buf, Inches(left), Inches(top), Inches(tile_in), Inches(tile_in))
            pic.line.color.rgb = RGBColor(204, 204, 204)
            pic.line.width = Pt(0.5)
            if not col["ok"][ri]:
                textbox(left + 0.03, top + tile_in - 0.17, 0.75, 0.14, "no valid output", 6, align=PP_ALIGN.LEFT,
                        color=(0.25, 0.25, 0.25))
    x = w / 2 - 1.9
    y = h - LEGEND_H + 0.07
    for c, s in LEGEND:
        sq = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y + 0.03), Inches(0.12), Inches(0.12))
        sq.fill.solid()
        sq.fill.fore_color.rgb = rgb(c)
        sq.line.fill.background()
        iw = 0.3 + 0.058 * len(s)
        textbox(x + 0.17, y, iw - 0.17, 0.18, s, 8, align=PP_ALIGN.LEFT)
        x += iw + 0.2
    prs.save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=str(REPO / "figures" / "gpt6_compare"))
    ap.add_argument("--samples", nargs="*", default=None, help="直接指定样本 id（覆盖 FIXED_CHARS）")
    ap.add_argument("--n_random", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--tile_inch", type=float, default=1.0)
    ap.add_argument("--allow_invalid", action="store_true", help="允许出现生成失败的格子（默认报错）")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    chosen = [(s, "manual") for s in args.samples] if args.samples else select_samples(args.n_random, args.seed)
    print("selected:", *(f"{i} {label_of(i)[0]} ({r})" for i, r in chosen), sep="\n  ")
    cols = [build_column(i) for i, _ in chosen]
    bad = [f"{c['id']} {label_of(c['id'])[0]}: {row_label(ri)} ({TASKS[(ri - 1) // len(METHODS)][1]})"
           for c in cols for ri, ok in enumerate(c["ok"]) if not ok]
    if bad and not args.allow_invalid:
        sys.exit("存在无效输出的格子:\n  " + "\n  ".join(bad))

    with open(out / "selection.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["id", "char", "reason"])
        wr.writerows((i, label_of(i)[0], r) for i, r in chosen)
    draw(cols, args.tile_inch, out / "gpt6_compare.pdf", out / "gpt6_compare.png")
    write_pptx(cols, args.tile_inch, out / "gpt6_compare.pptx")
    print("saved to", out)


if __name__ == "__main__":
    main()
