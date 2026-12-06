#!/usr/bin/env python3
"""
指标说明图：用同一个样本把最终表格里的 6 组指标各自“比较哪两张图、统计哪些像素”画出来。

每行 = 一组指标；列 = 参与比较的两张图（带符号 P/I/G/C/M 标注）+ 实际被统计的像素区域（橙色）。
右侧给出该样本在这一组指标上的真实数值（来自 per_sample/*.csv，与表格同一套代码算出）。

  P 预测完整图（输入 + 预测补全）   I 输入（残缺）图   G GT 完整图
  M GT 缺失笔画（G 比 I 多出的墨迹）  C 预测补全笔画（P 比 I 多出的墨迹）

区域定义（与 eval_completion_finegrained.py 一致；为清晰此处在 400px 上绘制，膨胀量按比例放大为 4px）:
  缺失笔画区域 = dilate(M)；输入笔画区域 = dilate(I) \\ dilate(M)；背景区域 = 其余

用法: python scripts/viz_metric_explainer.py [--sample 8CA0_RealSVG_g02_v12] [--variant relaxed]
输出: figures/stage2_v12_final/metric_explainer.{png,pdf,pptx}
"""

import argparse
import csv
import io
import sys
import textwrap
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from PIL import Image  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "metrics"))
sys.path.insert(0, str(REPO / "scripts"))
from eval_svg_tasks import load_gt_image, load_png_on_canvas, white_canvas  # noqa: E402
import eval_completion_finegrained as fg  # noqa: E402
from viz_completion_compare import CORRECT, INK, MISSED, WRONG, crop_box  # noqa: E402

SRC = REPO / "figures" / "stage2_v12_finegrained"      # per_sample CSV 所在
OUT = REPO / "figures" / "stage2_v12_final"
S = 400
DIL = 2 * S // 200
REGION = (1.0, 0.62, 0.10)       # 被统计像素的高亮色（橙）
TILE, TEXT_W, GAP, TOP, BOT = 1.35, 3.0, 0.06, 0.40, 0.42

# 行定义: (编号名, 指标, 一句话含义, [(tile 标题)...], 数值键)
ROWS = [
    ("1  Global", "MSE · SSIM · LPIPS",
     "Whole image: does the completed result P look like the ground truth G?", "global"),
    ("2  Completion layer", "MSE · SSIM · LPIPS",
     "Only the strokes the model added (C) vs. only the strokes that were missing (M), each drawn on a blank canvas.",
     "layer"),
    ("3  Missing-stroke region", "MSE · SSIM · LPIPS",
     "P vs. G, counted only around the gap (dilated M): how well is the gap filled?", "regionB"),
    ("4  Input-stroke region", "MSE · SSIM · LPIPS",
     "P vs. I, counted only next to existing strokes (gap excluded): were input strokes altered? Ideal = unchanged.",
     "regionA"),
    ("5  Background region", "MSE · SSIM · LPIPS",
     "P vs. G, counted only far from input and gap: any ink added here is hallucination.", "regionO"),
    ("6  Stroke-level", "Precision · Recall · F1 · IoU · FP/GT",
     "Pixel counting on the gap: TP = correct completion, FP = wrongly added, FN = missed. "
     "Recall = TP/(TP+FN); Precision = TP/(TP+FP); IoU = TP/(TP+FP+FN); FP/GT = FP/|M|.", "stroke"),
]


def tint(base_rgb, mask, alpha=0.55):
    out = base_rgb.copy()
    out[mask] = out[mask] * (1 - alpha) + np.array(REGION) * alpha
    return out


def faint(ink_mask, level=0.82):
    out = np.ones(ink_mask.shape + (3,))
    out[ink_mask] = level
    return out


def layer(mask):
    out = white_canvas(mask.shape[0])
    out[mask] = INK
    return out


def build(uid, variant):
    I = load_png_on_canvas(str(fg.TEST_DIR / "png" / f"{uid}.png"), S)
    G = load_gt_image("complete", str(fg.TEST_DIR), uid, S)
    run = REPO / "eval_results" / fg.RUNS["ours_best"]
    P, ok = fg.predict(I, fg.completion_path(run, uid, variant), S)
    Ii, Gi, Pi = fg.ink(I), fg.ink(G), fg.ink(P)
    M, C = Gi & ~Ii, Pi & ~Ii
    B = fg.dilate(M, DIL)
    A = fg.dilate(Ii, DIL) & ~B
    O = ~(A | B)
    box = crop_box([Ii | M | C], S)
    sl = (slice(box[0], box[1]), slice(box[2], box[3]))
    img = lambda m: layer(m)[sl]
    Pimg, Iimg, Gimg = img(Pi), img(Ii), img(Gi)
    whole = np.ones_like(Ii)
    ctx = faint(Gi)
    stroke = np.ones(Ii.shape + (3,))
    stroke[Ii] = INK
    stroke[C & M] = CORRECT
    stroke[C & ~M] = WRONG
    stroke[~C & M] = MISSED
    tiles = {
        "global": [("P  prediction", Pimg), ("G  ground truth", Gimg), ("evaluated: all pixels", tint(ctx, whole, .22)[sl])],
        "layer": [("C  predicted strokes", img(C)), ("M  missing strokes (GT)", img(M)),
                  ("evaluated: all pixels", tint(white_canvas(S), whole, .22)[sl])],
        "regionB": [("P  prediction", Pimg), ("G  ground truth", Gimg), ("evaluated: around the gap", tint(ctx, B)[sl])],
        "regionA": [("P  prediction", Pimg), ("I  input", Iimg), ("evaluated: next to input strokes", tint(ctx, A)[sl])],
        "regionO": [("P  prediction", Pimg), ("G  ground truth", Gimg), ("evaluated: background", tint(ctx, O, .35)[sl])],
        "stroke": [("C  predicted strokes", img(C)), ("M  missing strokes (GT)", img(M)), ("TP / FP / FN", stroke[sl])],
    }
    return tiles, ok


def sample_values(uid, variant):
    with open(SRC / "per_sample" / f"{variant}_ours_best.csv") as f:
        r = next(x for x in csv.DictReader(f) if x["id"] == uid)
    v = {k: float(r[k]) for k in r if k not in ("id",)}
    tp, fp, fn = v["tp"], v["fp"], v["fn"]
    out = {}
    for key in ("global", "layer", "regionB", "regionA", "regionO"):
        out[key] = f"MSE {v[f'{key}_mse']:.4f}  SSIM {v[f'{key}_ssim']:.3f}  LPIPS {v[f'{key}_lpips']:.3f}"
    out["stroke"] = (f"Precision {tp / max(tp + fp, 1):.2f}  Recall {tp / max(tp + fn, 1):.2f}  "
                     f"F1 {2 * tp / max(2 * tp + fp + fn, 1):.2f}\n"
                     f"IoU {tp / max(tp + fp + fn, 1):.2f}  FP/GT {fp / max(tp + fn, 1):.2f}")
    return out


LEGEND = [(INK, "Ink"), (CORRECT, "TP (correct)"), (WRONG, "FP (wrongly added)"), (MISSED, "FN (missed)"),
          (REGION, "Evaluated pixels")]


def draw(tiles, vals, uid, out_base):
    n = len(ROWS)
    w = TEXT_W + 3 * TILE + 3 * GAP + 0.1
    h = TOP + n * (TILE + 0.22) + BOT
    fig = plt.figure(figsize=(w, h))
    for ri, (name, metrics, desc, key) in enumerate(ROWS):
        top = TOP + ri * (TILE + 0.22)
        tx = fig.add_axes([0.0, 1 - (top + TILE + 0.18) / h, TEXT_W / w, (TILE + 0.18) / h])
        tx.axis("off")
        tx.text(0.02, 0.98, name, fontsize=9, fontweight="bold", va="top", transform=tx.transAxes)
        tx.text(0.02, 0.86, metrics, fontsize=7.5, color="0.35", va="top", transform=tx.transAxes)
        tx.text(0.02, 0.76, textwrap.fill(desc, 54), fontsize=7, va="top", transform=tx.transAxes)
        tx.text(0.02, 0.02, "This sample:\n" + vals[key], fontsize=6.3, color="0.2",
                va="bottom", family="DejaVu Sans Mono", transform=tx.transAxes, linespacing=1.3)
        for ci, (cap, arr) in enumerate(tiles[key]):
            left = TEXT_W + ci * (TILE + GAP)
            ax = fig.add_axes([left / w, 1 - (top + 0.18 + TILE) / h, TILE / w, TILE / h])
            ax.imshow(arr, interpolation="lanczos")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color("0.75")
                s.set_linewidth(0.5)
            fig.text((left + TILE / 2) / w, 1 - (top + 0.09) / h, cap, ha="center", va="center", fontsize=6.8)
    fig.legend(handles=[Patch(color=c, label=s) for c, s in LEGEND], loc="lower center", ncol=5, frameon=False,
               fontsize=6.5, handlelength=1.0, columnspacing=1.0, bbox_to_anchor=(0.62, 0.0))
    fig.text(0.01, 1 - 0.14 / h, f"Metric definitions illustrated on one sample ({uid})", fontsize=9, va="center",
             fontweight="bold")
    for ext in ("png", "pdf"):
        fig.savefig(f"{out_base}.{ext}", dpi=300)
    plt.close(fig)
    return w, h


def write_pptx(tiles, vals, uid, out_path):
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
    from pptx.util import Inches, Pt

    n = len(ROWS)
    w = TEXT_W + 3 * TILE + 3 * GAP + 0.1
    h = TOP + n * (TILE + 0.22) + BOT
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(w), Inches(h)
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    def tb(x, y, bw, bh, text, size, bold=False, color=(0, 0, 0), align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
           font="Arial"):
        box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(bw), Inches(bh))
        tf = box.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.word_wrap = True
        tf.vertical_anchor = anchor
        for i, line in enumerate(text.split("\n")):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            r = p.add_run()
            r.text = line
            r.font.size, r.font.bold, r.font.name = Pt(size), bold, font
            r.font.color.rgb = RGBColor(*[int(c * 255) if isinstance(c, float) else c for c in color])

    tb(0.1, 0.05, w - 0.2, 0.3, f"Metric definitions illustrated on one sample ({uid})", 11, bold=True)
    for ri, (name, metrics, desc, key) in enumerate(ROWS):
        top = TOP + ri * (TILE + 0.22)
        tb(0.08, top, TEXT_W - 0.15, 0.2, name, 11, bold=True)
        tb(0.08, top + 0.22, TEXT_W - 0.15, 0.18, metrics, 9, color=(0.35, 0.35, 0.35))
        tb(0.08, top + 0.42, TEXT_W - 0.15, 0.7, desc, 8.5)
        tb(0.08, top + 1.0, TEXT_W - 0.15, 0.55, "This sample:\n" + vals[key], 7, color=(0.2, 0.2, 0.2))
        for ci, (cap, arr) in enumerate(tiles[key]):
            left = TEXT_W + ci * (TILE + GAP)
            tb(left, top, TILE, 0.18, cap, 8, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
            buf = io.BytesIO()
            Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).save(buf, format="PNG")
            pic = slide.shapes.add_picture(buf, Inches(left), Inches(top + 0.18), Inches(TILE), Inches(TILE))
            pic.line.color.rgb = RGBColor(190, 190, 190)
            pic.line.width = Pt(0.5)
    x, y = 0.1, h - BOT + 0.12
    for c, s in LEGEND:
        sq = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y + 0.03), Inches(0.12), Inches(0.12))
        sq.fill.solid()
        sq.fill.fore_color.rgb = RGBColor(*[int(v * 255) for v in c])
        sq.line.fill.background()
        tb(x + 0.17, y, 1.4, 0.18, s, 8)
        x += 0.35 + 0.07 * len(s)
    prs.save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="8CA0_RealSVG_g02_v12")
    ap.add_argument("--variant", choices=["raw", "relaxed"], default="relaxed")
    a = ap.parse_args()
    tiles, ok = build(a.sample, a.variant)
    assert ok, "该样本在所选口径下无有效补全，请换一个 --sample"
    vals = sample_values(a.sample, a.variant)
    OUT.mkdir(parents=True, exist_ok=True)
    base = OUT / "metric_explainer"
    draw(tiles, vals, a.sample, str(base))
    write_pptx(tiles, vals, a.sample, str(base) + ".pptx")
    print("saved", base)


if __name__ == "__main__":
    main()
