#!/usr/bin/env python3
"""
stage2_v12 定性对比图（PDF / PNG / PPTX），列 = 样本（每页 8 个），行 = 6 个阶段:

  1 Stage-1 input        eval/stage1_old2new_v12/png          第一阶段输入（带噪声的 old2new 图）
  2 Stage-1 output       eval/stage1_old2new_v12/svg2 渲染     假设一阶段已得到较好结果 = 第二阶段输入（残缺 SVG）
  3 Predicted skeleton   模型 CoT 预测的骨架折线（橙色）叠在残缺输入（浅灰）上
  4 Few-shot adaptation  第二阶段（小样本自适应, best_model）补全：黑=残存墨迹  绿=补对(预测∩GT补全)  红=多补(wrongly added)  蓝=漏补(missing)
  5 GT                   黑=残存墨迹  绿=GT 补全（缺失笔画）
  6 Zero-shot            未经 stage-2 训练的 step_330000，着色规则同第 4 列

着色所用的预测/GT 图像与 scripts/eval_completion_finegrained.py 相同（残缺输入 PNG 叠加补全 SVG；生成失败视为不补全），
仅为清晰把渲染分辨率放大到 VIS_SIZE；区域裁剪到字形外接框，同一行各列用同一裁剪框。
骨架来自 scripts/dump_cot_skeleton.py 的输出（eval_results/<ours>_skel/task2_complete/cot/*.json）。

样本选择 --select auto：按 ours 的像素 F1 取 “提升最大”(top) / “中位数附近”(median) 各若干（字各不相同），
再加 1 个生成失败样本和 1 个已生成但 F1 最低的样本（“提升最大”只在两个模型都有输出的样本里挑），作为失败案例（选择理由写入 selection.csv，--samples 可自行指定）。

输出（--out_dir）: qualitative_main.{pdf,png}, qualitative_all80.pdf（全部样本附录）, qualitative.pptx, selection.csv
"""

import argparse
import csv
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "metrics"))
sys.path.insert(0, str(REPO / "scripts"))
from eval_svg_tasks import load_gt_image, load_png_on_canvas, render_svg_file_on_white  # noqa: E402
import eval_completion_finegrained as fg  # noqa: E402

TEST_DIR = fg.TEST_DIR
STAGE1_DIR = REPO / "eval" / "stage1_old2new_v12"
OURS_DIR = REPO / "eval_results" / fg.RUNS["ours_best"]
BASE_DIR = REPO / "eval_results" / fg.RUNS["step_330000"]
SKEL_DIR = REPO / "eval_results" / (fg.RUNS["ours_best"] + "_skel") / "task2_complete" / "cot"
VIS_SIZE = 400
CJK_FONT = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"
PPT_CJK_FONT = "SimSun"
PPT_LATIN_FONT = "Arial"

INK = (0.10, 0.10, 0.10)
CORRECT = (0.17, 0.63, 0.17)
WRONG = (0.84, 0.15, 0.16)
MISSED = (0.25, 0.50, 0.92)
SKEL = (0.95, 0.45, 0.05)
FAINT = (0.80, 0.80, 0.80)
HEADERS = ["Stage-1 input", "Stage-1 output\n(stage-2 input)", "Predicted\nskeleton", "Few-shot\nadaptation", "GT",
           "Zero-shot"]
LEGEND = [(INK, "Remaining ink"), (CORRECT, "Correct completion / GT missing strokes"),
          (WRONG, "Wrongly added"), (MISSED, "Missed"), (SKEL, "Predicted skeleton")]

LEFT_W, HEAD_H, LEGEND_H, GAP = 1.05, 0.52, 0.34, 0.04

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42})


# ---------------------------------------------------------------------------
# 单行数据
# ---------------------------------------------------------------------------

def colorize(base_ink, add, gt_add=None):
    out = np.ones(base_ink.shape + (3,))
    out[base_ink] = INK
    if gt_add is None:
        out[add] = CORRECT
        return out
    out[add & gt_add] = CORRECT
    out[add & ~gt_add] = WRONG
    out[~add & gt_add] = MISSED
    return out


def crop_box(masks, size, margin=0.10, min_frac=0.55):
    m = np.any(masks, axis=0)
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return 0, size, 0, size
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    half = max(ys.max() - ys.min(), xs.max() - xs.min()) / 2 + margin * size
    half = min(max(half, min_frac * size / 2), size / 2)
    y0 = int(np.clip(cy - half, 0, size - 2 * half))
    x0 = int(np.clip(cx - half, 0, size - 2 * half))
    return y0, int(y0 + 2 * half), x0, int(x0 + 2 * half)


def parse_polylines(svg_str):
    """从骨架 SVG 取出折线（200×200 坐标）；跳过 token 化产生的 (0,0) 占位 M。"""
    lines = []
    for d in re.findall(r'\sd="([^"]*)"', svg_str or ""):
        for seg in re.split(r"(?=M)", d):
            nums = [float(v) for v in re.findall(r"-?\d+\.?\d*", seg)]
            pts = list(zip(nums[0::2], nums[1::2]))
            if len(pts) >= 2 and not all(p == (0.0, 0.0) for p in pts):
                pts = [p for p in pts if p != (0.0, 0.0)] if pts[0] == (0.0, 0.0) else pts
                if len(pts) >= 2:
                    lines.append(pts)
    return lines


def skeleton_tile(uid, ink_mask, size, box):
    """浅灰残缺输入 + 橙色骨架折线（4× 超采样抗锯齿）。"""
    img = np.ones(ink_mask.shape + (3,))
    img[ink_mask] = FAINT
    f = SKEL_DIR / f"{uid}.json"
    if not f.exists():
        return img[box[0]:box[1], box[2]:box[3]], None
    rec = json.loads(f.read_text())
    ss = 4
    pil = Image.fromarray((img * 255).astype(np.uint8)).resize((size * ss, size * ss), Image.Resampling.NEAREST)
    dr = ImageDraw.Draw(pil)
    col = tuple(int(c * 255) for c in SKEL)
    k = size * ss / 200.0
    for svg in rec["skeleton_svgs"]:
        for pts in parse_polylines(svg):
            xy = [(x * k, y * k) for x, y in pts]
            dr.line(xy, fill=col, width=int(3.0 * ss * size / 200), joint="curve")
            for x, y in xy:
                r = 2.2 * ss * size / 200
                dr.ellipse([x - r, y - r, x + r, y + r], fill=col)
    pil = pil.resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(pil, dtype=np.float64)[box[0]:box[1], box[2]:box[3]] / 255.0, rec["status"]


def prf(c, m):
    tp, fp, fn = (c & m).sum(), (c & ~m).sum(), (m & ~c).sum()
    return 2 * tp / max(2 * tp + fp + fn, 1), tp / max(tp + fp, 1), tp / max(tp + fn, 1)


def build_row(uid):
    S = VIS_SIZE
    I = load_png_on_canvas(str(TEST_DIR / "png" / f"{uid}.png"), S)
    G = load_gt_image("complete", str(TEST_DIR), uid, S)
    Ii = fg.ink(I)
    M = fg.ink(G) & ~Ii
    P1, ok1 = fg.predict(I, fg.completion_path(OURS_DIR, uid, ARGS.variant), S)
    P0, ok0 = fg.predict(I, fg.completion_path(BASE_DIR, uid, ARGS.variant), S)
    C1, C0 = fg.ink(P1) & ~Ii, fg.ink(P0) & ~Ii
    box = crop_box([Ii | M | C1 | C0], S)
    sl = (slice(box[0], box[1]), slice(box[2], box[3]))
    stage1 = load_png_on_canvas(str(STAGE1_DIR / "png" / f"{uid}.png"), S)
    out_svg = render_svg_file_on_white(str(STAGE1_DIR / "svg2" / f"{uid}.svg"), S)
    skel, skel_status = skeleton_tile(uid, Ii, S, box)
    f1_o, p_o, r_o = prf(C1, M)
    f1_b, p_b, r_b = prf(C0, M)
    return {
        "id": uid,
        "tiles": [stage1[sl], out_svg[sl], skel, colorize(Ii, C1, M)[sl], colorize(Ii, M)[sl], colorize(Ii, C0, M)[sl]],
        "tags": {3: None if ok1 else "no valid output", 5: None if ok0 else "no valid output"},
        "f1": {3: f1_o, 5: f1_b},
        "ok": {"ours": ok1, "base": ok0}, "skel_status": skel_status,
    }


# ---------------------------------------------------------------------------
# 选样本
# ---------------------------------------------------------------------------

def load_f1():
    variant = ARGS.variant
    d = {}
    for name in ("ours_best", "step_330000"):
        with open(Path(ARGS.out_dir_metrics) / "per_sample" / f"{variant}_{name}.csv") as f:
            for r in csv.DictReader(f):
                tp, fp, fn = int(r["tp"]), int(r["fp"]), int(r["fn"])
                d.setdefault(r["id"], {})[name] = {"f1": 2 * tp / max(2 * tp + fp + fn, 1), "ok": int(r["ok"])}
    return d


def auto_select(n_top, n_med):
    d = load_f1()
    ids = sorted(d)
    ok = [i for i in ids if d[i]["ours_best"]["ok"]]
    chosen, used = [], set()

    def take(cands, k, reason):
        got = 0
        for i in cands:
            if i in {c[0] for c in chosen} or i[:4] in used:
                continue
            chosen.append((i, reason))
            used.add(i[:4])
            got += 1
            if got == k:
                break

    both = [i for i in ok if d[i]["step_330000"]["ok"]]     # 基线也生成成功，避免把“基线无输出”算成提升
    gain = sorted(both, key=lambda i: d[i]["ours_best"]["f1"] - d[i]["step_330000"]["f1"], reverse=True)
    take(gain, n_top, "top F1 gain over zero-shot")
    med = float(np.median([d[i]["ours_best"]["f1"] for i in ok]))
    take(sorted(ok, key=lambda i: abs(d[i]["ours_best"]["f1"] - med)), n_med, f"typical (F1 near median {med:.2f})")
    failed = [i for i in ids if not d[i]["ours_best"]["ok"]]
    used2 = set(used)
    used.clear()
    take(failed, 1, "failure: no valid generation")
    take(sorted(ok, key=lambda i: d[i]["ours_best"]["f1"]), 1, "failure: lowest F1 among valid")
    used.update(used2)
    return chosen


# ---------------------------------------------------------------------------
# 绘图
# ---------------------------------------------------------------------------

def label_of(uid):
    """(字, 短 ID)：字形 + "4ED8 g01_v18"（完整 ID 见 selection.csv / 文件名）。"""
    m = re.match(r"([0-9A-F]{4})_RealSVG_(g\d+_v\d+)", uid)
    return chr(int(uid[:4], 16)), (f"{m.group(1)} {m.group(2)}" if m else uid)


def f1_text(row, k):
    return "no valid output\nF1 0.00" if row["tags"][k] else f"F1 {row['f1'][k]:.2f}"


def page_size(n_cols, tile_in):
    """转置版式：行 = 6 个阶段，列 = 样本。"""
    w = LEFT_W + n_cols * tile_in + (n_cols - 1) * GAP + 0.05
    h = HEAD_H + 6 * tile_in + 5 * GAP + LEGEND_H
    return w, h


def draw_page(rows, tile_in, pdf=None, png=None):
    n_c = len(rows)
    w, h = page_size(n_c, tile_in)
    fig = plt.figure(figsize=(w, h))
    cjk = font_manager.FontProperties(fname=CJK_FONT, size=11)
    for ri in range(6):                      # 行 = 阶段
        top = HEAD_H + ri * (tile_in + GAP)
        fig.text((LEFT_W - 0.08) / w, 1 - (top + tile_in / 2) / h, HEADERS[ri], ha="right", va="center", fontsize=8,
                 linespacing=1.2)
        for ci, row in enumerate(rows):      # 列 = 样本
            left = LEFT_W + ci * (tile_in + GAP)
            ax = fig.add_axes([left / w, 1 - (top + tile_in) / h, tile_in / w, tile_in / h])
            ax.imshow(row["tiles"][ri], interpolation="lanczos")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("0.8")
                sp.set_linewidth(0.4)
            if ri in row["f1"]:
                ax.text(0.03, 0.03, f1_text(row, ri), transform=ax.transAxes, ha="left", va="bottom", fontsize=5.5,
                        color="0.25", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="0.75", lw=0.3, alpha=0.9))
    for ci, row in enumerate(rows):
        ch, uid = label_of(row["id"])
        cx = (LEFT_W + ci * (tile_in + GAP) + tile_in / 2) / w
        fig.text(cx, 1 - 0.16 / h, ch, ha="center", va="center", fontproperties=cjk)
        fig.text(cx, 1 - 0.40 / h, uid, ha="center", va="center", fontsize=6.5)
    fig.legend(handles=[Patch(color=c, label=s) for c, s in LEGEND], loc="lower center", ncol=5, frameon=False,
               fontsize=6.5, handlelength=1.1, columnspacing=1.2, bbox_to_anchor=(0.5, 0.0))
    if pdf is not None:
        pdf.savefig(fig, dpi=300)
    if png is not None:
        fig.savefig(png, dpi=300)
    plt.close(fig)
    return w, h


def write_pptx(pages, tile_in, out_path):
    """每页一张图（行 = 阶段，列 = 样本）：每格单独的图片，行/列标签、F1、图例均为可编辑文本框。"""
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
    from pptx.util import Inches, Pt

    n_c = max(len(p) for p in pages)
    w, h = page_size(n_c, tile_in)
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(w), Inches(h)

    def rgb(c):
        return RGBColor(*(int(round(v * 255)) for v in c))

    def textbox(slide, x, y, bw, bh, text, size, align=PP_ALIGN.CENTER, font=PPT_LATIN_FONT, color=(0, 0, 0)):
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

    for rows in pages:
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        for ri in range(6):
            top = HEAD_H + ri * (tile_in + GAP)
            textbox(slide, 0.02, top, LEFT_W - 0.1, tile_in, HEADERS[ri], 9, align=PP_ALIGN.RIGHT)
        for ci, row in enumerate(rows):
            left = LEFT_W + ci * (tile_in + GAP)
            ch, uid = label_of(row["id"])
            textbox(slide, left, 0.02, tile_in, 0.28, ch, 14, font=PPT_CJK_FONT)
            textbox(slide, left, 0.30, tile_in, 0.2, uid, 7)
            for ri in range(6):
                top = HEAD_H + ri * (tile_in + GAP)
                buf = io.BytesIO()
                Image.fromarray((np.clip(row["tiles"][ri], 0, 1) * 255).astype(np.uint8)).save(buf, format="PNG")
                pic = slide.shapes.add_picture(buf, Inches(left), Inches(top), Inches(tile_in), Inches(tile_in))
                pic.line.color.rgb = RGBColor(204, 204, 204)
                pic.line.width = Pt(0.5)
                if ri in row["f1"]:
                    txt = f1_text(row, ri).replace("\n", " ")
                    textbox(slide, left + 0.03, top + tile_in - 0.17, 0.95 if row["tags"][ri] else 0.5, 0.14, txt, 6,
                            align=PP_ALIGN.LEFT, color=(0.25, 0.25, 0.25))
        x = 0.15
        y = h - LEGEND_H + 0.06
        for c, s in LEGEND:
            sq = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y + 0.03), Inches(0.12), Inches(0.12))
            sq.fill.solid()
            sq.fill.fore_color.rgb = rgb(c)
            sq.line.fill.background()
            iw = 0.25 + 0.052 * len(s)
            textbox(slide, x + 0.16, y, iw - 0.16, 0.17, s, 7, align=PP_ALIGN.LEFT)
            x += iw
    prs.save(out_path)


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=str(REPO / "figures" / "stage2_v12_finegrained"))
    ap.add_argument("--out_dir_metrics", default=None)
    ap.add_argument("--variant", choices=["raw", "pp", "relaxed"], default="raw",
                    help="补全来源，同 eval_completion_finegrained.py；raw = 原评测结果（含“空图”误判导致的无输出）")
    ap.add_argument("--samples", nargs="*", default=None)
    ap.add_argument("--replace_tail", nargs="*", default=None,
                    help="用给定样本替换自动选出的最后 N 行（手动指定，理由记为 manual）")
    ap.add_argument("--n_top", type=int, default=3)
    ap.add_argument("--n_med", type=int, default=3)
    ap.add_argument("--tile_inch", type=float, default=1.0)
    ap.add_argument("--flat", action="store_true", help="直接写入 --out_dir（不按 variant 建子目录）")
    ap.add_argument("--skip_all", action="store_true", help="不生成 80 样本附录")
    ARGS = ap.parse_args()
    ARGS.out_dir_metrics = ARGS.out_dir_metrics or ARGS.out_dir
    out = Path(ARGS.out_dir) / ("" if ARGS.variant == "raw" or ARGS.flat else f"viz_{ARGS.variant}")
    out.mkdir(parents=True, exist_ok=True)

    if ARGS.samples:
        chosen = [(s, "manual") for s in ARGS.samples]
    else:
        chosen = auto_select(ARGS.n_top, ARGS.n_med)
        if ARGS.replace_tail:
            n = len(ARGS.replace_tail)
            chosen = chosen[:-n] + [(i, "manual (replaces auto-selected failure case)") for i in ARGS.replace_tail]
    with open(out / "selection.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "reason"])
        w.writerows(chosen)
    print("selected:", *chosen, sep="\n  ")

    rows = [build_row(i) for i, _ in chosen]
    t = ARGS.tile_inch
    with PdfPages(out / "qualitative_main.pdf") as pdf:
        draw_page(rows, t, pdf=pdf, png=out / "qualitative_main.png")

    pages = [rows]
    if not ARGS.skip_all:
        ids = fg.read_ids(str(TEST_DIR))
        all_rows = [build_row(i) for i in ids]
        per = 8
        all_pages = [all_rows[i:i + per] for i in range(0, len(all_rows), per)]
        with PdfPages(out / "qualitative_all80.pdf") as pdf:
            for pg in all_pages:
                draw_page(pg, t, pdf=pdf)
        pages += all_pages
    write_pptx(pages, t, out / "qualitative.pptx")
    print("saved to", out)


if __name__ == "__main__":
    main()
