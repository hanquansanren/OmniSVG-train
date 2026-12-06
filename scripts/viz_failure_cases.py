#!/usr/bin/env python3
"""
失败案例可视化（PDF / PNG / PPTX），列 = 样本，行 = 阶段。

图 A  stage1_failure：一阶段描摹不好 → 二阶段无从补全
  1 Stage-1 input                 eval/stage1_old2new_v12/png
  2 Stage-1 tracing (actual)      一阶段模型实测描摹（S1_RUN/task1_img2svg_pp）；左下角 trace IoU（vs GT tracing）
  3 Stage-1 tracing (GT)          理想一阶段输出 svg2（= 二阶段 GT 输入）
  4 Stage 2 on actual tracing     以实测描摹为输入的二阶段补全结果，对照 GT 完整字：
                                  黑=输入中正确的墨迹 绿=正确补全 红=多余墨迹（继承自输入或补全新增） 蓝=缺失
  5 Stage 2 on ideal tracing      以理想一阶段输出为输入的二阶段补全结果（主实验），同上着色
  6 GT：绿=GT 缺失笔画（相对理想二阶段输入）
  行 4/5 左下角为整字墨迹 IoU（预测完整字 vs GT 完整字）。

图 B  stage2_failure：二阶段骨架预测错误 → 错误补全
  1 Stage-2 input（理想一阶段输出）
  2 Skeleton：GT 缺失笔画骨架（绿）vs 预测骨架（橙），叠在浅灰输入上；左下角 skeleton recall / precision
  3 Completion：黑=残存墨迹 绿=补对 红=多补 蓝=漏补；左下角 F1
  4 GT：绿=GT 缺失笔画
  列标题下注明失败类型（skeleton missed / skeleton off-target / contour overflow：骨架对但轮廓溢出）。
  GT 骨架用紫色，避免与“补对”的绿色混淆。

数据来源：
  二阶段结果均为 best_model、放宽判定（*_relaxed）；骨架来自对应 cot/*.json；
  实测描摹上的二阶段结果来自 eval/stage2_v12_from_s1step24000（dump_cot_skeleton.py --test_dir 生成）。
  骨架指标来自 scripts/skeleton_diagnosis.py。

用法: python scripts/viz_failure_cases.py [--a_samples ...] [--b_samples ...]
输出: figures/stage2_v12_final/failure/{stage1_failure,stage2_failure}.{png,pdf,pptx}
"""

import argparse
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "metrics"))
sys.path.insert(0, str(REPO / "scripts"))
from eval_svg_tasks import load_gt_image, load_png_on_canvas, render_svg_file_on_white  # noqa: E402
import eval_completion_finegrained as fg  # noqa: E402
import skeleton_diagnosis as sd  # noqa: E402
from viz_completion_compare import (CJK_FONT, CORRECT, INK, MISSED, PPT_CJK_FONT, PPT_LATIN_FONT, SKEL, WRONG,  # noqa: E402
                                    FAINT, colorize, crop_box, label_of)

S = 400
OUT = REPO / "figures" / "stage2_v12_final" / "failure"
STAGE1_DIR = REPO / "eval" / "stage1_old2new_v12"
S1_RUN = REPO / "eval_results" / "stage1_old2new_v12_omnisvg_4b_a6000_20261123_004036_step_24000" / "task1_img2svg_pp"
PIPE_TEST = REPO / "eval" / "stage2_v12_from_s1step24000"
OURS = fg.RUNS["ours_best"]
PIPE_RUN = REPO / "eval_results" / f"stage2_v12_from_s1step24000_{OURS.replace('stage2_v12_', '')}_relaxed"
IDEAL_RUN = REPO / "eval_results" / OURS          # completion_path(variant=relaxed) 会加 _relaxed
GT_SKEL = (0.50, 0.30, 0.75)

A_SAMPLES = ["5B98_RealSVG_g03_v16", "5E72_RealSVG_g07_v11", "4ED8_RealSVG_g02_v03", "592B_RealSVG_g04_v01"]
# 中等偏差的描摹（trace IoU 0.56–0.94），按 trace IoU 由低到高；--auto_a 改为自动挑选

B_SAMPLES = {"706B_RealSVG_g04_v15": "skeleton missed", "9ED1_RealSVG_g02_v19": "skeleton missed",
             "5149_RealSVG_g04_v06": "skeleton off-target", "4ED8_RealSVG_g04_v12": "skeleton off-target"}

LEFT_W, HEAD_H, LEGEND_H, GAP = 1.15, 0.66, 0.36, 0.04
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42})


def legend_layout(legend, n_c, tile_in):
    """图例放不下一行时分成两行；返回 (每行条数, 图例区高度)。"""
    w = LEFT_W + n_c * tile_in + (n_c - 1) * GAP
    need = sum(0.25 + 0.052 * len(s) for _, s in legend)
    if need <= w - 0.2:
        return len(legend), LEGEND_H
    return (len(legend) + 1) // 2, LEGEND_H + 0.2


# ---------------------------------------------------------------------------
# 公共
# ---------------------------------------------------------------------------

def ink_tile(mask):
    out = np.ones(mask.shape + (3,))
    out[mask] = INK
    return out


def diff_tile(pred, ref):
    """黑=两者都有  红=pred 多出  蓝=ref 有而 pred 没有。"""
    out = np.ones(pred.shape + (3,))
    out[pred & ref] = INK
    out[pred & ~ref] = WRONG
    out[~pred & ref] = MISSED
    return out


def completion_tile(base, pred, gt):
    """黑=输入中正确的墨迹  绿=补全中落在 GT 上的部分  红=任何不在 GT 上的墨迹（继承自输入或补全新增）  蓝=GT 上缺失。"""
    out = np.ones(pred.shape + (3,))
    add = pred & ~base
    out[base & gt] = INK
    out[add & gt] = CORRECT
    out[pred & ~gt] = WRONG
    out[gt & ~pred] = MISSED
    return out


def iou(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


def draw_polylines(base, groups, size):
    """base: HxWx3 [0,1]; groups: [(polylines, color, width_px@200)]；4× 超采样。"""
    ss = 4
    pil = Image.fromarray((base * 255).astype(np.uint8)).resize((size * ss, size * ss), Image.Resampling.NEAREST)
    dr = ImageDraw.Draw(pil)
    k = size * ss / 200.0
    for lines, color, wpx in groups:
        col = tuple(int(c * 255) for c in color)
        for pts in lines:
            xy = [(x * k, y * k) for x, y in pts]
            dr.line(xy, fill=col, width=int(wpx * k), joint="curve")
            r = wpx * k * 0.75
            for x, y in xy:
                dr.ellipse([x - r, y - r, x + r, y + r], fill=col)
    return np.asarray(pil.resize((size, size), Image.Resampling.LANCZOS), dtype=np.float64) / 255.0


def draw_grid(cols, row_labels, legend, out_base, tile_in, title=None):
    n_c, n_r = len(cols), len(row_labels)
    w = LEFT_W + n_c * tile_in + (n_c - 1) * GAP + 0.05
    ncol, leg_h = legend_layout(legend, n_c, tile_in)
    h = HEAD_H + n_r * tile_in + (n_r - 1) * GAP + leg_h
    fig = plt.figure(figsize=(w, h))
    cjk = font_manager.FontProperties(fname=CJK_FONT, size=11)
    for ri, lab in enumerate(row_labels):
        top = HEAD_H + ri * (tile_in + GAP)
        fig.text((LEFT_W - 0.08) / w, 1 - (top + tile_in / 2) / h, lab, ha="right", va="center", fontsize=8,
                 linespacing=1.2)
        for ci, c in enumerate(cols):
            left = LEFT_W + ci * (tile_in + GAP)
            ax = fig.add_axes([left / w, 1 - (top + tile_in) / h, tile_in / w, tile_in / h])
            ax.imshow(c["tiles"][ri], interpolation="lanczos")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("0.8")
                sp.set_linewidth(0.4)
            if ri in c["corner"]:
                ax.text(0.03, 0.03, c["corner"][ri], transform=ax.transAxes, ha="left", va="bottom", fontsize=5.5,
                        color="0.25", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="0.75", lw=0.3, alpha=0.9))
    for ci, c in enumerate(cols):
        ch, uid = label_of(c["id"])
        cx = (LEFT_W + ci * (tile_in + GAP) + tile_in / 2) / w
        fig.text(cx, 1 - 0.15 / h, ch, ha="center", va="center", fontproperties=cjk)
        fig.text(cx, 1 - 0.37 / h, uid, ha="center", va="center", fontsize=6.5)
        if c.get("tag"):
            fig.text(cx, 1 - 0.54 / h, c["tag"], ha="center", va="center", fontsize=6.5, style="italic", color="0.3")
    fig.legend(handles=[Patch(color=col, label=s) for col, s in legend], loc="lower center", ncol=ncol,
               frameon=False, fontsize=6.5, handlelength=1.1, columnspacing=1.2, bbox_to_anchor=(0.5, 0.0))
    for ext in ("png", "pdf"):
        fig.savefig(f"{out_base}.{ext}", dpi=300)
    plt.close(fig)


def write_pptx(cols, row_labels, legend, out_path, tile_in):
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
    from pptx.util import Inches, Pt

    n_c, n_r = len(cols), len(row_labels)
    w = LEFT_W + n_c * tile_in + (n_c - 1) * GAP + 0.05
    ncol, leg_h = legend_layout(legend, n_c, tile_in)
    h = HEAD_H + n_r * tile_in + (n_r - 1) * GAP + leg_h
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(w), Inches(h)
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    def rgb(c):
        return RGBColor(*(int(round(v * 255)) for v in c))

    def textbox(x, y, bw, bh, text, size, align=PP_ALIGN.CENTER, font=PPT_LATIN_FONT, color=(0, 0, 0), italic=False,
                fill=False):
        tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(bw), Inches(bh))
        if fill:
            tb.fill.solid()
            tb.fill.fore_color.rgb = RGBColor(255, 255, 255)
        tf = tb.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.word_wrap = True
        for li, line in enumerate(text.split("\n")):
            p = tf.paragraphs[0] if li == 0 else tf.add_paragraph()
            p.alignment = align
            run = p.add_run()
            run.text = line
            run.font.size, run.font.name, run.font.italic = Pt(size), font, italic
            run.font.color.rgb = rgb(color)
            rpr = run._r.get_or_add_rPr()
            rpr.append(rpr.makeelement("{http://schemas.openxmlformats.org/drawingml/2006/main}ea", {"typeface": font}))

    for ri, lab in enumerate(row_labels):
        textbox(0.02, HEAD_H + ri * (tile_in + GAP), LEFT_W - 0.1, tile_in, lab, 9, align=PP_ALIGN.RIGHT)
    for ci, c in enumerate(cols):
        left = LEFT_W + ci * (tile_in + GAP)
        ch, uid = label_of(c["id"])
        textbox(left, 0.02, tile_in, 0.26, ch, 14, font=PPT_CJK_FONT)
        textbox(left, 0.28, tile_in, 0.18, uid, 7)
        if c.get("tag"):
            textbox(left, 0.46, tile_in, 0.16, c["tag"], 7, color=(0.3, 0.3, 0.3), italic=True)
        for ri in range(n_r):
            top = HEAD_H + ri * (tile_in + GAP)
            buf = io.BytesIO()
            Image.fromarray((np.clip(c["tiles"][ri], 0, 1) * 255).astype(np.uint8)).save(buf, format="PNG")
            pic = slide.shapes.add_picture(buf, Inches(left), Inches(top), Inches(tile_in), Inches(tile_in))
            pic.line.color.rgb = RGBColor(204, 204, 204)
            pic.line.width = Pt(0.5)
            if ri in c["corner"]:
                txt = c["corner"][ri]
                nl = txt.count("\n") + 1
                bw = 0.045 * max(len(t) for t in txt.split("\n")) + 0.04
                textbox(left + 0.03, top + tile_in - 0.04 - 0.12 * nl, bw, 0.12 * nl, txt, 6, align=PP_ALIGN.LEFT,
                        color=(0.25, 0.25, 0.25), fill=True)
    x, y = 0.15, h - leg_h + 0.08
    for i, (col, s) in enumerate(legend):
        if i and i % ncol == 0:
            x, y = 0.15, y + 0.2
        sq = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y + 0.03), Inches(0.12), Inches(0.12))
        sq.fill.solid()
        sq.fill.fore_color.rgb = rgb(col)
        sq.line.fill.background()
        iw = 0.25 + 0.052 * len(s)
        textbox(x + 0.16, y, iw - 0.16, 0.17, s, 7, align=PP_ALIGN.LEFT)
        x += iw
    prs.save(out_path)


# ---------------------------------------------------------------------------
# 图 A：一阶段描摹失败
# ---------------------------------------------------------------------------

def stage1_stats():
    """每个样本：描摹 vs 理想一阶段输出的墨迹 IoU、两种二阶段结果的整字 IoU（200px）。"""
    rows = {}
    for uid in fg.read_ids(str(fg.TEST_DIR)):
        ideal = fg.ink(render_svg_file_on_white(str(STAGE1_DIR / "svg2" / f"{uid}.svg"), 200))
        trace = fg.ink(render_svg_file_on_white(str(S1_RUN / f"{uid}_candidate_1.svg"), 200))
        G = fg.ink(load_gt_image("complete", str(fg.TEST_DIR), uid, 200))
        I_pipe = load_png_on_canvas(str(PIPE_TEST / "png" / f"{uid}.png"), 200)
        P_pipe, ok_p = fg.predict(I_pipe, fg.completion_path(PIPE_RUN, uid, "raw"), 200)
        I_ideal = load_png_on_canvas(str(fg.TEST_DIR / "png" / f"{uid}.png"), 200)
        P_ideal, ok_i = fg.predict(I_ideal, fg.completion_path(IDEAL_RUN, uid, "relaxed"), 200)
        rows[uid] = {"trace_iou": iou(trace, ideal), "lost": (ideal & ~trace).sum() / max(ideal.sum(), 1),
                     "spurious": (trace & ~ideal).sum() / max(ideal.sum(), 1),
                     "pipe_iou": iou(fg.ink(P_pipe), G), "ideal_iou": iou(fg.ink(P_ideal), G),
                     "ok_pipe": ok_p, "ok_ideal": ok_i}
    return rows


def build_stage1_col(uid, st):
    stage1 = load_png_on_canvas(str(STAGE1_DIR / "png" / f"{uid}.png"), S)
    ideal = fg.ink(render_svg_file_on_white(str(STAGE1_DIR / "svg2" / f"{uid}.svg"), S))
    trace = fg.ink(render_svg_file_on_white(str(S1_RUN / f"{uid}_candidate_1.svg"), S))
    G = fg.ink(load_gt_image("complete", str(fg.TEST_DIR), uid, S))
    I_pipe = load_png_on_canvas(str(PIPE_TEST / "png" / f"{uid}.png"), S)
    P_pipe, ok_p = fg.predict(I_pipe, fg.completion_path(PIPE_RUN, uid, "raw"), S)
    I_ideal = load_png_on_canvas(str(fg.TEST_DIR / "png" / f"{uid}.png"), S)
    P_ideal, ok_i = fg.predict(I_ideal, fg.completion_path(IDEAL_RUN, uid, "relaxed"), S)
    Pp, Pi = fg.ink(P_pipe), fg.ink(P_ideal)
    box = crop_box([ideal | trace | G | Pp | Pi], S)
    sl = (slice(box[0], box[1]), slice(box[2], box[3]))
    tiles = [stage1[sl], ink_tile(trace)[sl], ink_tile(ideal)[sl], completion_tile(fg.ink(I_pipe), Pp, G)[sl],
             completion_tile(fg.ink(I_ideal), Pi, G)[sl],
             colorize(fg.ink(I_ideal), G & ~fg.ink(I_ideal))[sl]]
    corner = {1: f"IoU {st['trace_iou']:.2f}",
              3: f"IoU {st['pipe_iou']:.2f}" + ("" if ok_p else "\nno valid output"),
              4: f"IoU {st['ideal_iou']:.2f}" + ("" if ok_i else "\nno valid output")}
    return {"id": uid, "tiles": tiles, "corner": corner}


def auto_stage1(stats, n):
    """描摹差（trace IoU 低）且理想输入下二阶段做得好（ideal IoU 高）的样本，字各不相同。"""
    cand = sorted(stats, key=lambda u: (stats[u]["ideal_iou"] - stats[u]["pipe_iou"]) * (1 - stats[u]["trace_iou"]),
                  reverse=True)
    out, used = [], set()
    for u in cand:
        if u[:4] in used or not stats[u]["ok_ideal"]:
            continue
        out.append(u)
        used.add(u[:4])
        if len(out) == n:
            break
    return out


# ---------------------------------------------------------------------------
# 图 B：二阶段骨架失败
# ---------------------------------------------------------------------------

def build_stage2_col(uid, tag, diag):
    I = load_png_on_canvas(str(fg.TEST_DIR / "png" / f"{uid}.png"), S)
    G = load_gt_image("complete", str(fg.TEST_DIR), uid, S)
    Ii = fg.ink(I)
    M = fg.ink(G) & ~Ii
    P, ok = fg.predict(I, fg.completion_path(IDEAL_RUN, uid, "relaxed"), S)
    C = fg.ink(P) & ~Ii
    box = crop_box([Ii | M | C], S)
    sl = (slice(box[0], box[1]), slice(box[2], box[3]))
    base = np.ones(Ii.shape + (3,))
    base[Ii] = FAINT
    skel = draw_polylines(base, [(sd.gt_skeleton(uid), GT_SKEL, 3.0), (sd.pred_skeleton(uid, "relaxed"), SKEL, 2.2)], S)
    d = diag[uid]
    sr = "--" if d["skel_recall"] in ("", None) else f"{float(d['skel_recall']):.2f}"
    sp = "--" if d["skel_precision"] in ("", None) else f"{float(d['skel_precision']):.2f}"
    tp, fp, fn = (C & M).sum(), (C & ~M).sum(), (M & ~C).sum()
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    corner = {1: f"skel. R {sr}  P {sp}", 2: f"F1 {f1:.2f}" + ("" if ok else "\nno valid output")}
    tiles = [ink_tile(Ii)[sl], skel[sl], colorize(Ii, C, M)[sl], colorize(Ii, M)[sl]]
    return {"id": uid, "tag": tag, "tiles": tiles, "corner": corner}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a_samples", nargs="*", default=None)
    ap.add_argument("--n_a", type=int, default=6)
    ap.add_argument("--b_samples", nargs="*", default=None, help="格式 id:tag，tag 为 missed / off-target")
    ap.add_argument("--tile_inch", type=float, default=1.0)
    ap.add_argument("--rank_a", action="store_true", help="打印图 A 候选排序表后退出")
    ap.add_argument("--auto_a", action="store_true")
    ap.add_argument("--a_name", default="stage1_failure", help="图 A 输出文件名（候选图用别的名字，不覆盖正式图）")
    ap.add_argument("--skip_b", action="store_true")
    ap.add_argument("--skip_a", action="store_true", help="只画图 B")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.skip_a:
        a_ids, stats = figure_a(a)
        if a_ids is None:
            return
    if not a.skip_b:
        figure_b(a, a_ids if not a.skip_a else [], stats if not a.skip_a else {})
    print("saved to", OUT)


def figure_a(a):
    stats = stage1_stats()
    with open(OUT / "stage1_failure_stats.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "trace_iou", "lost", "spurious", "pipe_iou", "ideal_iou", "ok_pipe", "ok_ideal"])
        for u, s in stats.items():
            w.writerow([u, f"{s['trace_iou']:.3f}", f"{s['lost']:.3f}", f"{s['spurious']:.3f}", f"{s['pipe_iou']:.3f}",
                        f"{s['ideal_iou']:.3f}", int(s["ok_pipe"]), int(s["ok_ideal"])])
    if a.rank_a:
        for u in sorted(stats, key=lambda u: stats[u]["trace_iou"]):
            s = stats[u]
            print(f"{u}  trace_iou={s['trace_iou']:.2f} lost={s['lost']:.2f} spur={s['spurious']:.2f}  "
                  f"pipe={s['pipe_iou']:.2f} ideal={s['ideal_iou']:.2f}")
        return None, stats
    a_ids = a.a_samples or (auto_stage1(stats, a.n_a) if a.auto_a else A_SAMPLES)
    cols = [build_stage1_col(u, stats[u]) for u in a_ids]
    rows_a = ["Stage-1 input", "Stage-1 tracing\n(actual)", "Stage-1 tracing\n(GT)",
              "Stage 2 on\nactual tracing", "Stage 2 on\nGT tracing", "GT"]
    legend_a = [(INK, "Correct ink"), (CORRECT, "Correct completion / GT missing strokes"), (WRONG, "Wrongly added"),
                (MISSED, "Missed")]
    draw_grid(cols, rows_a, legend_a, str(OUT / a.a_name), a.tile_inch)
    write_pptx(cols, rows_a, legend_a, str(OUT / f"{a.a_name}.pptx"), a.tile_inch)
    return a_ids, stats


def figure_b(a, a_ids, stats):
    diag = {r["id"]: r for r in csv.DictReader(open(OUT / "skeleton_diagnosis.csv"))}
    if a.b_samples:
        b = {}
        for s in a.b_samples:
            uid, _, tag = s.partition(":")
            b[uid] = f"skeleton {tag}" if tag else ""
    else:
        b = B_SAMPLES
    cols = [build_stage2_col(u, t, diag) for u, t in b.items()]
    rows_b = ["Stage-2 input", "Skeleton:\nGT vs. predicted", "Completion", "GT"]
    legend_b = [(INK, "Remaining ink"), (GT_SKEL, "GT skeleton"), (SKEL, "Predicted skeleton"),
                (CORRECT, "Correct completion / GT missing strokes"), (WRONG, "Wrongly added"), (MISSED, "Missed")]
    draw_grid(cols, rows_b, legend_b, str(OUT / "stage2_failure"), a.tile_inch)
    write_pptx(cols, rows_b, legend_b, str(OUT / "stage2_failure.pptx"), a.tile_inch)
    with open(OUT / "selection.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["figure", "id", "note"])
        for u in a_ids:
            s = stats[u]
            w.writerow(["stage1_failure", u, f"trace_iou={s['trace_iou']:.2f} pipe_iou={s['pipe_iou']:.2f} "
                                             f"ideal_iou={s['ideal_iou']:.2f}"])
        for u, t in b.items():
            w.writerow(["stage2_failure", u, f"{t}; skel_R={diag[u]['skel_recall']} skel_P={diag[u]['skel_precision']}"])


if __name__ == "__main__":
    main()
