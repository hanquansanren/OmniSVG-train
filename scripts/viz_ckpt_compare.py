"""Side-by-side img2svg results of several checkpoints on several test sets.

For every test set: a grid (rows = input, GT, one row per model; columns = samples spread from easy to hard
by the mean LPIPS over models) plus a metric table over all sets. Also draws the V6-vs-V12 input comparison
for the characters shared by eval_task1_2 and stage1_o2n_fzcao_v12val.

  python scripts/viz_ckpt_compare.py [--out_dir figures/cmp_s15k_vs_v12] [--n 8]
"""
import argparse
import csv
import io
import json
import os

import cairosvg
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from PIL import Image  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CJK_FONT = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"
TRUNC_TOKENS = 2040

# (label, eval_results tag prefix, test dir)
SETS = [
    ("V6 FZCao val (eval_task1_2)", "gpt6cmp_task1_2", "eval/eval_task1_2"),
    ("V12 FZCao val", "fzcao_v12val", "eval/stage1_o2n_fzcao_v12val"),
    ("V12 RealSVG (stage1_old2new_v12)", "stage1_old2new_v12", "eval/stage1_old2new_v12"),
    ("real31", "real31", "eval/real31"),
]
# (label, weight tag as produced by eval_run.sh)
MODELS = [
    ("step_15000 (V6)", "svg_step_15000"),
    ("V12 step_14000", "omnisvg_4b_a6000_20261123_004036_step_14000"),
    ("V12 step_24000", "omnisvg_4b_a6000_20261123_004036_step_24000"),
]


def result_dir(set_tag, weight_tag):
    path = os.path.join(REPO, "eval_results", f"{set_tag}_{weight_tag}", "task1_img2svg_pp")
    # older runs (e.g. gpt6cmp_task1_2_step_15000) were tagged without the "svg_" parent-dir prefix
    legacy = os.path.join(REPO, "eval_results", f"{set_tag}_{weight_tag.removeprefix('svg_')}", "task1_img2svg_pp")
    return path if os.path.isdir(path) or not os.path.isdir(legacy) else legacy


def load_per_sample(set_tag, weight_tag):
    path = os.path.join(result_dir(set_tag, weight_tag), "metrics_cand1", "img2svg_per_sample.csv")
    if not os.path.isfile(path):
        return None
    return {r["id"]: r for r in csv.DictReader(open(path))}


def load_summary(set_tag, weight_tag):
    path = os.path.join(result_dir(set_tag, weight_tag), "metrics_cand1", "img2svg_summary.json")
    return json.load(open(path)) if os.path.isfile(path) else None


def render_svg(path, size=200):
    try:
        png = cairosvg.svg2png(url=path, output_width=size, output_height=size, background_color="white")
        return np.asarray(Image.open(io.BytesIO(png)).convert("L"))
    except Exception:
        return None


def load_gray(path, size=200):
    return np.asarray(Image.open(path).convert("L").resize((size, size), Image.LANCZOS))


def char_of(uid):
    code = uid.lstrip("U").split("_")[0]
    try:
        return chr(int(code, 16))
    except ValueError:
        return "?"


def pick_samples(per_model, n):
    common = set.intersection(*[set(p) for p in per_model])
    def mean_lpips(uid):
        vals = [float(p[uid]["lpips"]) for p in per_model if p[uid]["lpips"] not in ("", "nan")]
        return np.mean(vals) if vals else 1.0
    ranked = sorted(common, key=mean_lpips)
    idx = np.linspace(0, len(ranked) - 1, n).round().astype(int)
    return [ranked[i] for i in idx]


def draw_grid(set_label, set_tag, test_dir, models, out_png, n):
    per_model = [load_per_sample(set_tag, w) for _, w in models]
    avail = [(m, p) for m, p in zip(models, per_model) if p is not None]
    if not avail:
        print("skip", set_label)
        return
    models, per_model = zip(*avail)
    ids = pick_samples(per_model, n)
    rows = ["Input", "GT"] + [m[0] for m in models]
    fprop = font_manager.FontProperties(fname=CJK_FONT) if os.path.isfile(CJK_FONT) else None
    fig, axes = plt.subplots(len(rows), len(ids), figsize=(1.6 * len(ids), 1.75 * len(rows)))
    for c, uid in enumerate(ids):
        tiles = [load_gray(os.path.join(REPO, test_dir, "png", uid + ".png")),
                 load_gray(os.path.join(REPO, test_dir, "gt200", uid + ".png"))]
        notes = ["", ""]
        for (label, wtag), p in zip(models, per_model):
            r = p[uid]
            svg = os.path.join(result_dir(set_tag, wtag), f"{uid}_candidate_1.svg")
            img = render_svg(svg) if r["status"] == "ok" and os.path.isfile(svg) else None
            tiles.append(img)
            tok = int(float(r["output_tokens"] or 0))
            trunc = " T" if tok >= TRUNC_TOKENS else ""
            notes.append(f"L {float(r['lpips']):.3f}  {tok}{trunc}" if r["lpips"] else r["status"])
        for rr, (img, note) in enumerate(zip(tiles, notes)):
            ax = axes[rr, c]
            ax.set_xticks([]); ax.set_yticks([])
            if img is None:
                ax.text(0.5, 0.5, "failed", ha="center", va="center", color="red", transform=ax.transAxes)
            else:
                ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            if note:
                ax.set_xlabel(note, fontsize=7, color="darkred" if " T" in note else "black")
            if rr == 0:
                short = uid.replace("_RealSVG", "").replace("_FZCaoQBLSJW", "")
                ax.set_title(f"{char_of(uid)}\n{short}", fontsize=6, fontproperties=fprop)
            if c == 0:
                ax.set_ylabel(rows[rr], fontsize=8)
    fig.suptitle(f"{set_label}  (post-processed, greedy; L = LPIPS, number = output tokens, T = truncated)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print("wrote", out_png)


def draw_inputs_v6_vs_v12(out_png, n):
    a = os.path.join(REPO, "eval/eval_task1_2")
    b = os.path.join(REPO, "eval/stage1_o2n_fzcao_v12val")
    ids_a = sorted(f[:-4] for f in os.listdir(os.path.join(a, "png")))
    ids_b = {f.split("_")[0]: f[:-4] for f in os.listdir(os.path.join(b, "png"))}
    pairs = [(i, ids_b[i.split("_")[0]]) for i in ids_a if i.split("_")[0] in ids_b]
    pairs = [pairs[k] for k in np.linspace(0, len(pairs) - 1, n).round().astype(int)]
    rows = ["V6 input", "V6 GT", "V12 input", "V12 GT"]
    fprop = font_manager.FontProperties(fname=CJK_FONT) if os.path.isfile(CJK_FONT) else None
    fig, axes = plt.subplots(4, len(pairs), figsize=(1.6 * len(pairs), 7))
    for c, (ia, ib) in enumerate(pairs):
        tiles = [load_gray(os.path.join(a, "png", ia + ".png"), 448), load_gray(os.path.join(a, "gt200", ia + ".png")),
                 load_gray(os.path.join(b, "png", ib + ".png"), 448), load_gray(os.path.join(b, "gt200", ib + ".png"))]
        for r, img in enumerate(tiles):
            ax = axes[r, c]
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([]); ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(rows[r], fontsize=8)
            if r == 0:
                ax.set_title(char_of(ia), fontsize=10, fontproperties=fprop)
    fig.suptitle("Same FZCaoQBLSJW characters: V6 degradation (step_15000 training data) vs V12 degradation", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print("wrote", out_png)


def write_table(out_md):
    lines = ["| test set | model | ok | truncated (>=2040 tok) | avg tokens | MSE | SSIM | LPIPS |",
             "|---|---|---|---|---|---|---|---|"]
    for set_label, set_tag, _ in SETS:
        for label, wtag in MODELS:
            s, p = load_summary(set_tag, wtag), load_per_sample(set_tag, wtag)
            if s is None:
                lines.append(f"| {set_label} | {label} | not evaluated | | | | | |")
                continue
            trunc = sum(1 for r in p.values() if r["output_tokens"] and float(r["output_tokens"]) >= TRUNC_TOKENS)
            lines.append(f"| {set_label} | {label} | {s['num_ok']}/{s['num_samples']} | {trunc} | "
                         f"{s.get('avg_output_tokens', 0):.0f} | {s['mse']:.4f} | {s['ssim']:.4f} | {s['lpips']:.4f} |")
    open(out_md, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=os.path.join(REPO, "figures/cmp_s15k_vs_v12"))
    ap.add_argument("--n", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    write_table(os.path.join(args.out_dir, "metrics.md"))
    for k, (set_label, set_tag, test_dir) in enumerate(SETS):
        draw_grid(set_label, set_tag, test_dir, MODELS, os.path.join(args.out_dir, f"grid_{k}_{set_tag}.png"), args.n)
    draw_inputs_v6_vs_v12(os.path.join(args.out_dir, "inputs_v6_vs_v12.png"), args.n)


if __name__ == "__main__":
    main()
