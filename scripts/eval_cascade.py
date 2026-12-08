#!/usr/bin/env python3
"""Build a stage-2 eval set whose partial SVG/PNG come from stage-1 img2svg predictions.

Replaces eval/stage2_v12_from_s1step24000-style manual assembly with a reusable CLI.

Layout matches --s2_test_dir: png/, svg/, json/, gt200/, test_meta.csv.
  svg/  = stage-1 predicted SVG (or empty SVG on missing/failed prediction)
  png/  = rendering of svg/ at the same pixel size as s2_test_dir/png/
  json/, gt200/, test_meta.csv copied from s2_test_dir

ID mapping: ids are taken from s2_test_dir (real31 <-> real31_2_vt; stage1_old2new_v12 <-> stage2_v12).

Empty SVG fallback (documented default for missing stage-1 output):
  <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200"></svg>

Example:
  python scripts/eval_cascade.py \\
    --s1_pred_dir eval_results/real31_omnisvg_4b_a6000_20261123_004036_step_14000/task1_img2svg_pp \\
    --s2_test_dir eval/real31_2_vt \\
    --out_dir eval/cascade_real31_s1step14000 \\
    --name real31_s1step14000
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
import sys
from pathlib import Path

import cairosvg
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "metrics"))
from eval_svg_tasks import load_png_on_canvas, read_ids, render_svg_file_on_white  # noqa: E402

EMPTY_SVG = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200"></svg>'
CANVAS = 200


def ink_mask_from_array(rgb01: np.ndarray) -> np.ndarray:
    gray = (rgb01[..., :3].mean(axis=-1) * 255.0) if rgb01.ndim == 3 else rgb01
    if rgb01.dtype != np.float64 and rgb01.max() > 1.5:
        gray = rgb01 if rgb01.ndim == 2 else rgb01[..., :3].mean(axis=-1)
    if np.issubdtype(gray.dtype, np.floating):
        return gray < (128.0 / 255.0)
    return gray < 128


def iou_masks(a: np.ndarray, b: np.ndarray) -> float:
    inter = (a & b).sum()
    union = (a | b).sum()
    return float(inter / union) if union else 0.0


def detect_png_size(s2_test_dir: Path) -> tuple[int, int]:
    png_dir = s2_test_dir / "png"
    first = next(png_dir.glob("*.png"))
    return Image.open(first).size


def render_partial_png(svg_path: Path, size_wh: tuple[int, int]) -> Image.Image:
    w, h = size_wh
    side = max(w, h)
    rgb = render_svg_file_on_white(svg_path, side)
    if rgb is None:
        return Image.new("RGB", (w, h), (255, 255, 255))
    img = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
    if img.size != (w, h):
        img = img.resize((w, h), Image.Resampling.LANCZOS)
    return img


def find_s1_svg(s1_pred_dir: Path, uid: str, candidate: int) -> Path | None:
    for name in (f"{uid}_candidate_{candidate}.svg", f"{uid}.svg"):
        p = s1_pred_dir / name
        if p.is_file():
            return p
    return None


def copy_tree_files(src_dir: Path, dst_dir: Path, ids: list[str], ext: str) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for uid in ids:
        shutil.copy2(src_dir / f"{uid}{ext}", dst_dir / f"{uid}{ext}")


def verify_real31_svg2_vs_vt() -> dict:
    """Ink IoU: render eval/real31/svg2 vs eval/real31_2_vt/png (resized to 200 for mask)."""
    real31 = REPO / "eval/real31"
    vt = REPO / "eval/real31_2_vt"
    ids_vt = set(read_ids(str(vt)))
    ids_s1 = set(read_ids(str(real31)))
    ids = sorted(ids_vt & ids_s1)
    per = []
    for uid in ids:
        svg_p = real31 / "svg2" / f"{uid}.svg"
        png_p = vt / "png" / f"{uid}.png"
        if not svg_p.is_file() or not png_p.is_file():
            continue
        pred_rgb = render_svg_file_on_white(svg_p, CANVAS)
        vt_rgb = load_png_on_canvas(str(png_p), CANVAS)
        iou_v = iou_masks(ink_mask_from_array(pred_rgb), ink_mask_from_array(vt_rgb))
        per.append({"id": uid, "ink_iou": iou_v})
    vals = [r["ink_iou"] for r in per]
    return {
        "pairs": len(per),
        "mean_ink_iou": float(np.mean(vals)) if vals else None,
        "median_ink_iou": float(np.median(vals)) if vals else None,
        "min_ink_iou": float(np.min(vals)) if vals else None,
        "num_below_0.7": sum(1 for v in vals if v < 0.7),
        "per_sample": per,
    }


def print_eval_run_command(out_dir: Path, name: str, s2_weight: str | None) -> None:
    weight = s2_weight or "<stage-2 model.safetensors>"
    rel = out_dir.relative_to(REPO) if out_dir.is_relative_to(REPO) else out_dir
    tag = f"cascade_{name}"
    cmd = (
        f"CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 "
        f'TASKS=complete TEST_DIR_COMPLETE=./{rel} OUTPUT_TAG={tag} '
        f'WEIGHT_MODEL="{weight}" CONDA_ENV="" bash scripts/eval_run.sh'
    )
    print("\nSuggested eval_run.sh command:")
    print(cmd)


def build_cascade(
    s1_pred_dir: Path,
    s2_test_dir: Path,
    out_dir: Path,
    candidate: int,
    overwrite: bool,
) -> dict:
    if out_dir.exists():
        if not overwrite:
            sys.exit(f"Error: {out_dir} exists; pass --overwrite")
        shutil.rmtree(out_dir)
    for sub in ("png", "svg", "json", "gt200"):
        (out_dir / sub).mkdir(parents=True)

    ids = read_ids(str(s2_test_dir))
    png_size = detect_png_size(s2_test_dir)
    n_empty = 0
    n_ok = 0
    for uid in ids:
        src_svg = find_s1_svg(s1_pred_dir, uid, candidate)
        dst_svg = out_dir / "svg" / f"{uid}.svg"
        if src_svg is None:
            dst_svg.write_text(EMPTY_SVG, encoding="utf-8")
            n_empty += 1
        else:
            shutil.copy2(src_svg, dst_svg)
            n_ok += 1
        render_partial_png(dst_svg, png_size).save(out_dir / "png" / f"{uid}.png")

    copy_tree_files(s2_test_dir / "json", out_dir / "json", ids, ".json")
    copy_tree_files(s2_test_dir / "gt200", out_dir / "gt200", ids, ".png")
    shutil.copy2(s2_test_dir / "test_meta.csv", out_dir / "test_meta.csv")

    return {
        "out_dir": str(out_dir.resolve()),
        "num_samples": len(ids),
        "png_size": list(png_size),
        "s1_svg_found": n_ok,
        "s1_svg_empty_fallback": n_empty,
        "empty_svg_template": EMPTY_SVG,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--s1_pred_dir", help="Stage-1 task1_img2svg_pp directory")
    ap.add_argument("--s2_test_dir", help="GT stage-2 eval directory")
    ap.add_argument("--out_dir", default=None, help="Output dir (default eval/cascade_<name>)")
    ap.add_argument("--name", default=None, help="Short tag for OUTPUT_TAG / default out_dir name")
    ap.add_argument("--candidate", type=int, default=1)
    ap.add_argument("--s2_weight", default=None, help="Stage-2 weight for printed eval_run command")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--verify-real31-coords", action="store_true", help="Only run real31 svg2 vs real31_2_vt IoU check")
    ap.add_argument("--verify-out", default=None, help="JSON path for verification stats")
    args = ap.parse_args()

    if args.verify_real31_coords:
        report = verify_real31_svg2_vs_vt()
        out_path = Path(args.verify_out) if args.verify_out else REPO / "logs/cascade_real31_coord_verify.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({k: v for k, v in report.items() if k != "per_sample"}, indent=2))
        print(f"Saved: {out_path}")
        return

    if not args.s1_pred_dir or not args.s2_test_dir:
        ap.error("--s1_pred_dir and --s2_test_dir are required unless --verify-real31-coords")

    s1 = Path(args.s1_pred_dir)
    s2 = Path(args.s2_test_dir)
    if not s1.is_absolute():
        s1 = REPO / s1
    if not s2.is_absolute():
        s2 = REPO / s2
    name = args.name or s2.name + "_from_s1"
    out = Path(args.out_dir) if args.out_dir else REPO / "eval" / f"cascade_{name}"
    if not out.is_absolute():
        out = REPO / out

    stats = build_cascade(s1, s2, out, args.candidate, args.overwrite)
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print_eval_run_command(out, name, args.s2_weight)


if __name__ == "__main__":
    main()