#!/usr/bin/env python3
"""Auxiliary img2svg metrics: truncation, ink IoU vs gt200, output/GT token ratio.

Writes under <pred_dir>/metrics_cand<k>/:
  aux_per_sample.csv
  aux_summary.json

Example:
  python scripts/img2svg_aux_metrics.py \\
    --test_dir eval/real31 \\
    --pred_dir eval_results/real31_<weight_tag>/task1_img2svg_pp
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import sys
from pathlib import Path

import cairosvg
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "metrics"))
from eval_svg_tasks import read_ids  # noqa: E402

TRUNC_TOKENS = 2040
CANVAS = 200
_CAND_RE = re.compile(r"^(?P<uid>.+?)(?:_candidate_(?P<k>\d+))?$")


def ink_mask_gray(arr: np.ndarray) -> np.ndarray:
    """Ink = grayscale < 128 (or dark RGB on white)."""
    if arr.ndim == 3:
        gray = arr[..., :3].mean(axis=-1)
    else:
        gray = arr
    return gray < 128


def render_svg_ink(path: Path, size: int = CANVAS) -> np.ndarray | None:
    try:
        png = cairosvg.svg2png(
            url=str(path),
            output_width=size,
            output_height=size,
            background_color="white",
        )
    except Exception:
        return None
    arr = np.asarray(Image.open(io.BytesIO(png)).convert("L"))
    return ink_mask_gray(arr)


def load_gt_ink(gt_path: Path, size: int = CANVAS) -> np.ndarray:
    img = Image.open(gt_path).convert("L")
    if img.size != (size, size):
        img = img.resize((size, size), Image.Resampling.LANCZOS)
    return ink_mask_gray(np.asarray(img))


def iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = (a & b).sum()
    union = (a | b).sum()
    return float(inter / union) if union else 0.0


def find_pred_svg(pred_dir: Path, uid: str, candidate: int) -> Path | None:
    for name in (f"{uid}_candidate_{candidate}.svg", f"{uid}.svg"):
        p = pred_dir / name
        if p.is_file():
            return p
    return None


def load_meta_len_pix(test_dir: Path) -> dict[str, int]:
    meta = test_dir / "test_meta.csv"
    if not meta.is_file():
        return {}
    out: dict[str, int] = {}
    for row in csv.DictReader(open(meta, encoding="utf-8")):
        try:
            out[row["id"]] = int(float(row.get("len_pix") or 0))
        except (ValueError, KeyError):
            out[row["id"]] = 0
    return out


def load_output_tokens(pred_dir: Path, uid: str) -> int | None:
    stats_path = pred_dir / "inference_stats.json"
    if stats_path.is_file():
        data = json.loads(stats_path.read_text(encoding="utf-8"))
        for s in data.get("samples", []):
            if s.get("id") == uid and s.get("output_tokens") is not None:
                return int(s["output_tokens"])
    per = pred_dir / f"metrics_cand1/img2svg_per_sample.csv"
    if per.is_file():
        for row in csv.DictReader(open(per, encoding="utf-8")):
            if row["id"] == uid and row.get("output_tokens"):
                try:
                    return int(float(row["output_tokens"]))
                except ValueError:
                    pass
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test_dir", required=True, help="Eval set root (gt200/, test_meta.csv)")
    ap.add_argument("--pred_dir", required=True, help="task1_img2svg or task1_img2svg_pp directory")
    ap.add_argument("--candidate", type=int, default=1)
    ap.add_argument("--trunc_tokens", type=int, default=TRUNC_TOKENS)
    args = ap.parse_args()

    test_dir = Path(args.test_dir)
    if not test_dir.is_absolute():
        test_dir = REPO / test_dir
    pred_dir = Path(args.pred_dir)
    if not pred_dir.is_absolute():
        pred_dir = REPO / pred_dir

    gt_dir = test_dir / "gt200"
    if not gt_dir.is_dir():
        sys.exit(f"Error: missing {gt_dir}")

    ids = read_ids(str(test_dir))
    len_pix = load_meta_len_pix(test_dir)
    out_dir = pred_dir / f"metrics_cand{args.candidate}"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    ratios = []
    ious = []
    n_trunc = 0
    n_iou_low = 0

    for uid in ids:
        gt_p = gt_dir / f"{uid}.png"
        if not gt_p.is_file():
            continue
        gt_ink = load_gt_ink(gt_p)
        svg_p = find_pred_svg(pred_dir, uid, args.candidate)
        pred_ink = render_svg_ink(svg_p) if svg_p else None
        ink_iou = 0.0 if pred_ink is None else iou(pred_ink, gt_ink)

        out_tok = load_output_tokens(pred_dir, uid)
        truncated = int(out_tok is not None and out_tok >= args.trunc_tokens)
        lp = len_pix.get(uid, 0)
        token_ratio = None
        if lp > 0 and out_tok is not None:
            token_ratio = float(out_tok) / float(lp)
            ratios.append(token_ratio)

        if truncated:
            n_trunc += 1
        if ink_iou < 0.7:
            n_iou_low += 1
        ious.append(ink_iou)

        rows.append(
            {
                "id": uid,
                "truncated": truncated,
                "ink_iou": f"{ink_iou:.6f}",
                "output_tokens": out_tok if out_tok is not None else "",
                "gt_len_pix": lp if lp else "",
                "token_ratio": f"{token_ratio:.6f}" if token_ratio is not None else "",
                "pred_svg": str(svg_p) if svg_p else "",
            }
        )

    per_path = out_dir / "aux_per_sample.csv"
    fields = ["id", "truncated", "ink_iou", "output_tokens", "gt_len_pix", "token_ratio", "pred_svg"]
    with open(per_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    summary = {
        "test_dir": str(test_dir.resolve()),
        "pred_dir": str(pred_dir.resolve()),
        "candidate": args.candidate,
        "num_samples": len(rows),
        "mean_ink_iou": float(np.mean(ious)) if ious else None,
        "num_ink_iou_below_0.7": n_iou_low,
        "num_truncated": n_trunc,
        "trunc_threshold": args.trunc_tokens,
        "mean_token_ratio": float(np.mean(ratios)) if ratios else None,
        "num_token_ratio_samples": len(ratios),
    }
    summ_path = out_dir / "aux_summary.json"
    summ_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved: {per_path}\n       {summ_path}")


if __name__ == "__main__":
    main()