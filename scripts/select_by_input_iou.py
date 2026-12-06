"""
Pick, for every sample, the SVG candidate whose rendering best overlaps the
binarised input image (IoU of ink masks). Only the model input is used, never
the GT, so the selection is a legitimate inference-time procedure.

The chosen candidate is copied to <out_dir>/<uid>_candidate_1.svg so that
metrics/eval_svg_tasks.py can score it with --candidate 1.

Usage:
  python scripts/select_by_input_iou.py --pred_dir <dir with uid_candidate_k.svg> \
      --input_dir eval/real31_bin/png --out_dir <dir> [--extra_dir <greedy pred dir>]
"""

import argparse
import csv
import io
import re
import shutil
from collections import defaultdict
from pathlib import Path

import cairosvg
import numpy as np
from PIL import Image

SIZE = 200
_CAND_RE = re.compile(r"^(?P<uid>.+?)(?:_candidate_(?P<k>\d+))?\.svg$")


def ink_mask_from_svg(path: Path):
    try:
        png = cairosvg.svg2png(url=str(path), output_width=SIZE, output_height=SIZE, background_color="white")
    except Exception:
        return None
    return np.asarray(Image.open(io.BytesIO(png)).convert("L")) < 128


def ink_mask_from_png(path: Path):
    img = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    gray = Image.alpha_composite(bg, img).convert("L").resize((SIZE, SIZE), Image.BILINEAR)
    return np.asarray(gray) < 128


def iou(a, b):
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def collect(pred_dir: Path, tag: str, pool):
    for p in sorted(pred_dir.glob("*.svg")):
        m = _CAND_RE.match(p.name)
        if m:
            pool[m["uid"]].append((f"{tag}{m['k'] or 1}", p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dir", required=True, type=Path)
    ap.add_argument("--input_dir", required=True, type=Path)
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--extra_dir", type=Path, default=None,
                    help="additional candidate pool, e.g. the greedy prediction dir")
    args = ap.parse_args()

    pool = defaultdict(list)
    collect(args.pred_dir, "s", pool)
    if args.extra_dir:
        collect(args.extra_dir, "g", pool)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for png in sorted(args.input_dir.glob("*.png")):
        uid = png.stem
        target = ink_mask_from_png(png)
        scored = []
        for name, path in pool.get(uid, []):
            mask = ink_mask_from_svg(path)
            if mask is not None and mask.any():
                scored.append((iou(mask, target), name, path))
        if not scored:
            rows.append({"id": uid, "chosen": "", "iou": "", "n_cands": 0})
            continue
        best = max(scored, key=lambda t: t[0])
        shutil.copyfile(best[2], args.out_dir / f"{uid}_candidate_1.svg")
        rows.append({"id": uid, "chosen": best[1], "iou": f"{best[0]:.4f}", "n_cands": len(scored)})

    with open(args.out_dir / "selection.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "chosen", "iou", "n_cands"])
        w.writeheader()
        w.writerows(rows)
    ious = [float(r["iou"]) for r in rows if r["iou"]]
    print(f"selected {len(ious)}/{len(rows)}  mean input-IoU {np.mean(ious) if ious else 0:.4f}")


if __name__ == "__main__":
    main()
