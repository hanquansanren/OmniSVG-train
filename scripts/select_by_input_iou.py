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
import json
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


def load_cand_tokens(stats_json: Path | None, tag: str):
    """Return {(uid, f'{tag}{k}'): output_tokens} from inference_stats.json."""
    out = {}
    if not stats_json or not stats_json.exists():
        return out
    data = json.loads(stats_json.read_text(encoding="utf-8"))
    samples = data.get("samples", [])
    if isinstance(samples, dict):
        samples = [{"id": k, **v} for k, v in samples.items()]
    for row in samples:
        uid = row.get("id")
        if not uid:
            continue
        ctoks = row.get("candidate_output_tokens")
        if isinstance(ctoks, list) and ctoks:
            for idx, tok in enumerate(ctoks, 1):
                if tok is not None:
                    out[(uid, f"{tag}{idx}")] = int(tok)
        elif row.get("output_tokens") is not None:
            out[(uid, f"{tag}1")] = int(row["output_tokens"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dir", required=True, type=Path)
    ap.add_argument("--input_dir", required=True, type=Path)
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--extra_dir", type=Path, default=None,
                    help="additional candidate pool, e.g. the greedy prediction dir")
    ap.add_argument("--stats_json", type=Path, default=None,
                    help="inference_stats.json for pred_dir (used for truncation filtering)")
    ap.add_argument("--extra_stats_json", type=Path, default=None,
                    help="inference_stats.json for extra_dir (used for truncation filtering)")
    ap.add_argument("--trunc_threshold", type=int, default=2040,
                    help="exclude candidates with output_tokens >= threshold unless all are truncated (<=0 disables)")
    args = ap.parse_args()

    pool = defaultdict(list)
    collect(args.pred_dir, "s", pool)
    if args.extra_dir:
        collect(args.extra_dir, "g", pool)

    tok_map = {}
    tok_map.update(load_cand_tokens(args.stats_json, "s"))
    tok_map.update(load_cand_tokens(args.extra_stats_json, "g"))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    n_chosen_trunc = 0
    for png in sorted(args.input_dir.glob("*.png")):
        uid = png.stem
        target = ink_mask_from_png(png)
        scored = []
        for name, path in pool.get(uid, []):
            mask = ink_mask_from_svg(path)
            if mask is not None and mask.any():
                tok = tok_map.get((uid, name))
                is_tr = (tok is not None and args.trunc_threshold > 0 and tok >= args.trunc_threshold)
                scored.append((iou(mask, target), name, path, tok, is_tr))
        if not scored:
            rows.append({
                "id": uid, "chosen": "", "iou": "", "n_cands": 0,
                "n_non_trunc": 0, "chosen_tokens": "", "chosen_truncated": "",
            })
            continue
        non_trunc = [t for t in scored if not t[4]]
        cands_for_pick = non_trunc if (args.trunc_threshold > 0 and non_trunc) else scored
        best = max(cands_for_pick, key=lambda t: t[0])
        shutil.copyfile(best[2], args.out_dir / f"{uid}_candidate_1.svg")
        if best[4]:
            n_chosen_trunc += 1
        rows.append({
            "id": uid,
            "chosen": best[1],
            "iou": f"{best[0]:.4f}",
            "n_cands": len(scored),
            "n_non_trunc": len(non_trunc),
            "chosen_tokens": "" if best[3] is None else best[3],
            "chosen_truncated": int(best[4]) if best[3] is not None else "",
        })

    with open(args.out_dir / "selection.csv", "w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["id", "chosen", "iou", "n_cands", "n_non_trunc", "chosen_tokens", "chosen_truncated"],
        )
        w.writeheader()
        w.writerows(rows)
    ious = [float(r["iou"]) for r in rows if r["iou"]]
    print(f"selected {len(ious)}/{len(rows)}  mean input-IoU {np.mean(ious) if ious else 0:.4f}  "
          f"chosen_truncated {n_chosen_trunc}/{len(ious)} (thr={args.trunc_threshold})")


if __name__ == "__main__":
    main()
