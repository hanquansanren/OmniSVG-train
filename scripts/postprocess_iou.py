"""
Input-guided SVG clean-up: greedily delete subpaths and short runs of vertices
whenever that raises the IoU between the rendered SVG and the binarised input
image. Spikes, stray blobs and misplaced fragments paint ink where the input
has none, so removing them increases IoU; correct geometry is left untouched.
Only the model input is used (never the GT).

  python scripts/postprocess_iou.py --pred_dir <dir of *.svg> --input_dir eval/real31_bin/png --out_dir <dir>
"""

import argparse
import io
import os
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import cairosvg
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from postprocess_svg import PATH_RE, parse_d, split_subpaths, to_d  # noqa: E402
from select_by_input_iou import SIZE, _CAND_RE, ink_mask_from_png, iou  # noqa: E402


class Doc:
    def __init__(self, text):
        self.text = text
        self.paths = [split_subpaths(parse_d(m.group(2))) for m in PATH_RE.finditer(text)]

    def render(self):
        it = iter(self.paths)
        svg = PATH_RE.sub(lambda m: m.group(1) + to_d(next(it)) + m.group(3), self.text)
        try:
            png = cairosvg.svg2png(bytestring=svg.encode(), output_width=SIZE, output_height=SIZE,
                                   background_color="white")
        except Exception:
            return None, svg
        return np.asarray(Image.open(io.BytesIO(png)).convert("L")) < 128, svg


def clean(text, target, windows=(1, 2, 3), passes=2, min_draws=3, eps=1e-4):
    doc = Doc(text)
    mask, _ = doc.render()
    if mask is None:
        return text, 0.0, 0.0
    best = iou(mask, target)
    start = best

    def try_change(apply, undo):
        nonlocal best
        apply()
        m, _ = doc.render()
        score = iou(m, target) if m is not None else -1.0
        if score > best + eps:
            best = score
            return True
        undo()
        return False

    # whole subpaths
    for p in range(len(doc.paths)):
        k = 0
        while k < len(doc.paths[p]):
            sub = doc.paths[p][k]
            if try_change(lambda: doc.paths[p].pop(k), lambda: doc.paths[p].insert(k, sub)):
                continue
            k += 1

    # runs of vertices inside each subpath
    for _ in range(passes):
        changed = False
        for p in range(len(doc.paths)):
            for k, sub in enumerate(doc.paths[p]):
                i = 1
                while i < len(sub):
                    for w in windows:
                        seg = sub[i:i + w]
                        draws = sum(s[0] != "Z" for s in sub) - 1
                        if any(s[0] == "Z" for s in seg) or len(seg) < w or draws - w < min_draws:
                            continue
                        if try_change(lambda: sub.__delitem__(slice(i, i + w)),
                                      lambda: sub.__setitem__(slice(i, i), seg)):
                            changed = True
                            break
                    else:
                        i += 1
        if not changed:
            break

    _, svg = doc.render()
    return svg, start, best


def work(job):
    src, dst, target_png = job
    target = ink_mask_from_png(Path(target_png))
    new, before, after = clean(Path(src).read_text(), target)
    Path(dst).write_text(new)
    return Path(src).name, before, after


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dir", required=True, type=Path)
    ap.add_argument("--input_dir", required=True, type=Path)
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=48)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for src in sorted(args.pred_dir.glob("*.svg")):
        m = _CAND_RE.match(src.name)
        tgt = args.input_dir / f"{m['uid']}.png" if m else None
        if tgt is not None and tgt.exists():
            jobs.append((str(src), str(args.out_dir / src.name), str(tgt)))
    with Pool(args.workers) as pool:
        res = pool.map(work, jobs, chunksize=1)
    b = np.mean([r[1] for r in res]) if res else 0
    a = np.mean([r[2] for r in res]) if res else 0
    print(f"{len(res)} files  mean input-IoU {b:.4f} -> {a:.4f}")


if __name__ == "__main__":
    main()
