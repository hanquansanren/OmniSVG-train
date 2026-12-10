"""Build an edge-modified copy of a stage-2 complete eval set (E0.5: do cut-edge artefacts drive detection?).

Only the input (partial) PNG is changed; the GT replacement paths in json/ are kept, gt200 is rebuilt from the
new png + json, and svg/ must then be re-vectorized from the new png with scripts/revectorize_complete_set.sh
(this script writes to a staging dir; see the shell snippet at the bottom of the docstring).

  --mode rough   blur the ink mask and add low-frequency noise before re-thresholding: every edge, including
                 the synthetic cut edges, gets the same ragged look (tests: do clean-font + noisy-cut inputs give
                 the model a shortcut that real inputs lack?)
  --mode smooth  blur + re-threshold only: removes hairy edges of real inputs (the opposite direction)

  python scripts/build_eval_edgeaug.py --src eval/stage2_v12 --out /tmp/stage --mode rough
  bash scripts/revectorize_complete_set.sh /tmp/stage eval/stage2_v12_rough
"""
import argparse
import csv
import os
import shutil
import sys

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_eval_sets import rebuild_complete_gt200  # noqa: E402

VIEW = 200


def edit_png(src, dst, mode, sigma, amp, cell, rng):
    img = np.asarray(Image.open(src).convert("L"), dtype=np.float32) / 255.0
    h, w = img.shape
    k = w / VIEW  # sigma / cell are given in 200-canvas pixels
    ink = 1.0 - img  # soft ink coverage keeps anti-aliasing information
    soft = ndimage.gaussian_filter(ink, sigma * k)
    if mode == "rough":
        gh, gw = max(2, int(round(VIEW / cell))), max(2, int(round(VIEW / cell)))
        noise = rng.uniform(-1.0, 1.0, size=(gh, gw)).astype(np.float32)
        noise = np.asarray(Image.fromarray(noise).resize((w, h), Image.Resampling.BICUBIC))
        fine = ndimage.gaussian_filter(rng.uniform(-1.0, 1.0, size=(h, w)).astype(np.float32), 0.8 * k)
        fine /= max(1e-6, np.abs(fine).max())
        soft = soft + amp * (0.7 * noise + 0.3 * fine)
    out = np.where(soft > 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(out).convert("RGB").save(dst)
    a, b = ink > 0.5, out < 128
    return (a ^ b).sum() / max(1, a.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["rough", "smooth"], required=True)
    ap.add_argument("--sigma", type=float, default=None, help="blur sigma on the 200 canvas (rough 1.0, smooth 1.5)")
    ap.add_argument("--amp", type=float, default=0.35, help="rough: noise amplitude added to the blurred mask")
    ap.add_argument("--cell", type=float, default=6.0, help="rough: noise correlation length on the 200 canvas")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    sigma = args.sigma if args.sigma is not None else (1.0 if args.mode == "rough" else 1.5)
    if os.path.exists(args.out):
        if not args.overwrite:
            sys.exit(f"{args.out} exists; pass --overwrite")
        shutil.rmtree(args.out)
    os.makedirs(os.path.join(args.out, "png"))
    shutil.copytree(os.path.join(args.src, "json"), os.path.join(args.out, "json"))
    shutil.copy2(os.path.join(args.src, "test_meta.csv"), os.path.join(args.out, "test_meta.csv"))
    ids = [r["id"] for r in csv.DictReader(open(os.path.join(args.src, "test_meta.csv")))]
    changed = []
    for i, uid in enumerate(ids):
        rng = np.random.default_rng(args.seed * 100003 + i)
        changed.append(edit_png(os.path.join(args.src, "png", uid + ".png"),
                                os.path.join(args.out, "png", uid + ".png"), args.mode, sigma, args.amp, args.cell, rng))
    rebuild_complete_gt200(args.out, ids)
    print(f"{len(ids)} samples -> {args.out} ({args.mode}, sigma {sigma}); changed ink pixels / ink: "
          f"median {np.median(changed):.3f} [max {max(changed):.3f}]")


if __name__ == "__main__":
    main()
