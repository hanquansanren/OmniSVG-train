"""Characterise missing regions (GT ink not in the partial input) of a code-complement set.

Per missing connected component (200px canvas):
  area      pixels
  contacts  number of separate contact segments with the remaining ink
            (1 = tip/edge damage, >=2 = gap bridging two ink parts)
  contact_frac  contact length / component perimeter (high = thin edge sliver)
  tip       component covers a skeleton endpoint of the complete glyph
Optionally grouped by S_d erasure strategy via sd_strategy_manifest.json.
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "metrics"))
import eval_svg_tasks as E  # noqa: E402

K3 = np.ones((3, 3), bool)
NB = np.array([[1, 1, 1], [1, 10, 1], [1, 1, 1]])


def components(test_dir, uid, min_area):
    gt = E.load_gt_image("complete", test_dir, uid, 200).mean(-1) < 0.5
    base = E.load_png_on_canvas(os.path.join(test_dir, "png", uid + ".png"), 200).mean(-1) < 0.5
    miss = gt & ~base
    skel = skeletonize(gt).astype(int)
    endpoints = ndi.convolve(skel, NB, mode="constant") == 11
    lab, n = ndi.label(miss, structure=K3)
    out = []
    for i in range(1, n + 1):
        c = lab == i
        area = int(c.sum())
        if area < min_area:
            continue
        ring = ndi.binary_dilation(c, K3) & ~c
        contact = ring & base
        _, nc = ndi.label(contact, structure=K3)
        out.append({
            "area": area,
            "contacts": nc,
            "contact_frac": float(contact.sum() / max(ring.sum(), 1)),
            "tip": bool((endpoints & ndi.binary_dilation(c, K3, iterations=2)).any()),
        })
    return out, int(gt.sum())


def summarize(name, comps, per_sample_area, glyph_ink):
    if not comps:
        print(f"{name:34s} no components")
        return
    a = np.array([c["area"] for c in comps])
    con = np.array([c["contacts"] for c in comps])
    cf = np.array([c["contact_frac"] for c in comps])
    tip = np.array([c["tip"] for c in comps])
    print(f"{name:34s} n_img={len(per_sample_area):4d} comps/img={len(comps)/len(per_sample_area):4.1f} "
          f"miss%={100*np.mean(np.array(per_sample_area)/np.array(glyph_ink)):5.1f} "
          f"area med={np.median(a):6.0f} p90={np.percentile(a,90):6.0f} "
          f"contacts 0/1/2+={np.mean(con==0):.2f}/{np.mean(con==1):.2f}/{np.mean(con>=2):.2f} "
          f"contact_frac={np.median(cf):.2f} tip={tip.mean():.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_dir", required=True)
    ap.add_argument("--ids", default="", help="csv with id column (default: test_meta.csv or png/)")
    ap.add_argument("--manifest", default="", help="sd_strategy_manifest.json to group by strategy")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--min_area", type=int, default=8)
    args = ap.parse_args()

    if args.ids:
        import csv
        ids = [r["id"] for r in csv.DictReader(open(args.ids))]
    else:
        ids = E.read_ids(args.test_dir)
    if args.limit:
        ids = ids[: args.limit]

    strat = {}
    if args.manifest:
        man = json.load(open(args.manifest))
        for info in man["chars"].values():
            strat.update(info["variants"])

    groups = defaultdict(lambda: ([], [], []))
    for uid in ids:
        comps, ink = components(args.test_dir, uid, args.min_area)
        for key in ("ALL", strat.get(uid)) if strat else ("ALL",):
            if key is None:
                continue
            g = groups[key]
            g[0].extend(comps)
            g[1].append(sum(c["area"] for c in comps))
            g[2].append(ink)
    for key in ["ALL"] + sorted(k for k in groups if k != "ALL"):
        summarize(key, *groups[key])


if __name__ == "__main__":
    main()
