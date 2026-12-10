"""Shape statistics of the GT missing regions of stage-2 complete eval sets (E0.5).
missing = gt200 ink & ~input ink on the 200 canvas; per connected component (area >= --min_area):
  thick_ratio = 2*max(distance-to-background inside the component) / median local stroke width of the input
                (about 1 for a full-width stroke segment, << 1 for a sliver along the side of a stroke)
  contact     = fraction of the component's boundary pixels that touch input ink
                (small for a cut-off stroke end, large for side erosion / a filled-in notch)
  python scripts/missing_shape_stats.py eval/stage2_v12 eval/real31_2_vt
"""
import argparse, csv, os, sys
import numpy as np
from PIL import Image
from scipy import ndimage
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "metrics"))
from eval_svg_tasks import load_png_on_canvas  # noqa: E402

def comps(d, uid, min_area):
    I = load_png_on_canvas(f"{d}/png/{uid}.png", 200).mean(2) < 0.5
    G = np.asarray(Image.open(f"{d}/gt200/{uid}.png").convert("L")) < 128
    M = G & ~I
    dtI = ndimage.distance_transform_edt(I)
    sw = 2 * np.median(dtI[I & ~ndimage.binary_erosion(I, iterations=1) == 0][dtI[I & ~ndimage.binary_erosion(I, iterations=1) == 0] > 0]) if I.any() else 1
    # local stroke width: 2 * distance-transform value on the medial axis ~ use 2*p90 of dt over ink as a robust width
    sw = 2 * np.percentile(dtI[I], 90) if I.any() else 1.0
    lab, n = ndimage.label(M, structure=np.ones((3, 3)))
    out = []
    Idil = ndimage.binary_dilation(I, structure=np.ones((3, 3)))
    for k in range(1, n + 1):
        C = lab == k
        a = int(C.sum())
        if a < min_area:
            continue
        dtC = ndimage.distance_transform_edt(C)
        border = C & ~ndimage.binary_erosion(C, structure=np.ones((3, 3)))
        contact = (border & Idil).sum() / max(1, border.sum())
        out.append((a, 2 * dtC.max() / sw, contact))
    return out, M.sum() / max(1, G.sum())

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("dirs", nargs="+"); ap.add_argument("--min_area", type=int, default=10)
    a = ap.parse_args()
    for d in a.dirs:
        ids = [r["id"] for r in csv.DictReader(open(f"{d}/test_meta.csv"))]
        C, F = [], []
        for u in ids:
            c, f = comps(d, u, a.min_area); C += c; F.append(f)
        C = np.array(C); q = lambda v: f"{np.median(v):.2f} [p25 {np.percentile(v,25):.2f}, p75 {np.percentile(v,75):.2f}]"
        print(f"{d:28} n={len(ids)} comps/img={len(C)/len(ids):.2f} miss_frac {q(F)} | area {q(C[:,0])} | "
              f"thick_ratio {q(C[:,1])} (<0.6: {np.mean(C[:,1]<0.6):.2f}) | contact {q(C[:,2])} (>0.5: {np.mean(C[:,2]>0.5):.2f})")

if __name__ == "__main__":
    main()
