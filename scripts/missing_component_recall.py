"""Per-component recall of stage-2 completions, split by missing-component shape (E0.5).
Component classes (on the 200 canvas, see scripts/missing_shape_stats.py):
  sliver: thick_ratio < 0.6 or area < 40  (thin bands along stroke sides; on real31_2_vt these are mostly
          misalignment between the hand-drawn complete glyph and the real partial glyph)
  major : everything else (a missing stroke segment)
Reports the share of missing pixels in each class, and pixel recall inside each class, plus 'hit rate' =
fraction of major components with >= 30% of their pixels covered.
  python scripts/missing_component_recall.py --test_dir eval/real31_2_vt --run NAME=eval_results_dir ...
"""
import argparse, csv, os, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "metrics"))
from eval_svg_tasks import load_png_on_canvas, over, render_svg_rgba  # noqa: E402

def classes(I, G):
    M = G & ~I
    dtI = ndimage.distance_transform_edt(I)
    sw = 2 * np.percentile(dtI[I], 90) if I.any() else 1.0
    lab, n = ndimage.label(M, structure=np.ones((3, 3)))
    major = np.zeros_like(M); sliver = np.zeros_like(M); comps = []
    for k in range(1, n + 1):
        C = lab == k
        thick = 2 * ndimage.distance_transform_edt(C).max() / sw
        if thick < 0.6 or C.sum() < 40:
            sliver |= C
        else:
            major |= C; comps.append(C)
    return M, major, sliver, comps

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--test_dir", required=True)
    ap.add_argument("--run", action="append", default=[]); ap.add_argument("--sub", default="task2_complete_pp")
    a = ap.parse_args(); d = a.test_dir
    ids = [r["id"] for r in csv.DictReader(open(f"{d}/test_meta.csv"))]
    base = {}
    for u in ids:
        Iimg = load_png_on_canvas(f"{d}/png/{u}.png", 200)
        I = Iimg.mean(2) < 0.5
        G = np.asarray(Image.open(f"{d}/gt200/{u}.png").convert("L")) < 128
        base[u] = (Iimg, I) + classes(I, G)
    tot = sum(b[2].sum() for b in base.values()); sl = sum(b[4].sum() for b in base.values())
    nmaj = sum(len(b[5]) for b in base.values())
    print(f"{d}: missing px {tot}, sliver share {sl/tot:.2f}, major comps {nmaj}")
    for spec in a.run:
        name, rd = spec.split("=", 1)
        rd = REPO / "eval_results" / rd if not os.path.isabs(rd) else Path(rd)
        tp_maj = tp_sl = fp = 0; hits = 0
        for u in ids:
            Iimg, I, M, major, sliver, comps = base[u]
            f = rd / a.sub / f"{u}_candidate_1_completion.svg"
            layer = render_svg_rgba(f.read_text(encoding="utf-8"), 200) if f.exists() else None
            P = over(Iimg, layer) if layer is not None else Iimg
            C = (P.mean(2) < 0.5) & ~I
            tp_maj += (C & major).sum(); tp_sl += (C & sliver).sum(); fp += (C & ~M).sum()
            hits += sum((C & c).sum() >= 0.3 * c.sum() for c in comps)
        print(f"  {name:16} recall major {tp_maj/max(1,sum(b[3].sum() for b in base.values())):.3f} | "
              f"recall sliver {tp_sl/max(1,sl):.3f} | major comps hit(>=30%) {hits}/{nmaj} | FP/GT {fp/tot:.3f}")

if __name__ == "__main__":
    main()
