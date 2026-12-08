"""Build a rescaled copy of a stage-2 complete eval set (E0.4: does glyph size/margin trigger early EOS?).

Each sample is scaled so that the ink bbox of its input PNG has its longer side equal to --target x canvas,
and the bbox is centered. The same affine map is applied to the input PNG, the input SVG, and every path in
the json (replacements and skeletons); gt200 is then rebuilt from the transformed png + json.
--target 0 keeps the geometry (identity), which must reproduce the source set.

  python scripts/build_eval_rescaled.py --src eval/real31_2_vt --out eval/real31_2_vt_fit075 --target 0.75
"""
import argparse
import csv
import json
import os
import re
import shutil
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_eval_sets import rebuild_complete_gt200  # noqa: E402

VIEW = 200
_TOKEN = re.compile(r"[MLCAZmlcaz]|-?\d+(?:\.\d+)?")
_ARGS = {"M": 2, "L": 2, "C": 6, "A": 7, "Z": 0}


def _fmt(v):
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def map_path(d, s, tx, ty):
    segs, cmd, buf = [], None, []
    for tok in _TOKEN.findall(d):
        if tok.isalpha():
            if tok.islower():
                raise ValueError(f"relative command {tok!r} not supported")
            cmd, buf = tok, []
            if cmd == "Z":
                segs.append("Z")
            continue
        buf.append(float(tok))
        if len(buf) < _ARGS[cmd]:
            continue
        if cmd == "A":
            rx, ry, rot, la, sw, x, y = buf
            vals = [max(1, round(rx * s)), max(1, round(ry * s)), rot, la, sw, round(x * s + tx), round(y * s + ty)]
        else:
            vals = [round(v * s + (tx if i % 2 == 0 else ty)) for i, v in enumerate(buf)]
        segs.append(cmd + " ".join(_fmt(v) for v in vals))
        buf = []
    return " ".join(segs)


def map_svg_text(text, s, tx, ty):
    return re.sub(r'\bd="([^"]*)"', lambda m: f'd="{map_path(m.group(1), s, tx, ty)}"', text)


def map_json(obj, s, tx, ty):
    if isinstance(obj, dict):
        return {k: (map_path(v, s, tx, ty) if k in ("replacement", "skeleton_svg", "skeleton_svg_full")
                    and isinstance(v, str) and v.strip() else map_json(v, s, tx, ty)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [map_json(v, s, tx, ty) for v in obj]
    if isinstance(obj, str) and obj.startswith("[{") and "replacement" in obj:
        raise ValueError("operations stored as a string; not supported")
    return obj


def affine_for(png_path, target):
    img = Image.open(png_path).convert("L")
    a = np.asarray(img.resize((VIEW, VIEW), Image.Resampling.LANCZOS)) < 128
    ys, xs = np.where(a)
    if target <= 0 or len(xs) == 0:
        return 1.0, 0.0, 0.0
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    s = target * VIEW / max(x1 - x0, y1 - y0)
    return s, VIEW / 2 - s * (x0 + x1) / 2, VIEW / 2 - s * (y0 + y1) / 2


def map_png(src, dst, s, tx, ty):
    img = Image.open(src).convert("RGB")
    w, h = img.size
    k = w / VIEW
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    sw, sh = max(1, round(w * s)), max(1, round(h * s))
    canvas.paste(img.resize((sw, sh), Image.Resampling.LANCZOS), (round(tx * k), round(ty * k)))
    canvas.save(dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", type=float, required=True, help="bbox longer side / canvas; 0 = identity")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if os.path.exists(args.out):
        if not args.overwrite:
            sys.exit(f"{args.out} exists; pass --overwrite")
        shutil.rmtree(args.out)
    for sub in ("png", "svg", "json"):
        os.makedirs(os.path.join(args.out, sub))
    rows = list(csv.DictReader(open(os.path.join(args.src, "test_meta.csv"))))
    ids = [r["id"] for r in rows]
    scales = []
    for uid in ids:
        s, tx, ty = affine_for(os.path.join(args.src, "png", uid + ".png"), args.target)
        scales.append(s)
        map_png(os.path.join(args.src, "png", uid + ".png"), os.path.join(args.out, "png", uid + ".png"), s, tx, ty)
        svg = open(os.path.join(args.src, "svg", uid + ".svg")).read()
        open(os.path.join(args.out, "svg", uid + ".svg"), "w").write(map_svg_text(svg, s, tx, ty))
        js = json.load(open(os.path.join(args.src, "json", uid + ".json")))
        json.dump(map_json(js, s, tx, ty), open(os.path.join(args.out, "json", uid + ".json"), "w"), ensure_ascii=False)
    shutil.copy2(os.path.join(args.src, "test_meta.csv"), os.path.join(args.out, "test_meta.csv"))
    rebuild_complete_gt200(args.out, ids)
    print(f"{len(ids)} samples -> {args.out}; scale median {np.median(scales):.3f} "
          f"[min {min(scales):.3f}, max {max(scales):.3f}]")


if __name__ == "__main__":
    main()
