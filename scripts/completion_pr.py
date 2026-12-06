#!/usr/bin/env python3
"""
补全墨迹的 precision / recall：把 *_candidate_1_completion.svg 渲染到 200×200，
新增墨迹 = 补全 ∧ ¬残缺输入，真实缺失 = gt200 ∧ ¬残缺输入（残缺输入取 test_dir/png）。
用法: python scripts/completion_pr.py --test_dir eval/real31_2_vt --pred_dir eval_results/<...>/task2_complete [--ids_json split.json --group seen]
"""

import argparse
import io
import json
from pathlib import Path

import cairosvg
import numpy as np
from PIL import Image


def ink(img: Image.Image) -> np.ndarray:
    a = np.array(img.convert("RGBA").resize((200, 200)))
    rgb = a[..., :3].mean(-1)
    return (a[..., 3] > 127) & (rgb < 128)


def render(svg_path: Path) -> np.ndarray:
    png = cairosvg.svg2png(url=str(svg_path), output_width=200, output_height=200)
    return ink(Image.open(io.BytesIO(png)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_dir", required=True)
    ap.add_argument("--pred_dir", required=True)
    ap.add_argument("--ids_json", default=None)
    ap.add_argument("--group", default="seen")
    args = ap.parse_args()
    test, pred = Path(args.test_dir), Path(args.pred_dir)
    ids = sorted(p.stem for p in (test / "gt200").glob("*.png"))
    if args.ids_json:
        ids = [i for i in ids if i in set(json.loads(Path(args.ids_json).read_text())[args.group])]
    tp = added = miss = 0
    n = 0
    for i in ids:
        comp = pred / f"{i}_candidate_1_completion.svg"
        if not comp.exists():
            continue
        part = ink(Image.open(test / "png" / f"{i}.png"))
        gt = ink(Image.open(test / "gt200" / f"{i}.png"))
        c = render(comp) & ~part
        m = gt & ~part
        tp += (c & m).sum()
        added += c.sum()
        miss += m.sum()
        n += 1
    print(f"n={n} added_px={added} missing_px={miss} precision={tp / max(added, 1):.3f} recall={tp / max(miss, 1):.3f}")


if __name__ == "__main__":
    main()
