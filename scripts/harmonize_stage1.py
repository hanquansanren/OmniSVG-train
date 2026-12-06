#!/usr/bin/env python3
"""
把 stage2_v10id 对应的第一阶段带噪声输入重新合成为"前景与背景和谐"的版本，仅用于论文插图（不改训练/评测数据）。

原合成（composite_transparent_flat.py）直接把带墨色纹理的 RGBA 前景（偏绿、边缘锐利）alpha 贴到简牍背景上，
墨迹像贴纸。这里用同一前景（S_f_flat/png）与同一背景（按原流水线相同的种子逐像素复现）重新融合：
  1. 墨色取背景平均色压暗并混入偏暖的旧墨色；前景自身的浓淡纹理只保留一部分；
  2. multiply 混合，墨迹下透出木纹；
  3. alpha 边缘羽化 + 低频浓淡起伏（模拟褪色）+ 轻微整体模糊。
字形与残缺形状完全不变。

需要 cv2，用 data 环境运行（在仓库根目录）:
  /data/phd23_weiguang_zhang/conda/CONDA35/envs/data/bin/python scripts/harmonize_stage1.py
输出: figures/stage1_harmonized/{uid}.png（448×448）
"""

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
SYNTH = Path("/data/phd23_weiguang_zhang/works/svg_generation/phd23_weiguang_zhang_3")
FG_DIR = SYNTH / "noisy_stage_real_v10id/RealSVG/S_f_flat/png"
TEST_DIR = REPO / "eval/stage2_v10id/png"
WARM_INK = np.array([0.13, 0.15, 0.19])  # BGR


def reproduce_backgrounds(uids, work):
    """用原流水线的默认参数（种子 0、448、背景放大 2 倍）复现每个样本的背景，返回背景目录。"""
    sys.path.insert(0, str(SYNTH))
    os.chdir(SYNTH)
    from composite_transparent_flat import DEFAULT_COMPOSITE_KWARGS, run_composite

    fg = work / "fg"
    fg.mkdir()
    for u in uids:
        shutil.copy(FG_DIR / f"{u}.png", fg / f"{u}.png")
    run_composite(fg, work / "comp", background_root="background", save_backgrounds=True,
                  composite_kwargs=DEFAULT_COMPOSITE_KWARGS)
    return work / "png_background"


def harmonize(fg_path, bg_path, args, seed):
    bg = cv2.imread(str(bg_path)).astype(np.float32) / 255
    s = bg.shape[0]
    fg = cv2.imread(str(fg_path), cv2.IMREAD_UNCHANGED)
    fg = cv2.resize(fg, (s, s), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
    a = cv2.GaussianBlur(fg[..., 3], (0, 0), args.feather)
    m = fg[..., 3] > 0.5
    lum = cv2.GaussianBlur(fg[..., :3].mean(2), (0, 0), 1.2)
    rel = 1 + args.texture * (np.clip(lum / max(lum[m].mean(), 1e-3), 0.5, 1.8) - 1)
    low = cv2.GaussianBlur(np.random.default_rng(seed).normal(0, 1, (s, s)).astype(np.float32), (0, 0), s / 16)
    alpha = a * np.clip(args.opacity + args.fade * low / (low.std() + 1e-6), 0.55, 0.97)
    bg_mean = bg.reshape(-1, 3).mean(0)
    ink = (0.5 * bg_mean * args.tone + 0.5 * WARM_INK)[None, None] * rel[..., None]
    mult = bg / np.maximum(bg_mean, 1e-3) * ink
    out = bg * (1 - alpha[..., None]) + mult * alpha[..., None]
    out = cv2.GaussianBlur(out, (0, 0), args.blur)
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", default=str(REPO / "figures/stage1_harmonized"))
    ap.add_argument("--uids", nargs="+", help="默认 stage2_v10id 全部样本")
    ap.add_argument("--opacity", type=float, default=0.85, help="墨迹不透明度")
    ap.add_argument("--tone", type=float, default=0.32, help="墨色 = 背景平均色 × tone 与暖墨色各半")
    ap.add_argument("--texture", type=float, default=0.5, help="保留前景浓淡纹理的比例")
    ap.add_argument("--fade", type=float, default=0.12, help="低频浓淡起伏幅度")
    ap.add_argument("--feather", type=float, default=1.1, help="alpha 边缘羽化 sigma（像素）")
    ap.add_argument("--blur", type=float, default=0.6, help="整体模糊 sigma（像素）")
    args = ap.parse_args()

    uids = args.uids or sorted(p.stem for p in TEST_DIR.glob("*.png"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        bg_dir = reproduce_backgrounds(uids, Path(tmp))
        for i, u in enumerate(uids):
            img = harmonize(FG_DIR / f"{u}.png", bg_dir / f"{u}.png", args, seed=i)
            cv2.imwrite(str(out_dir / f"{u}.png"), img)
    print(f"{len(uids)} 张 -> {out_dir}")


if __name__ == "__main__":
    main()
