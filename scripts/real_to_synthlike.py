#!/usr/bin/env python
"""把真实古文字图像预处理成训练合成数据（noisy_stage3）的风格，推理前使用。

流程: 光照平整 -> 去噪 -> 全局 Otsu 二值化(可选再与 Sauvola 取交) -> 去小连通域/补小洞/平滑边缘
      -> 得到白底黑字的干净字形 (--dst_clean)
      -> 再用 degrade_like_synth.degrade() 渲染成合成风格 (--dst_synth)

用法:
  python scripts/real_to_synthlike.py --src eval/real31/png \
      --dst_clean eval/real31_bin/png --dst_synth eval/real31_bin_synthlike/png
"""
import argparse
import glob
import os
import sys
import zlib

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage import morphology
from skimage.filters import threshold_otsu, threshold_sauvola

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from degrade_like_synth import SIZE, degrade  # noqa: E402


def binarize(img, args):
    gray = np.asarray(img.convert("L").resize((SIZE, SIZE), Image.Resampling.BILINEAR), dtype=float) / 255.0

    # 光照/纸色不均：除以大尺度背景估计。闭运算窗口必须大于笔画宽度，否则粗笔画被当成背景而挖空
    c = args.bg_window
    bg = ndi.gaussian_filter(ndi.grey_closing(gray, size=(c, c)), c / 3)
    flat = np.clip(gray / (bg + 1e-6), 0, 1.5)
    flat = ndi.gaussian_filter(flat, args.denoise_sigma)

    glob_t = threshold_otsu(flat) + args.global_margin
    ink = flat < glob_t
    if args.method == "sauvola":
        ink &= flat < threshold_sauvola(flat, window_size=args.window, k=args.k)

    min_area = int(args.min_area_frac * SIZE * SIZE)
    ink = morphology.remove_small_objects(ink, min_size=min_area)
    ink = morphology.remove_small_holes(ink, area_threshold=min_area)
    if args.open_radius > 0:
        ink = morphology.binary_opening(ink, morphology.disk(args.open_radius))
    ink = ndi.gaussian_filter(ink.astype(float), args.smooth_sigma) > 0.5
    ink = morphology.remove_small_objects(ink, min_size=min_area)

    out = np.where(ink, 0, 255).astype(np.uint8)
    return Image.fromarray(out).convert("RGB")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True, help="真实图像目录")
    p.add_argument("--dst_clean", required=True, help="二值化后的白底黑字输出目录")
    p.add_argument("--dst_synth", default=None, help="合成风格输出目录（可选）")
    p.add_argument("--level", choices=["light", "heavy"], default="light")
    p.add_argument("--seed", type=int, default=0)
    # 默认值在 real31 上按与 gt200 的 IoU 选取（0.908）；bg_window 61~131 结果都在 0.89~0.91
    p.add_argument("--bg_window", type=int, default=91, help="背景估计闭运算窗口（448 尺度下）")
    p.add_argument("--denoise_sigma", type=float, default=3.0)
    p.add_argument("--method", choices=["otsu", "sauvola"], default="otsu")
    p.add_argument("--window", type=int, default=251, help="Sauvola 窗口（奇数，448 尺度下）")
    p.add_argument("--k", type=float, default=0.1)
    p.add_argument("--global_margin", type=float, default=0.0)
    p.add_argument("--min_area_frac", type=float, default=0.002, help="小于该比例面积的连通域/孔洞被清除")
    p.add_argument("--open_radius", type=int, default=0, help="开运算半径，0 为不做")
    p.add_argument("--smooth_sigma", type=float, default=2.0)
    args = p.parse_args()

    os.makedirs(args.dst_clean, exist_ok=True)
    if args.dst_synth:
        os.makedirs(args.dst_synth, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.src, "*.png")))
    for f in files:
        name = os.path.basename(f)
        clean = binarize(Image.open(f), args)
        clean.save(os.path.join(args.dst_clean, name))
        if args.dst_synth:
            rng = np.random.default_rng(zlib.crc32(name.encode()) + args.seed)
            degrade(clean, rng, args.level).save(os.path.join(args.dst_synth, name))
    print(f"{len(files)} images -> {args.dst_clean}" + (f", {args.dst_synth}" if args.dst_synth else ""))


if __name__ == "__main__":
    main()
