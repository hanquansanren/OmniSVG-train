#!/usr/bin/env python3
"""合成数据可视化（默认 V11，--version v12 等）：流水线、策略、版本对比、断口放大、stage1 对比。"""
from __future__ import annotations

import argparse
import json
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SVG_GEN = Path("/data/phd23_weiguang_zhang/works/svg_generation/phd23_weiguang_zhang_3")
if str(SVG_GEN) not in sys.path:
    sys.path.insert(0, str(SVG_GEN))
from add_noise_to_png_v4 import get_ink_mask  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
TAG = "v11"
SYN_ROOT = SVG_GEN / "noisy_stage_real_v11/RealSVG"
REAL_VT = REPO / "eval/real31_2_vt"
REAL_STAGE1 = REPO / "eval/real31/png"
CJK_FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
LABEL_H = 44
VERSION_ROOTS = {
    "V7": SVG_GEN / "noisy_stage_real/RealSVG",
    "V8": SVG_GEN / "noisy_stage_real_v8/RealSVG",
    "V9": SVG_GEN / "noisy_stage_real_v9/RealSVG",
    "V10": SVG_GEN / "noisy_stage_real_v10/RealSVG",
    "V11": SVG_GEN / "noisy_stage_real_v11/RealSVG",
    "V12": SVG_GEN / "noisy_stage_real_v12/RealSVG",
}

CHAR_LABEL = {
    "4ED8": "付",
    "5149": "光",
    "592B": "夫",
    "5B98": "官",
    "5E72": "干",
    "706B": "火",
    "8CA0": "負",
    "9ED1": "黑",
    "9EC3": "黃",
}

PIPELINE_SAMPLES = [
    "4ED8_RealSVG_g01_v04",
    "706B_RealSVG_g03_v05",
    "5E72_RealSVG_g05_v07",
    "592B_RealSVG_g02_v03",
    "5B98_RealSVG_g03_v00",
    "9ED1_RealSVG_g04_v01",
]

VERSION_STEM = "706B_RealSVG_g03_v05"
REAL_CUT_PAIRS = [
    ("706B_RealSVG_g03_v05", "U706B_real_v03"),
    ("5E72_RealSVG_g05_v07", "U5E72_real_v07"),
    ("592B_RealSVG_g02_v03", "U592B_real_v02"),
    ("4ED8_RealSVG_g01_v04", "U4ED8_real_v04"),
    ("5B98_RealSVG_g03_v00", "U5B98_real_v03"),
    ("5149_RealSVG_g04_v01", "U5149_real_v01"),
]


def read_bgr(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img


def ink_bool(img: np.ndarray) -> np.ndarray:
    return get_ink_mask(img) > 0


def match_size(ref: np.ndarray, img: np.ndarray) -> np.ndarray:
    if ref.shape[:2] == img.shape[:2]:
        return img
    return cv2.resize(img, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_AREA)


def overlay_missing(
    complete_bgr: np.ndarray,
    damaged_bgr: np.ndarray,
    miss_color: Tuple[int, int, int] = (40, 50, 220),
    base_scale: float = 0.45,
) -> np.ndarray:
    complete_bgr = match_size(damaged_bgr, complete_bgr)
    miss = ink_bool(complete_bgr) & ~ink_bool(damaged_bgr)
    out = damaged_bgr.astype(np.float32)
    tint = np.array(miss_color, dtype=np.float32)
    out[miss] = out[miss] * base_scale + tint * (1.0 - base_scale)
    return np.clip(out, 0, 255).astype(np.uint8)


def resize_tile(img: np.ndarray, size: int) -> np.ndarray:
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


@lru_cache(maxsize=4)
def _font(size: int):
    for path in (CJK_FONT, "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def label_bar(width: int, text: str, sub: str = "") -> np.ndarray:
    if "\n" in text and not sub:
        text, sub = text.split("\n", 1)
    bar = Image.new("RGB", (width, LABEL_H), (245, 245, 245))
    draw = ImageDraw.Draw(bar)
    draw.text((6, 3), text, font=_font(16), fill=(30, 30, 30))
    if sub:
        draw.text((6, 24), sub, font=_font(13), fill=(90, 90, 90))
    return np.asarray(bar)[..., ::-1].copy()


def put_label(img: np.ndarray, text: str, sub: str = "") -> np.ndarray:
    return np.vstack([label_bar(img.shape[1], text, sub), img])


def load_manifest() -> Dict:
    return json.loads((SYN_ROOT / "sd_strategy_manifest.json").read_text(encoding="utf-8"))


def strategy_examples(manifest: Dict) -> List[Tuple[str, str]]:
    picks: List[Tuple[str, str]] = []
    for name in manifest["strategies"]:
        found = None
        for char, info in manifest["chars"].items():
            for vid, strat in info["variants"].items():
                if strat == name:
                    found = vid
                    break
            if found:
                break
        if found:
            picks.append((name, found))
    return picks


def char_from_stem(stem: str) -> str:
    code = re.match(r"([0-9A-F]{4})_", stem)
    if not code:
        return stem[:6]
    return CHAR_LABEL.get(code.group(1), code.group(1))


def find_zoom_crop(miss: np.ndarray, tile: int, margin: int = 18) -> Optional[Tuple[int, int, int, int]]:
    ys, xs = np.where(miss)
    if len(xs) == 0:
        return None
    h, w = miss.shape
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    cx = (x0 + x1) // 2
    cy = (y0 + y1) // 2
    half = tile // 2
    x0 = max(0, min(cx - half, w - tile))
    y0 = max(0, min(cy - half, h - tile))
    return x0, y0, x0 + tile, y0 + tile


def crop_zoom(complete: np.ndarray, damaged: np.ndarray, tile: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    miss = ink_bool(complete) & ~ink_bool(damaged)
    box = find_zoom_crop(miss, tile)
    if box is None:
        return None
    x0, y0, x1, y1 = box
    syn = overlay_missing(complete, damaged)[y0:y1, x0:x1]
    ref = overlay_missing(complete, damaged)[y0:y1, x0:x1]
    return syn, ref


def text_tile(size: int, lines: List[str]) -> np.ndarray:
    im = Image.new("RGB", (size, size), (250, 250, 250))
    draw = ImageDraw.Draw(im)
    y = 8
    for i, line in enumerate(lines):
        font = _font(28 if i == 0 else 13)
        draw.text((8, y), line, font=font, fill=(30, 30, 30) if i == 0 else (80, 80, 80))
        y += 40 if i == 0 else 20
    return np.asarray(im)[..., ::-1].copy()


def build_pipeline_figure(out_dir: Path, tile: int, manifest: Dict) -> Path:
    headers = [
        "sample",
        "S_e 完整字形",
        "S_d 残缺（红=缺失）",
        "S_j（old2old GT）",
        "stage1 输入",
        "real31_2_vt 残缺",
        "real31_2_vt 缺失（红）",
    ]
    rows: List[np.ndarray] = [np.hstack([label_bar(tile, h) for h in headers])]
    for stem in PIPELINE_SAMPLES:
        strat = None
        for info in manifest["chars"].values():
            if stem in info.get("variants", {}):
                strat = info["variants"][stem]
                break
        s_e = read_bgr(SYN_ROOT / "S_e_label_flat/png" / f"{stem}.png")
        s_d = read_bgr(SYN_ROOT / "S_d_label_flat/png" / f"{stem}.png")
        s_j = read_bgr(SYN_ROOT / "S_j_label_flat/png" / f"{stem}.png")
        s1 = read_bgr(SYN_ROOT / "stage1_old2new/png" / f"{stem}.png")
        m = re.match(r"([0-9A-F]{4})_RealSVG_g(\d+)_", stem)
        real_uid = f"U{m.group(1)}_real_v{int(m.group(2)):02d}"
        real_png = REAL_VT / "png" / f"{real_uid}.png"
        real_gt = REAL_VT / "gt200" / f"{real_uid}.png"
        if not real_png.exists():
            for p in sorted((REAL_VT / "png").glob(f"U{m.group(1)}_real_*.png")):
                real_png = p
                real_gt = REAL_VT / "gt200" / p.name
                break
        real_d = read_bgr(real_png)
        real_gt_i = read_bgr(real_gt)
        cells = [
            resize_tile(s_e, tile),
            resize_tile(overlay_missing(s_e, s_d), tile),
            resize_tile(s_j, tile),
            resize_tile(s1, tile),
            resize_tile(real_d, tile),
            resize_tile(overlay_missing(real_gt_i, real_d), tile),
        ]
        row_label = text_tile(tile, [char_from_stem(stem), stem, strat or "?", f"real: {real_png.stem}"])
        rows.append(np.hstack([row_label] + cells))
    fig = np.vstack(rows)
    out = out_dir / f"{TAG}_pipeline_stage1_stage2.png"
    cv2.imwrite(str(out), fig)
    return out


def build_strategy_figure(out_dir: Path, tile: int, manifest: Dict) -> Path:
    cols = 4
    examples = strategy_examples(manifest)
    tiles: List[np.ndarray] = []
    for name, stem in examples:
        s_e = read_bgr(SYN_ROOT / "S_e_label_flat/png" / f"{stem}.png")
        s_d = read_bgr(SYN_ROOT / "S_d_label_flat/png" / f"{stem}.png")
        vis = resize_tile(overlay_missing(s_e, s_d), tile)
        cap = f"{name}\n{stem}"
        tiles.append(put_label(vis, cap))
    n = len(tiles)
    rows = []
    for i in range(0, n, cols):
        chunk = tiles[i : i + cols]
        while len(chunk) < cols:
            chunk.append(put_label(np.full((tile, tile, 3), 255, np.uint8), ""))
        rows.append(np.hstack(chunk))
    fig = np.vstack(rows)
    out = out_dir / f"{TAG}_strategy_grid.png"
    cv2.imwrite(str(out), fig)
    return out


def build_version_figure(out_dir: Path, tile: int, stem: str) -> Optional[Path]:
    tiles: List[np.ndarray] = []
    for ver, root in VERSION_ROOTS.items():
        path = root / "S_d_label_flat/png" / f"{stem}.png"
        if not path.exists():
            continue
        s_e_path = root / "S_e_label_flat/png" / f"{stem}.png"
        if not s_e_path.exists():
            s_e_path = SYN_ROOT / "S_e_label_flat/png" / f"{stem}.png"
        if not s_e_path.exists():
            continue
        s_e = read_bgr(s_e_path)
        s_d = read_bgr(path)
        vis = resize_tile(overlay_missing(s_e, s_d), tile)
        tiles.append(put_label(vis, f"{ver}\n{stem}"))
    if not tiles:
        return None
    fig = np.hstack(tiles)
    out = out_dir / f"{TAG}_versions_same_variant.png"
    cv2.imwrite(str(out), fig)
    return out


def overlay_extra_loss(
    ref_bgr: np.ndarray,
    altered_bgr: np.ndarray,
    color: Tuple[int, int, int] = (50, 180, 50),
) -> np.ndarray:
    """ref 比 altered 多出来的墨迹（例如在 S_j 上标出 S_d→S_j 新缺口）。"""
    ref_bgr = match_size(altered_bgr, ref_bgr)
    extra = ink_bool(ref_bgr) & ~ink_bool(altered_bgr)
    out = altered_bgr.astype(np.float32)
    tint = np.array(color, dtype=np.float32)
    out[extra] = out[extra] * 0.4 + tint * 0.6
    return np.clip(out, 0, 255).astype(np.uint8)


def build_stage1_extra_figure(out_dir: Path, tile: int) -> Path:
    tiles: List[np.ndarray] = []
    for stem in PIPELINE_SAMPLES:
        s_d = read_bgr(SYN_ROOT / "S_d_label_flat/png" / f"{stem}.png")
        s_j = read_bgr(SYN_ROOT / "S_j_label_flat/png" / f"{stem}.png")
        vis = resize_tile(overlay_extra_loss(s_d, s_j), tile)
        tiles.append(put_label(vis, stem, "green = extra loss after S_j"))
    fig = np.hstack(tiles[:3])
    fig2 = np.hstack(tiles[3:])
    out = np.vstack([fig, fig2])
    path = out_dir / f"{TAG}_stage1_extra_on_S_j.png"
    cv2.imwrite(str(path), out)
    return path


def densest_box(mask: np.ndarray, size: int) -> Tuple[int, int, int, int]:
    """mask 最密集的 size×size 窗口。"""
    h, w = mask.shape
    dens = cv2.boxFilter(mask.astype(np.float32), -1, (size, size), normalize=False)
    cy, cx = np.unravel_index(int(np.argmax(dens)), dens.shape)
    x0 = max(0, min(cx - size // 2, w - size))
    y0 = max(0, min(cy - size // 2, h - size))
    return x0, y0, x0 + size, y0 + size


def zoom_tile(img: np.ndarray, box: Tuple[int, int, int, int], tile: int) -> np.ndarray:
    x0, y0, x1, y1 = box
    return cv2.resize(img[y0:y1, x0:x1], (tile, tile), interpolation=cv2.INTER_NEAREST)


def stamp(img: np.ndarray, text: str) -> np.ndarray:
    im = Image.fromarray(img[..., ::-1].copy())
    ImageDraw.Draw(im).text((4, 2), text, font=_font(12), fill=(200, 0, 0))
    return np.asarray(im)[..., ::-1].copy()


def build_rough_figure(out_dir: Path, tile: int, manifest: Dict, per_mode: int = 2, zoom: int = 112) -> Optional[Path]:
    """按 manifest 的 s_j_rough 模式取样：old2new GT / old2old GT / 差异（绿=去掉的墨，蓝=毛边多出的墨）/ 差异放大 / stage1 输入。"""
    by_mode: Dict[str, List[str]] = {}
    for info in manifest["chars"].values():
        for stem, mode in info.get("s_j_rough", {}).items():
            by_mode.setdefault(mode, []).append(stem)
    if not by_mode:
        return None
    headers = ["old2new GT（S_d）", "old2old GT（S_j）", "差异（绿=去墨 蓝=加墨）", "差异放大", "S_j 放大", "stage1 输入"]
    rows = [np.hstack([label_bar(tile, h) for h in headers])]
    for mode in ("holes", "ragged", "holes+ragged"):
        stems = sorted(by_mode.get(mode, []))
        for stem in stems[len(stems) // 3 :: max(1, len(stems) // 3)][:per_mode]:
            s_d = read_bgr(SYN_ROOT / "S_d_label_flat/png" / f"{stem}.png")
            s_j = match_size(s_d, read_bgr(SYN_ROOT / "S_j_label_flat/png" / f"{stem}.png"))
            d, j = ink_bool(s_d), ink_bool(s_j)
            diff = np.full(s_d.shape, 255, np.uint8)
            diff[d & j] = (90, 90, 90)
            diff[d & ~j] = (60, 170, 60)
            diff[j & ~d] = (220, 120, 40)
            box = densest_box(d ^ j, zoom * s_d.shape[0] // 448)
            s1 = read_bgr(SYN_ROOT / "stage1_old2new/png" / f"{stem}.png")
            cells = [resize_tile(x, tile) for x in (s_d, s_j, diff)]
            cells += [zoom_tile(diff, box, tile), zoom_tile(s_j, box, tile), resize_tile(s1, tile)]
            cells[0] = stamp(cells[0], f"{mode}  {stem}")
            rows.append(np.hstack(cells))
    out = out_dir / f"{TAG}_rough_old2old_vs_old2new.png"
    cv2.imwrite(str(out), np.vstack(rows))
    return out


REAL_RESIDUAL = ["U5B98_real_v04", "U5949_real_v02", "U8CA0_real_v03", "U4ED8_real_v04"]  # 实测残留 0.41/0.30/0.27/0.24


def build_residual_figure(out_dir: Path, tile: int, manifest: Dict, n: int = 4, zoom: int = 112) -> Optional[Path]:
    """缺失处残留淡墨：每列上=缺失区（红）标注，中=stage1 输入，下=缺失区放大；上两行合成（按残留比例排序取样），下两行为 real31 实测。"""
    items = sorted(((r, s) for info in manifest["chars"].values()
                    for s, r in info.get("s_f_residual", {}).items()))
    if not items:
        return None
    items = items[:: max(1, len(items) // n)][:n]

    def column(overlay: np.ndarray, gray: np.ndarray, miss: np.ndarray, title: str, sub: str) -> np.ndarray:
        gray = match_size(overlay, gray)
        box = densest_box(miss, max(8, zoom * miss.shape[0] // 448))
        z = zoom_tile(gray, box, tile).astype(np.float32)
        lo, hi = np.percentile(z, 1), np.percentile(z, 99)
        z = ((z - lo) / max(hi - lo, 1.0) * 255).clip(0, 255).astype(np.uint8)  # 局部拉伸对比度，便于看淡墨
        return np.vstack([put_label(resize_tile(overlay, tile), title, sub),
                          resize_tile(gray, tile),
                          z])

    syn = []
    for r, stem in items:
        s_e = read_bgr(SYN_ROOT / "S_e_label_flat/png" / f"{stem}.png")
        s_d = read_bgr(SYN_ROOT / "S_d_label_flat/png" / f"{stem}.png")
        s1 = read_bgr(SYN_ROOT / "stage1_old2new/png" / f"{stem}.png")
        miss = ink_bool(s_e) & ~ink_bool(s_d)
        syn.append(column(overlay_missing(s_e, s_d), s1, miss, f"合成 残留 {r:.2f}", stem))
    real = []
    for uid in REAL_RESIDUAL:
        p = REAL_VT / "png" / f"{uid}.png"
        g = REAL_STAGE1 / f"{uid}.png"
        if not (p.exists() and g.exists()):
            continue
        real_d = read_bgr(p)
        real_gt = match_size(real_d, read_bgr(REAL_VT / "gt200" / f"{uid}.png"))
        real.append(column(overlay_missing(real_gt, real_d), read_bgr(g),
                           ink_bool(real_gt) & ~ink_bool(real_d), "real31 实测", uid))
    rows = [np.hstack(syn)]
    if real:
        rows.append(np.hstack(real))
    out = out_dir / f"{TAG}_residual_ink.png"
    cv2.imwrite(str(out), np.vstack(rows))
    return out


REAL_CRACKS = ["U4ED8_real_v04", "U8CA0_real_v01", "U5149_real_v04", "U5B98_real_v01"]


def build_crack_figure(out_dir: Path, tile: int, manifest: Dict, n: int = 6) -> Optional[Path]:
    """S_d 木纹裂缝样本（红=缺失）与 real31_2_vt 中的真实竖向裂缝。"""
    stems = sorted(s for info in manifest["chars"].values() for s in info.get("sd_crack", []))
    if not stems:
        return None
    stems = stems[:: max(1, len(stems) // n)][:n]
    tiles = []
    for stem in stems:
        s_e = read_bgr(SYN_ROOT / "S_e_label_flat/png" / f"{stem}.png")
        s_d = read_bgr(SYN_ROOT / "S_d_label_flat/png" / f"{stem}.png")
        s1 = read_bgr(SYN_ROOT / "stage1_old2new/png" / f"{stem}.png")
        tiles.append(np.vstack([put_label(resize_tile(overlay_missing(s_e, s_d), tile), "S_d（红=缺失）", stem),
                                put_label(resize_tile(s1, tile), "stage1 输入", "")]))
    synth_row = np.hstack(tiles)
    reals = []
    for uid in REAL_CRACKS:
        p = REAL_VT / "png" / f"{uid}.png"
        if not p.exists():
            continue
        real_d = read_bgr(p)
        real_gt = match_size(real_d, read_bgr(REAL_VT / "gt200" / f"{uid}.png"))
        real_s1 = REAL_STAGE1 / f"{uid}.png"
        bottom = resize_tile(read_bgr(real_s1), tile) if real_s1.exists() else np.full((tile, tile, 3), 255, np.uint8)
        reals.append(np.vstack([put_label(resize_tile(overlay_missing(real_gt, real_d), tile), "real31_2_vt（红=缺失）", uid),
                                put_label(bottom, "real31", "")]))
    rows = [synth_row]
    if reals:
        real_row = np.hstack(reals)
        pad = synth_row.shape[1] - real_row.shape[1]
        rows.append(np.hstack([real_row, np.full((real_row.shape[0], max(0, pad), 3), 255, np.uint8)])[:, : synth_row.shape[1]])
    out = out_dir / f"{TAG}_sd_grain_crack.png"
    cv2.imwrite(str(out), np.vstack(rows))
    return out


def build_cut_zoom_figure(out_dir: Path, zoom: int) -> Path:
    pairs: List[np.ndarray] = []
    for syn_stem, real_uid in REAL_CUT_PAIRS:
        s_e = read_bgr(SYN_ROOT / "S_e_label_flat/png" / f"{syn_stem}.png")
        s_d = read_bgr(SYN_ROOT / "S_d_label_flat/png" / f"{syn_stem}.png")
        syn_miss = ink_bool(s_e) & ~ink_bool(s_d)
        syn_box = find_zoom_crop(syn_miss, zoom)
        if syn_box is None:
            continue
        x0, y0, x1, y1 = syn_box
        syn_tile = overlay_missing(s_e, s_d)[y0:y1, x0:x1]

        real_gt = read_bgr(REAL_VT / "gt200" / f"{real_uid}.png")
        real_d = read_bgr(REAL_VT / "png" / f"{real_uid}.png")
        real_gt = match_size(real_d, real_gt)
        real_miss = ink_bool(real_gt) & ~ink_bool(real_d)
        real_box = find_zoom_crop(real_miss, zoom)
        if real_box is None:
            continue
        rx0, ry0, rx1, ry1 = real_box
        real_tile = overlay_missing(real_gt, real_d)[ry0:ry1, rx0:rx1]

        label = put_label(np.full((zoom, zoom, 3), 245, np.uint8), f"{char_from_stem(syn_stem)}", " ")
        pair = np.hstack(
            [
                put_label(syn_tile, f"{TAG.upper()} synth", syn_stem),
                put_label(real_tile, "real31_2_vt", real_uid),
            ]
        )
        pairs.append(np.hstack([label, pair]))
    if not pairs:
        raise RuntimeError("no cut zoom pairs rendered")
    cols = 2
    rows = []
    for i in range(0, len(pairs), cols):
        chunk = pairs[i : i + cols]
        if len(chunk) == 1:
            chunk.append(np.full_like(chunk[0], 255))
        rows.append(np.hstack(chunk))
    fig = np.vstack(rows)
    out = out_dir / f"{TAG}_vs_real_cut_zoom.png"
    cv2.imwrite(str(out), fig)
    return out


def build_stage1_compare_figure(out_dir: Path, tile: int, versions: List[str], n: int = 10) -> Path:
    """每个版本一行 stage1_old2new 输入（同一批样本），最后一行 eval/real31 真实图。"""
    stems = [p.stem for p in sorted((SYN_ROOT / "stage1_old2new/png").glob("*.png"))][:: 800 // n][:n]
    rows = []
    for ver in versions:
        root = VERSION_ROOTS[ver] / "stage1_old2new/png"
        cells = [put_label(resize_tile(read_bgr(root / f"{s}.png"), tile), s[:4], s[13:])
                 for s in stems if (root / f"{s}.png").exists()]
        if cells:
            rows.append(np.hstack([put_label(np.full((tile, tile, 3), 245, np.uint8), ver, "stage1 input")] + cells))
    reals = sorted(REAL_STAGE1.glob("*.png"))[:: max(1, len(list(REAL_STAGE1.glob("*.png"))) // n)][:n]
    rows.append(np.hstack([put_label(np.full((tile, tile, 3), 245, np.uint8), "real31", "real stage1")]
                          + [put_label(resize_tile(read_bgr(p), tile), p.stem[1:5], p.stem[6:]) for p in reals]))
    width = max(r.shape[1] for r in rows)
    rows = [np.hstack([r, np.full((r.shape[0], width - r.shape[1], 3), 255, np.uint8)]) for r in rows]
    out = out_dir / f"{TAG}_stage1_vs_real31.png"
    cv2.imwrite(str(out), np.vstack(rows))
    return out


def main() -> None:
    global TAG, SYN_ROOT
    ap = argparse.ArgumentParser(description="synthesis visualizations")
    ap.add_argument("--version", default="v11", help="noisy_stage_real_<version>，例如 v11 / v12")
    ap.add_argument("--out-dir", type=Path, default=None, help="默认 figures/<version>_vis")
    ap.add_argument("--stage1-compare", nargs="+", default=["V11", "V12"],
                    help="stage1 对比图中并列的版本")
    ap.add_argument("--tile", type=int, default=200)
    ap.add_argument("--zoom", type=int, default=160)
    args = ap.parse_args()
    TAG = args.version.lower()
    SYN_ROOT = VERSION_ROOTS[TAG.upper()]
    out_dir = args.out_dir or REPO / f"figures/{TAG}_vis"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest()
    paths = {
        "pipeline": build_pipeline_figure(out_dir, args.tile, manifest),
        "strategy": build_strategy_figure(out_dir, args.tile, manifest),
        "cuts": build_cut_zoom_figure(out_dir, args.zoom),
        "stage1_extra": build_stage1_extra_figure(out_dir, args.tile),
        "stage1_compare": build_stage1_compare_figure(out_dir, args.tile, args.stage1_compare),
    }
    ver = build_version_figure(out_dir, args.tile, VERSION_STEM)
    if ver:
        paths["version"] = ver
    rough = build_rough_figure(out_dir, args.tile, manifest)
    if rough:
        paths["rough"] = rough
    crack = build_crack_figure(out_dir, args.tile, manifest)
    if crack:
        paths["crack"] = crack
    resid = build_residual_figure(out_dir, args.tile, manifest)
    if resid:
        paths["residual"] = resid

    index = out_dir / "README.txt"
    lines = [f"{TAG.upper()} visualization outputs", ""]
    for k, p in paths.items():
        lines.append(f"{k}: {p}")
    index.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()