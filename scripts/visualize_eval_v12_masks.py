#!/usr/bin/env python3
"""V12 评测集残缺 mask 可视化：输入图 + 红=缺失叠加 + GT。

  eval/stage2_v12        残缺=S_d（512），GT=gt200（补全目标）
  eval/stage1_old2new_v12  输入=stage1 图，残缺 mask 来自源 S_e\\S_d（与 stage2 一致）
  eval/stage1_old2old_v12  同上，GT=gt200 为 S_j

另输出一页 real31_2_vt 对照（按 Unicode 匹配）。

  python scripts/visualize_eval_v12_masks.py
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[1]
SRC = Path(
    "/data/phd23_weiguang_zhang/works/svg_generation/phd23_weiguang_zhang_3/"
    "noisy_stage_real_v12/RealSVG"
)
REAL_VT = REPO / "eval/real31_2_vt"
OUT = REPO / "figures/v12_eval_vis"
MANIFEST = REPO / "eval/v12_eval_manifest.json"
CJK_FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
LABEL_H = 40

CHAR_LABEL = {
    "4ED8": "付", "5149": "光", "592B": "夫", "5949": "奉", "5B98": "官",
    "5E72": "干", "706B": "火", "8CA0": "負", "9ED1": "黑", "9EC3": "黃",
}


def ink(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    return gray < 128


def match_size(ref: np.ndarray, img: np.ndarray) -> np.ndarray:
    if ref.shape[:2] == img.shape[:2]:
        return img
    return cv2.resize(img, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_AREA)


def overlay_missing(complete: np.ndarray, damaged: np.ndarray, color=(40, 50, 220)) -> np.ndarray:
    complete = match_size(damaged, complete)
    miss = ink(complete) & ~ink(damaged)
    out = damaged.astype(np.float32)
    tint = np.array(color, np.float32)
    out[miss] = out[miss] * 0.45 + tint * 0.55
    return np.clip(out, 0, 255).astype(np.uint8)


def mask_only(complete: np.ndarray, damaged: np.ndarray) -> np.ndarray:
    """白底 + 红=缺失 + 灰=保留墨迹（便于看缺口形状）。"""
    complete = match_size(damaged, complete)
    h, w = damaged.shape[:2]
    vis = np.full((h, w, 3), 255, np.uint8)
    keep = ink(damaged)
    miss = ink(complete) & ~keep
    vis[keep] = (100, 100, 100)
    vis[miss] = (40, 50, 220)
    return vis


def font(sz: int):
    for p in (CJK_FONT, "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def label_bar(w: int, text: str, sub: str = "") -> np.ndarray:
    bar = Image.new("RGB", (w, LABEL_H), (245, 245, 245))
    d = ImageDraw.Draw(bar)
    d.text((6, 3), text, font=font(15), fill=(20, 20, 20))
    if sub:
        d.text((6, 22), sub, font=font(11), fill=(80, 80, 80))
    return np.asarray(bar)[..., ::-1]


def resize_sq(img: np.ndarray, size: int) -> np.ndarray:
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def char_label(uid: str) -> str:
    m = re.match(r"([0-9A-F]{4})_", uid)
    return CHAR_LABEL.get(m.group(1), uid[:4]) if m else uid[:6]


def real_uid(syn_uid: str) -> Optional[str]:
    m = re.match(r"([0-9A-F]{4})_RealSVG_g(\d+)_", syn_uid)
    if not m:
        return None
    return f"U{m.group(1)}_real_v{int(m.group(2)):02d}"


def load_manifest() -> Tuple[List[str], Dict[str, Dict]]:
    m = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return m["eval_ids"], m["eval_info"]


def meta_len(path: Path) -> Dict[str, int]:
    out = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["id"]] = int(float(row["len_pix"]))
    return out


def build_stage2_grid(ids: List[str], info: Dict[str, Dict], sz: int = 160) -> Path:
    root = REPO / "eval/stage2_v12"
    rows = []
    for uid in sorted(ids):
        inp = cv2.imread(str(root / "png" / f"{uid}.png"))
        gt = cv2.imread(str(root / "gt200" / f"{uid}.png"))
        gt_big = cv2.resize(gt, (inp.shape[1], inp.shape[0]), interpolation=cv2.INTER_NEAREST)
        ov = overlay_missing(gt_big, inp)
        mk = mask_only(gt_big, inp)
        gt_t = resize_sq(gt_big, sz)
        cells = [resize_sq(x, sz) for x in (inp, ov, mk, gt_t)]
        bar = label_bar(sz * 4, char_label(uid), f"{uid}  {info[uid]['strategy']}")
        rows.append(np.vstack([bar, np.hstack(cells)]))
    header = label_bar(rows[0].shape[1], "stage2_v12", "列：输入 S_d | 红=缺失叠加 | 缺失 mask | GT gt200")
    fig = np.vstack([header] + rows)
    out = OUT / "stage2_v12_all_masks.png"
    cv2.imwrite(str(out), fig)
    return out


def build_stage2_by_char(ids: List[str], info: Dict[str, Dict], cols: int = 4, sz: int = 200) -> Path:
    root = REPO / "eval/stage2_v12"
    by_char: Dict[str, List[str]] = {}
    for uid in ids:
        by_char.setdefault(uid[:4], []).append(uid)
    panels = []
    for code in sorted(by_char):
        for uid in sorted(by_char[code]):
            inp = cv2.imread(str(root / "png" / f"{uid}.png"))
            gt = cv2.imread(str(root / "gt200" / f"{uid}.png"))
            gt_big = cv2.resize(gt, (inp.shape[1], inp.shape[0]), interpolation=cv2.INTER_NEAREST)
            ov = overlay_missing(gt_big, inp)
            panels.append(np.vstack([
                label_bar(sz * 2, f"{CHAR_LABEL.get(code, code)}  {uid}", info[uid]["strategy"]),
                np.hstack([resize_sq(inp, sz), resize_sq(ov, sz)]),
            ]))
    rows = []
    for i in range(0, len(panels), cols):
        chunk = panels[i : i + cols]
        w = max(p.shape[1] for p in chunk)
        rows.append(np.hstack([np.hstack([p, np.full((p.shape[0], w - p.shape[1], 3), 255, np.uint8)]) for p in chunk]))
    fig = np.vstack(rows)
    out = OUT / "stage2_v12_by_char_overlay.png"
    cv2.imwrite(str(out), fig)
    return out


def build_stage1_overlay(ids: List[str], info: Dict[str, Dict], which: str, sz: int = 180) -> Path:
    """stage1 输入上叠结构与 S_d 相同的残缺 mask（S_e vs S_d）。"""
    root = REPO / f"eval/stage1_{which}_v12"
    rows = []
    for uid in sorted(ids):
        inp = cv2.imread(str(root / "png" / f"{uid}.png"))
        se = cv2.imread(str(SRC / "S_e_label_flat/png" / f"{uid}.png"))
        sd = cv2.imread(str(SRC / "S_d_label_flat/png" / f"{uid}.png"))
        se = match_size(inp, se)
        sd = match_size(inp, sd)
        ov = overlay_missing(se, sd)
        # 叠到灰度输入上：只在缺失处 tint
        miss = ink(se) & ~ink(sd)
        blend = inp.astype(np.float32)
        tint = np.array([40, 50, 220], np.float32)
        blend[miss] = blend[miss] * 0.5 + tint * 0.5
        blend = np.clip(blend, 0, 255).astype(np.uint8)
        gt = cv2.imread(str(root / "gt200" / f"{uid}.png"))
        gt_b = cv2.resize(gt, (inp.shape[1], inp.shape[0]), interpolation=cv2.INTER_NEAREST)
        cells = [resize_sq(x, sz) for x in (inp, blend, resize_sq(ov, sz), gt_b)]
        rows.append(np.vstack([
            label_bar(sz * 4, uid, f"stage1_{which}  {info[uid].get('strategy', '')}"),
            np.hstack(cells),
        ]))
    header = label_bar(rows[0].shape[1], f"stage1_{which}_v12",
                       "列：stage1 输入 | 输入+结构缺失(红) | S_d 上缺失 | GT gt200")
    out = OUT / f"stage1_{which}_v12_masks.png"
    cv2.imwrite(str(out), np.vstack([header] + rows))
    return out


def build_synth_vs_real(ids: List[str], sz: int = 200) -> Path:
    pairs = []
    for uid in sorted(ids):
        ru = real_uid(uid)
        if not ru:
            continue
        sp, sg = REPO / "eval/stage2_v12/png" / f"{uid}.png", REPO / "eval/stage2_v12/gt200" / f"{uid}.png"
        rp = REAL_VT / "png" / f"{ru}.png"
        rg = REAL_VT / "gt200" / f"{ru}.png"
        if not (sp.exists() and rp.exists() and sg.exists() and rg.exists()):
            continue
        sinp, sgt = cv2.imread(str(sp)), cv2.imread(str(sg))
        sgt = cv2.resize(sgt, (sinp.shape[1], sinp.shape[0]), interpolation=cv2.INTER_NEAREST)
        rin, rgt = cv2.imread(str(rp)), cv2.imread(str(rg))
        rgt = cv2.resize(rgt, (rin.shape[1], rin.shape[0]), interpolation=cv2.INTER_NEAREST)
        pair = np.hstack([
            np.vstack([label_bar(sz * 2, f"V12 {char_label(uid)}", uid),
                       np.hstack([resize_sq(sinp, sz), resize_sq(overlay_missing(sgt, sinp), sz)])]),
            np.vstack([label_bar(sz * 2, "real31_2_vt", ru),
                       np.hstack([resize_sq(rin, sz), resize_sq(overlay_missing(rgt, rin), sz)])]),
        ])
        pairs.append(pair)
    if not pairs:
        raise RuntimeError("no synth/real pairs")
    cols = 3
    rows = [np.hstack(pairs[i : i + cols] + [np.full((pairs[0].shape[0], pairs[0].shape[1], 3), 255, np.uint8)] * (cols - len(pairs[i : i + cols])))
            for i in range(0, len(pairs), cols)]
    out = OUT / "stage2_v12_vs_real31_mask.png"
    cv2.imwrite(str(out), np.vstack(rows))
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ids, info = load_manifest()
    paths = {
        "stage2_all": build_stage2_grid(ids, info, sz=140),
        "stage2_by_char": build_stage2_by_char(ids, info, cols=4, sz=180),
        "stage1_old2new": build_stage1_overlay(ids, info, "old2new", sz=160),
        "stage1_old2old": build_stage1_overlay(ids, info, "old2old", sz=160),
        "vs_real": build_synth_vs_real(ids, sz=180),
    }
    readme = OUT / "README.txt"
    readme.write_text("V12 评测集残缺 mask\n\n" + "\n".join(f"{k}: {v}" for k, v in paths.items()) + "\n", encoding="utf-8")
    for k, v in paths.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()