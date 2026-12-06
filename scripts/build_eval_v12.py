#!/usr/bin/env python3
"""从 V12 合成数据中分层抽样出评测集（真实字形 + 合成退化，仅作诊断用，不进论文）。

输出（格式与 prepare_eval_sets.py 的现有评测集一致）:
  eval/stage2_v12/            png  svg  json  gt200  test_meta.csv      stage2 补全（输入 S_d）
  eval/stage1_old2old_v12/    png  svg1  gt200  test_meta.csv          stage1 old2old（GT=S_j，含小孔/毛边）
  eval/stage1_old2new_v12/    png  svg2  gt200  test_meta.csv          stage1 old2new（GT=S_d，去除小孔/毛边）
  eval/v12_eval_manifest.json   抽中样本及其退化标记 + 其余样本（可作训练）的 id，避免泄漏

抽样：每个字形（如 4ED8_RealSVG_g01）取 --per-glyph 个变体，固定 seed；
对多个种子逐个检查覆盖（10 种擦除策略、裂缝、三种小孔/毛边模式、淡墨残留），取第一个满足的。

用法（需 cairosvg，用 omni_test 环境）:
  python scripts/build_eval_v12.py --overwrite
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from collections import Counter, defaultdict
from typing import Dict, List

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
import prepare_eval_sets as P  # noqa: E402

SRC_ROOT = (
    "/data/phd23_weiguang_zhang/works/svg_generation/phd23_weiguang_zhang_3/"
    "noisy_stage_real_v12/RealSVG"
)
MAX_LEN = 2048 + 1524 - 50  # 与合成数据的超长判定一致


def read_rows(src: str) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for name in ("train_meta.csv", "val_meta.csv"):
        with open(os.path.join(src, name), encoding="utf-8") as f:
            rows += list(csv.DictReader(f))
    return rows


def glyph_of(uid: str) -> str:
    return uid.rsplit("_v", 1)[0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=SRC_ROOT)
    ap.add_argument("--eval_root", default=os.path.join(REPO_ROOT, "eval"))
    ap.add_argument("--per-glyph", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="v12")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    src_d = os.path.join(args.src, "S_d_label_flat")
    src_old = os.path.join(args.src, "stage1_old2old")
    src_new = os.path.join(args.src, "stage1_old2new")
    rows_d, rows_old, rows_new = read_rows(src_d), read_rows(src_old), read_rows(src_new)

    len_of = {}
    for rows in (rows_d, rows_old, rows_new):
        for r in rows:
            len_of.setdefault(r["id"], []).append(int(float(r["len_pix"])))
    manifest = json.load(open(os.path.join(args.src, "sd_strategy_manifest.json"), encoding="utf-8"))

    info: Dict[str, Dict] = {}
    for c in manifest["chars"].values():
        for uid, strat in c["variants"].items():
            info[uid] = {
                "strategy": strat,
                "crack": uid in c.get("sd_crack", []),
                "rough": c.get("s_j_rough", {}).get(uid),
                "residual": c.get("s_f_residual", {}).get(uid),
            }

    def valid(uid: str) -> bool:
        return (
            uid in info
            and max(len_of[uid]) <= MAX_LEN
            and P.valid_complete(uid, src_d)
            and P.valid_img2svg_old(uid, src_old, src_new)
        )

    by_glyph: Dict[str, List[str]] = defaultdict(list)
    for r in rows_d:
        if valid(r["id"]):
            by_glyph[glyph_of(r["id"])].append(r["id"])
    glyphs = sorted(by_glyph)
    n_strat = len(manifest["strategies"])

    def coverage_ok(ids: List[str]) -> bool:
        ii = [info[u] for u in ids]
        rough = Counter(i["rough"] for i in ii if i["rough"])
        return (
            len({i["strategy"] for i in ii}) == n_strat
            and sum(i["crack"] for i in ii) >= max(3, round(0.06 * len(ids)))
            and all(rough[m] >= max(3, round(0.06 * len(ids))) for m in ("holes", "ragged", "holes+ragged"))
            and sum(i["residual"] is not None for i in ii) >= round(0.3 * len(ids))
        )

    picked: List[str] = []
    seed_used = None
    for k in range(200):
        rng = random.Random(args.seed + k)
        cand: List[str] = []
        for g in glyphs:
            cand += rng.sample(by_glyph[g], min(args.per_glyph, len(by_glyph[g])))
        cand.sort()
        if coverage_ok(cand):
            picked, seed_used = cand, args.seed + k
            break
    if not picked:
        raise SystemExit("200 个种子内未找到满足覆盖要求的抽样，请放宽 coverage_ok 或增大 --per-glyph")

    out_s2 = os.path.join(args.eval_root, f"stage2_{args.tag}")
    out_s1o = os.path.join(args.eval_root, f"stage1_old2old_{args.tag}")
    out_s1n = os.path.join(args.eval_root, f"stage1_old2new_{args.tag}")
    P.build_task2(out_s2, picked, rows_d, src_d, args.overwrite, False)
    P.build_task1_1(out_s1o, picked, rows_old, src_old, args.overwrite, False)
    P.build_task1_2(out_s1n, picked, rows_new, src_new, args.overwrite, False)

    picked_set = set(picked)
    rest = sorted(r["id"] for r in rows_d if r["id"] not in picked_set)
    payload = {
        "source": args.src,
        "seed": seed_used,
        "per_glyph": args.per_glyph,
        "num_eval": len(picked),
        "num_rest": len(rest),
        "outputs": {"stage2": out_s2, "stage1_old2old": out_s1o, "stage1_old2new": out_s1n},
        "eval_ids": picked,
        "eval_info": {u: info[u] for u in picked},
        "rest_ids": rest,
    }
    P.write_manifest(os.path.join(args.eval_root, f"{args.tag}_eval_manifest.json"), payload)

    ii = [info[u] for u in picked]
    print(f"选中 {len(picked)} 条（seed={seed_used}），其余 {len(rest)} 条；字形 {len(glyphs)} 个，汉字 {len({u[:4] for u in picked})} 个")
    print("策略覆盖:", dict(Counter(i["strategy"] for i in ii)))
    print("裂缝:", sum(i["crack"] for i in ii), " 小孔/毛边:", dict(Counter(i["rough"] for i in ii if i["rough"])),
          " 淡墨残留:", sum(i["residual"] is not None for i in ii))
    for name, d in (("stage2", out_s2), ("stage1_old2old", out_s1o), ("stage1_old2new", out_s1n)):
        v = [int(float(r["len_pix"])) for r in csv.DictReader(open(os.path.join(d, "test_meta.csv")))]
        print(f"{name}: {len(v)} 条, len_pix 中位 {sorted(v)[len(v)//2]}, 最大 {max(v)}")


if __name__ == "__main__":
    main()
