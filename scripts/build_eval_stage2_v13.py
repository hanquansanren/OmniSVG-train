#!/usr/bin/env python3
"""从 V13 RealSVG stage2-only 合成数据中分层抽样出二阶段诊断评测集与无泄漏训练备选集。

输出:
  eval/stage2_v13/                      png  svg  json  gt200  test_meta.csv
  eval/v13_eval_manifest.json             抽中样本及其策略标记 + 其余样本 id
  /data/phd23_weiguang_zhang/works/svg/stage2_real_v13_noeval/
                                          png  svg  json  train_meta.csv  val_meta.csv（严格剔除 eval_ids）

用法（需 cairosvg，用 omni_test 环境）:
  python scripts/build_eval_stage2_v13.py --overwrite
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from typing import Dict, List

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
import prepare_eval_sets as P  # noqa: E402

SRC_ROOT = (
    "/data/phd23_weiguang_zhang/works/svg_generation/phd23_weiguang_zhang_3/"
    "noisy_stage_real_v13/RealSVG"
)
DEFAULT_NOEVAL_DIR = "/data/phd23_weiguang_zhang/works/svg/stage2_real_v13_noeval"
MAX_LEN = 2048 + 1524 - 50


def read_split_rows(src: str, filename: str) -> List[Dict[str, str]]:
    with open(os.path.join(src, filename), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def glyph_of(uid: str) -> str:
    return uid.rsplit("_v", 1)[0]


def build_noeval_train_dir(
    src_d: str,
    out_dir: str,
    rest_ids_set: set[str],
    overwrite: bool,
) -> tuple[int, int]:
    P.ensure_empty_dir(out_dir, overwrite)
    for sub in ("png", "svg", "json"):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)

    counts = {}
    for split in ("train_meta.csv", "val_meta.csv"):
        rows = read_split_rows(src_d, split)
        fieldnames = list(rows[0].keys()) if rows else ["id", "len_pix"]
        kept = [r for r in rows if r["id"] in rest_ids_set]
        for r in kept:
            uid = r["id"]
            for sub, ext in (("png", ".png"), ("svg", ".svg"), ("json", ".json")):
                src_f = os.path.join(src_d, sub, uid + ext)
                dst_f = os.path.join(out_dir, sub, uid + ext)
                if os.path.isfile(src_f) and not os.path.exists(dst_f):
                    shutil.copy2(src_f, dst_f)
        P.write_test_meta(os.path.join(out_dir, split), fieldnames, kept)
        counts[split] = len(kept)
    return counts["train_meta.csv"], counts["val_meta.csv"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=SRC_ROOT)
    ap.add_argument("--eval_root", default=os.path.join(REPO_ROOT, "eval"))
    ap.add_argument("--noeval_dir", default=DEFAULT_NOEVAL_DIR)
    ap.add_argument("--per-glyph", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="v13")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    src_d = os.path.join(args.src, "S_d_label_flat")
    train_rows = read_split_rows(src_d, "train_meta.csv")
    val_rows = read_split_rows(src_d, "val_meta.csv")
    rows_d = train_rows + val_rows
    len_of = {r["id"]: int(float(r["len_pix"])) for r in rows_d}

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
        return uid in info and len_of[uid] <= MAX_LEN and P.valid_complete(uid, src_d)

    by_glyph: Dict[str, List[str]] = defaultdict(list)
    for r in rows_d:
        if valid(r["id"]):
            by_glyph[glyph_of(r["id"])].append(r["id"])
    glyphs = sorted(by_glyph)
    n_strat = len(manifest["strategies"])

    def coverage_ok(ids: List[str]) -> bool:
        ii = [info[u] for u in ids]
        return len({i["strategy"] for i in ii}) == n_strat and sum(i["crack"] for i in ii) >= max(3, round(0.03 * len(ids)))

    picked: List[str] = []
    seed_used = None
    for k in range(300):
        rng = random.Random(args.seed + k)
        cand: List[str] = []
        for g in glyphs:
            cand += rng.sample(by_glyph[g], min(args.per_glyph, len(by_glyph[g])))
        cand.sort()
        if coverage_ok(cand):
            picked, seed_used = cand, args.seed + k
            break
    if not picked:
        raise SystemExit("300 个种子内未找到满足全部策略+裂缝覆盖的抽样")

    out_s2 = os.path.join(args.eval_root, f"stage2_{args.tag}")
    P.build_task2(out_s2, picked, rows_d, src_d, args.overwrite, False)

    picked_set = set(picked)
    rest = sorted(r["id"] for r in rows_d if r["id"] not in picked_set)
    rest_set = set(rest)
    assert not (picked_set & rest_set), "eval_ids and rest_ids overlap!"

    n_tr, n_va = build_noeval_train_dir(src_d, args.noeval_dir, rest_set, args.overwrite)

    payload = {
        "source": args.src,
        "seed": seed_used,
        "per_glyph": args.per_glyph,
        "num_eval": len(picked),
        "num_rest": len(rest),
        "outputs": {"stage2": out_s2, "noeval": args.noeval_dir},
        "eval_ids": picked,
        "eval_info": {u: info[u] for u in picked},
        "rest_ids": rest,
    }
    manifest_path = os.path.join(args.eval_root, f"{args.tag}_eval_manifest.json")
    P.write_manifest(manifest_path, payload)

    ii = [info[u] for u in picked]
    v = [int(float(r["len_pix"])) for r in csv.DictReader(open(os.path.join(out_s2, "test_meta.csv")))]
    print(f"选中 {len(picked)} 条（seed={seed_used}），其余 {len(rest)} 条（train={n_tr}, val={n_va} -> {args.noeval_dir}）")
    print("策略覆盖:", dict(Counter(i["strategy"] for i in ii)))
    print("裂缝:", sum(i["crack"] for i in ii), f"stage2 len_pix 中位 {sorted(v)[len(v)//2]}, 最大 {max(v)}")


if __name__ == "__main__":
    main()
