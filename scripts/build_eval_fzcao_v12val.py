"""Build eval/stage1_o2n_fzcao_v12val: the V12 counterpart of eval/eval_task1_2.

Same 60 characters as eval_task1_2 (FZCaoQBLSJW, V6 degradation), but each sample is taken from the
val split of the V12 FZCaoQBLSJW stage1_old2new data, so none of them was seen in V12 training.

  python scripts/build_eval_fzcao_v12val.py [--overwrite]
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_eval_sets import build_task1_2  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = "/data/phd23_weiguang_zhang/works/svg/noisy_stage_v12_FZCaoQBLSJW/stage1_old2new"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=os.path.join(REPO, "eval/eval_task1_2/test_meta.csv"))
    ap.add_argument("--out", default=os.path.join(REPO, "eval/stage1_o2n_fzcao_v12val"))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(os.path.join(SRC, "val_meta.csv"))))
    by_char = {}
    for r in sorted(rows, key=lambda r: r["id"]):
        by_char.setdefault(r["id"].split("_")[0], r["id"])
    chars = [r["id"].split("_")[0] for r in csv.DictReader(open(args.ref))]
    ids = [by_char[c] for c in chars if c in by_char]
    print(f"{len(ids)}/{len(chars)} characters have a V12 val sample")
    build_task1_2(args.out, ids, rows, SRC, args.overwrite, dry_run=False)
    print("built", args.out)


if __name__ == "__main__":
    main()
