"""Build eval/stage2_fzcao_v12val: stage-2 completion on FZCao glyphs with V12 damage, never trained on.

Same ids as eval/stage1_o2n_fzcao_v12val (60 FZCao characters), taken from the val split of the V12
FZCaoQBLSJW S_d_label_flat data. Together with eval/stage2_v12 (real glyphs, V12 damage) and
eval/real31_2_vt (real glyphs, real damage) it separates the glyph-style gap from the damage gap.

  python scripts/build_eval_stage2_fzcao_v12val.py [--overwrite]
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_eval_sets import build_task2  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = "/data/phd23_weiguang_zhang/works/svg/noisy_stage_v12_FZCaoQBLSJW/S_d_label_flat"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=os.path.join(REPO, "eval/stage1_o2n_fzcao_v12val/test_meta.csv"))
    ap.add_argument("--out", default=os.path.join(REPO, "eval/stage2_fzcao_v12val"))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(os.path.join(SRC, "val_meta.csv"))))
    val_ids = {r["id"] for r in rows}
    ref_ids = [r["id"] for r in csv.DictReader(open(args.ref))]
    ids = [i for i in ref_ids if i in val_ids]
    print(f"{len(ids)}/{len(ref_ids)} stage-1 ids are in the S_d val split")
    build_task2(args.out, ids, rows, SRC, args.overwrite, dry_run=False)
    print("built", args.out)


if __name__ == "__main__":
    main()
