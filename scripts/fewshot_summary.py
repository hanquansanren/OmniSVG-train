#!/usr/bin/env python3
"""
few-shot 补全实验汇总：按 split.json 把 complete_per_sample.csv 分成 seen / unseen 两组求均值。

用法:
  python scripts/fewshot_summary.py \
      --run 4shot:eval_results/real31_2_vt_omnisvg_stage2v9_4shot_..._step_400:/data/.../stage2_real_v9_4shot/split.json \
      --run ... [--baseline eval_results/<do-nothing 结果目录>]

每个 --run 为 "名称:评测结果目录:split.json"。评测结果目录下自动找 task2_complete/metrics_cand1_overlay/complete_per_sample.csv。
--baseline 给出时，额外打印同一分组下"不补全"（partial 原样）的指标作参照；
再给 --reject_tokens N 时，输出 token 数 >= N（撞上生成上限的失控样本）按"不补全"计分。
"""

import argparse
import json
from pathlib import Path

import pandas as pd

METRICS = ("ssim", "lpips", "mse")


def per_sample_csv(eval_dir: str) -> Path:
    p = Path(eval_dir)
    if p.is_file():
        return p
    hits = sorted(p.glob("task2_complete/metrics_cand*_overlay/complete_per_sample.csv"))
    if not hits:
        raise FileNotFoundError(f"{eval_dir} 下没有 complete_per_sample.csv")
    return hits[0]


def group_means(df: pd.DataFrame, ids) -> dict:
    sub = df[df["id"].isin(ids)]
    out = {m: sub[m].mean() for m in METRICS}
    out["n"] = len(sub)
    out["ok"] = int((sub["status"] == "ok").sum()) if "status" in sub else len(sub)
    return out


def fmt(g: dict) -> str:
    if not g or g["n"] == 0:
        return f"{'-':>8}{'-':>8}{'-':>9}{'':>8}"
    return f"{g['ssim']:8.4f}{g['lpips']:8.4f}{g['mse']:9.5f}{g['ok']:>4}/{g['n']:<3}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="名称:评测结果目录:split.json")
    ap.add_argument("--baseline", default=None, help="不补全基线的 per-sample csv 或评测目录")
    ap.add_argument("--reject_tokens", type=int, default=0, help="token 数 >= 该值的样本回退为不补全（需 --baseline）")
    args = ap.parse_args()

    base = pd.read_csv(per_sample_csv(args.baseline)) if args.baseline else None
    head = f"{'SSIM':>8}{'LPIPS':>8}{'MSE':>9}{'ok/n':>8}"
    print(f"{'':28}{'seen':^33}{'unseen':^33}")
    print(f"{'run':28}{head}{head}")
    for spec in args.run:
        name, eval_dir, split_path = spec.split(":", 2)
        split = json.loads(Path(split_path).read_text())
        df = pd.read_csv(per_sample_csv(eval_dir))
        if args.reject_tokens and base is not None:
            df = df.merge(base[["id", *METRICS]], on="id", suffixes=("", "_base"))
            rej = df["output_tokens"].fillna(0) >= args.reject_tokens
            for m in METRICS:
                df.loc[rej, m] = df.loc[rej, m + "_base"]
            df.loc[rej, "status"] = "rejected"
        print(f"{name:28}{fmt(group_means(df, split['seen']))}{fmt(group_means(df, split['unseen']))}")
        if base is not None:
            print(f"{'  (不补全)':26}{fmt(group_means(base, split['seen']))}{fmt(group_means(base, split['unseen']))}")


if __name__ == "__main__":
    main()
