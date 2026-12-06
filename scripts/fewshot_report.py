#!/usr/bin/env python3
"""
汇总 few-shot 补全实验：对每个 run 的每个 checkpoint，在 real31_2 / real31_2_vt 上按 split.json 分 seen / unseen
求 SSIM / LPIPS / MSE（原始结果，以及 token 撞上限的样本回退为不补全后的结果），写 logs/fewshot_summary.md。

run 来源：logs/fewshot_queue_runs.tsv（fewshot_queue*.sh 写入）+ 下方 EXTRA_RUNS。
数据目录下没有 split.json 的 run（如不含测试字的字体预训练）视为 0-shot，全部测试样本记为 unseen。
"""

import json
import re
from pathlib import Path

import pandas as pd

from fewshot_summary import METRICS, group_means, per_sample_csv

REPO = Path(__file__).resolve().parent.parent
SVG = Path("/data/phd23_weiguang_zhang/works/svg")
TAGS = ("real31_2", "real31_2_vt")
REJECT_TOKENS = 2040
EXTRA_RUNS = [
    ("v9_4shot", "output_stage2/omnisvg_stage2v9_4shot_4b_a6000_20261109_083519", SVG / "stage2_real_v9_4shot"),
    ("v10_4shot", "output_stage2/omnisvg_stage2v10_4shot_4b_a6000_20261109_100249", SVG / "stage2_real_v10_4shot"),
]


def load_runs():
    runs = list(EXTRA_RUNS)
    tsv = REPO / "logs" / "fewshot_queue_runs.tsv"
    if tsv.exists():
        for line in tsv.read_text().splitlines():
            parts = line.split("\t")
            if len(parts) >= 3:
                runs.append((parts[0], parts[1], Path(parts[2])))
    return runs


def ckpt_order(name: str):
    m = re.search(r"step_(\d+)$", name)
    return (0, int(m.group(1))) if m else (1, 0)


def with_reject(df: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    df = df.merge(base[["id", *METRICS]], on="id", suffixes=("", "_base"))
    tokens = df["output_tokens"] if "output_tokens" in df else pd.Series(0, index=df.index)
    rej = tokens.fillna(0) >= REJECT_TOKENS
    for m in METRICS:
        df.loc[rej, m] = df.loc[rej, m + "_base"]
    df.loc[rej, "status"] = "rejected"
    return df


def cell(g):
    if not g or g["n"] == 0:
        return "-"
    return f"{g['ssim']:.4f} / {g['lpips']:.4f} / {g['mse']:.5f}"


def main():
    out = ["# few-shot 补全实验汇总", "",
           f"每格为 SSIM↑ / LPIPS↓ / MSE↓；“回退”指输出 token ≥ {REJECT_TOKENS}（撞上生成上限）的样本按不补全计分。", ""]
    for tag in TAGS:
        base = pd.read_csv(per_sample_csv(str(REPO / f"eval_results/donothing_{tag}")))
        out += [f"## {tag}", "",
                "| run | ckpt | 生成数 | seen 原始 (SSIM / LPIPS / MSE) | unseen 原始 | seen 回退 | unseen 回退 |",
                "|---|---|---|---|---|---|---|"]
        for name, run_dir, data_dir in load_runs():
            split_path = Path(data_dir) / "split.json"
            if split_path.exists():
                split = json.loads(split_path.read_text())
            else:
                split = {"seen": [], "unseen": base["id"].tolist()}
            project = Path(run_dir).name
            evals = sorted(REPO.glob(f"eval_results/{tag}_{project}_*"), key=lambda p: ckpt_order(p.name))
            for ev in evals:
                try:
                    df = pd.read_csv(per_sample_csv(str(ev)))
                except FileNotFoundError:
                    continue
                ckpt = ev.name[len(f"{tag}_{project}_"):]
                rej = with_reject(df, base)
                ok = int((df["status"] == "ok").sum())
                out.append(f"| {name} | {ckpt} | {ok}/{len(df)} | {cell(group_means(df, split['seen']))} | "
                           f"{cell(group_means(df, split['unseen']))} | {cell(group_means(rej, split['seen']))} | "
                           f"{cell(group_means(rej, split['unseen']))} |")
        for k in (1, 2, 3, 4):
            split_path = SVG / f"stage2_real_v10_{k}shot" / "split.json"
            if split_path.exists():
                split = json.loads(split_path.read_text())
                out.append(f"| 不补全（{k}-shot 划分） | - | - | {cell(group_means(base, split['seen']))} | "
                           f"{cell(group_means(base, split['unseen']))} | | |")
        out.append("")
    (REPO / "logs" / "fewshot_summary.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
