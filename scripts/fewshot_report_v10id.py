#!/usr/bin/env python3
"""
在 stage2_v10id（40 个字形 × 2 个 v10 残缺变体，identity 位姿）上汇总 few-shot 补全实验，写 logs/fewshot_v10id_summary.md。

k-shot 的 seen 定义与训练集一致：每个字按字形编号排序后的前 k 个字形（5E72 为 g05~g08）。
每个 run 列出全部已评测的 checkpoint；"不补全"与 step_330000（0-shot）作为基线。
每格为 SSIM↑ / LPIPS↓ / MSE↓，生成失败的样本按不补全计分（评测本身的 fallback 策略）。
"""

import re
from pathlib import Path

import pandas as pd

from fewshot_summary import group_means, per_sample_csv

REPO = Path(__file__).resolve().parent.parent
TAG = "stage2_v10id"
ZERO_SHOT = REPO / f"eval_results/{TAG}_svg_step_330000"
BASELINE = REPO / f"eval_results/donothing_{TAG}"
RUNS = [
    (4, "v10_4shot", "omnisvg_stage2v10_4shot_4b_a6000_20261109_100249"),
]


def queue_runs():
    """logs/fewshot_queue_runs.tsv 中名称形如 v10r_{k}shot 的 run（同名取最后一次）。"""
    runs = {}
    tsv = REPO / "logs" / "fewshot_queue_runs.tsv"
    if tsv.exists():
        for line in tsv.read_text().splitlines():
            parts = line.split("\t")
            m = re.fullmatch(r"v10r_(\d)shot", parts[0])
            if m and len(parts) >= 2:
                runs[parts[0]] = (int(m.group(1)), parts[0], Path(parts[1]).name)
    return list(runs.values())


def glyph_key(sample_id: str):
    c, g = re.match(r"([0-9A-F]+)_.*_g(\d+)_v\d+", sample_id).groups()
    return c, int(g)


def splits(ids):
    glyphs = {}
    for i in ids:
        c, g = glyph_key(i)
        glyphs.setdefault(c, set()).add(g)
    rank = {(c, g): r + 1 for c, gs in glyphs.items() for r, g in enumerate(sorted(gs))}

    def k_split(k):
        seen = [i for i in ids if rank[glyph_key(i)] <= k]
        return seen, [i for i in ids if rank[glyph_key(i)] > k]

    return k_split


def ckpt_order(name: str):
    m = re.search(r"step_(\d+)$", name)
    return (0, int(m.group(1))) if m else (1, 0)


def cell(g):
    if not g or g["n"] == 0:
        return "-"
    return f"{g['ssim']:.4f} / {g['lpips']:.4f} / {g['mse']:.5f}"


def row(label, ckpt, df, seen, unseen):
    ok = int((df["status"] == "ok").sum()) if "status" in df else "-"
    return (f"| {label} | {ckpt} | {ok}/{len(df)} | {cell(group_means(df, seen))} | "
            f"{cell(group_means(df, unseen))} | {cell(group_means(df, df['id']))} |")


def metric_triplet(g):
    if not g or g["n"] == 0:
        return "-", "-", "-"
    return f"{g['ssim']:.4f}", f"{g['lpips']:.4f}", f"{g['mse']:.5f}"


SHOT_NOTES = {
    1: ("训 10×1×20", "测 10×1×2", "测剩下 3 个字形/字 10×3×2"),
    2: ("训 10×2×20", "测 10×2×2", "测剩下 2 个字形/字 10×2×2"),
    3: ("训 10×3×20", "测 10×3×2", "测剩下 1 个字形/字 10×1×2"),
    4: ("训 10×4×20", "测 10×4×2", "—"),
}


def final_ckpt_df(project: str):
    evs = sorted(REPO.glob(f"eval_results/{TAG}_{project}_*"), key=lambda p: ckpt_order(p.name))
    steps = [p for p in evs if re.search(r"step_\d+$", p.name)]
    if steps:
        return pd.read_csv(per_sample_csv(str(steps[-1]))), steps[-1].name[len(f"{TAG}_{project}_"):]
    for p in evs:
        if p.name.endswith("best_model"):
            return pd.read_csv(per_sample_csv(str(p))), "best_model"
    return None, None


def group_medians(df: pd.DataFrame, ids) -> dict:
    sub = df[df["id"].isin(ids)]
    out = {m: sub[m].median() for m in ("ssim", "lpips", "mse")}
    out["n"] = len(sub)
    return out


def compact_summary_table(base, zero, runs, agg=group_means, title="主表（最终 checkpoint）", note=""):
    """主表：每行一种设置；seen/unseen 按该行 k-shot 划分，agg 决定组内取均值还是中位数。"""
    ids = base["id"].tolist()
    k_split = splits(ids)
    run_by_k = {k: (name, proj) for k, name, proj in runs}

    lines = [
        f"## {title}",
        "",
        "每字 4 个字形、每字形 2 个 v10 残缺变体；seen = 微调时见过的字形，unseen = 同字未见字形。",
        "",
        "不补全 / 0-shot 没有微调数据，80 个样本全部记为 unseen；k-shot 微调行按对应 k 划分。" + note,
        "",
        "| 设置 | 数据 | seen SSIM | seen LPIPS | seen MSE | unseen SSIM | unseen LPIPS | unseen MSE |",
        "|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]

    def append_row(label, note_train, note_test, df, k):
        seen, unseen = k_split(k) if k else ([], ids)
        gs, gl, gm = metric_triplet(agg(df, seen)) if seen else ("—", "—", "—")
        us, ul, um = metric_triplet(agg(df, unseen)) if unseen else ("—", "—", "—")
        data = f"{note_train}；{note_test}"
        lines.append(
            f"| {label} | {data} | {gs} | {gl} | {gm} | {us} | {ul} | {um} |"
        )

    append_row("不补全", "—", "测 80", base, 0)
    if zero is not None:
        append_row("0-shot", "—", "测 80（step_330000）", zero, 0)
    for k in (1, 2, 3, 4):
        tr, te_seen, te_unseen = SHOT_NOTES[k]
        note_test = f"{te_seen}；unseen {te_unseen}"
        if k not in run_by_k:
            continue
        _, project = run_by_k[k]
        df, ckpt = final_ckpt_df(project)
        if df is None:
            continue
        append_row(f"{k}-shot", tr, f"{note_test}（{ckpt}）", df, k)

    lines.append("")
    return lines


def main():
    base = pd.read_csv(per_sample_csv(str(BASELINE)))
    try:
        zero = pd.read_csv(per_sample_csv(str(ZERO_SHOT)))
    except FileNotFoundError:
        zero = None
    k_split = splits(base["id"].tolist())
    runs = sorted(RUNS + queue_runs())
    out = ["# stage2_v10id few-shot 补全汇总", "",
           "每格为 SSIM↑ / LPIPS↓ / MSE↓；seen = 每字前 k 个字形（与训练集一致），生成失败按不补全计分。", ""]
    out += compact_summary_table(base, zero, runs)
    out += compact_summary_table(
        base, zero, runs, agg=group_medians, title="主表（最终 checkpoint，中位数）",
        note="每格为组内各样本指标的中位数，不受少数补全失败的极端样本影响。")
    for k in (1, 2, 3, 4):
        seen, unseen = k_split(k)
        out += [f"## {k}-shot（seen {len(seen)} / unseen {len(unseen)}）", "",
                "| 方法 | ckpt | 生成数 | seen | unseen | 全部 |", "|---|---|---|---|---|---|",
                row("不补全", "-", base, seen, unseen)]
        if zero is not None:
            out.append(row("0-shot（step_330000）", "-", zero, seen, unseen))
        for rk, name, project in runs:
            if rk != k:
                continue
            for ev in sorted(REPO.glob(f"eval_results/{TAG}_{project}_*"), key=lambda p: ckpt_order(p.name)):
                try:
                    df = pd.read_csv(per_sample_csv(str(ev)))
                except FileNotFoundError:
                    continue
                out.append(row(name, ev.name[len(f"{TAG}_{project}_"):], df, seen, unseen))
        out.append("")
    (REPO / "logs" / "fewshot_v10id_summary.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
