#!/usr/bin/env python3
"""
重跑 code-complement 推理，并把 skeleton-CoT 中模型预测的骨架（以及补全段）落盘。

inference.py 默认只保存 completion/combined SVG 和 cot_viz.png，不保存骨架本身（cot_viz 里骨架是
填充渲染的，不是笔画折线），因此论文可视化里的“预测骨骼图”需要从 token 中解码。
本脚本以模块方式导入 inference.py（不改动它），包装 generate_candidates 以截获 skeleton/replacement
token，然后复用 inference.process_code_complement 的完整流程，参数与 scripts/eval_run.sh 的
complete 任务一致（--use-train-tokenizer --skeleton-cot --save-all-candidates --save-png --save-svg）。

输出:
  <output>/<id>_candidate_1_{completion,combined}.svg ...   与原评测同格式（便于对照一致性）
  <output>/cot/<id>.json    {"id", "status", "skeleton_svgs": [...], "replacement_svgs": [...], ...}
    status = ok（得到有效补全）/ fail（5 条采样序列均无有效补全；此时记录第一条序列的骨架）

--relax_valid：inference.py 的 is_valid_candidate 对 code-complement（subtype="image" → icon 阈值 252）会把
整图均值 >252 的小补全当成“空图”丢弃，导致 “Failed to generate valid SVG completion”。该选项只拒绝完全空白的渲染，
用于评估“生成失败”的真实原因。

用法（单卡 4090 即可，显存约 10GB）:
  CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID python scripts/dump_cot_skeleton.py \
      --weight output_stage2/<run>/best_model/model.safetensors \
      --test_dir eval/stage2_v12 --output eval_results/<tag>_skel/task2_complete
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
os.chdir(REPO)
sys.path.insert(0, str(REPO))

ap = argparse.ArgumentParser()
ap.add_argument("--weight", required=True)
ap.add_argument("--test_dir", default="eval/stage2_v12")
ap.add_argument("--output", required=True)
ap.add_argument("--base_model", default="/data/phd23_weiguang_zhang/works/svg/qwen25vl3b")
ap.add_argument("--config", default="./configs/config_code_complement.yaml")
ap.add_argument("--limit", type=int, default=0, help="只跑前 N 个样本（调试）")
ap.add_argument("--relax_valid", action="store_true",
                help="放宽 inference.is_valid_candidate 的“空图”判定：只拒绝完全空白的渲染。默认判定对 code-complement "
                     "(subtype='image' → icon 阈值 252) 会把墨迹很少的小补全（整图均值>252）当成空图丢弃")
opts = ap.parse_args()

sys.argv = [
    "inference.py", "--config", opts.config, "--task", "code-complement",
    "--input", opts.test_dir, "--output", opts.output,
    "--model-path", opts.base_model, "--weight-path", opts.weight,
    "--save-svg", "--save-png", "--save-all-candidates",
    "--use-train-tokenizer", "--skeleton-cot",
]

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import inference as inf  # noqa: E402

args = inf.parse_args()
cot_dir = Path(opts.output) / "cot"
cot_dir.mkdir(parents=True, exist_ok=True)

_orig_extract = inf.extract_skeleton_and_replacement_sections
_orig_generate = inf.generate_candidates
_seen = []          # 当前样本里各条采样序列的 (skeleton_secs, replacement_secs)
_current_id = {"id": None}


def _extract(ids):
    skel, repl = _orig_extract(ids)
    _seen.append((skel, repl))
    return skel, repl


def _decode(secs):
    out = []
    for toks in secs:
        svg, _ = inf.decode_token_ids_to_svg(toks)
        out.append(svg)
    return out


def _generate(*a, **kw):
    _seen.clear()
    cands, meta = _orig_generate(*a, **kw)
    if cands and cands[0].get("cot_sections"):
        secs, status = cands[0]["cot_sections"], "ok"
        skel, repl = secs["skeleton"], secs["replacement"]
    elif _seen:
        (skel, repl), status = _seen[0], "fail"
    else:
        skel, repl, status = [], [], "fail"
    rec = {
        "id": _current_id["id"],
        "status": status,
        "n_sequences_tried": len(_seen),
        "n_skeleton_sections": len(skel),
        "n_replacement_sections": len(repl),
        "skeleton_svgs": _decode(skel),
        "replacement_svgs": _decode(repl),
    }
    (cot_dir / f"{_current_id['id']}.json").write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    return cands, meta


_orig_find = inf.find_code_complement_samples


def _find(path):
    samples = _orig_find(path)
    if opts.limit:
        samples = samples[:opts.limit]
    return samples


_orig_prepare = inf.prepare_code_complement_inputs


def _prepare(svg_path, image, **kw):
    _current_id["id"] = Path(svg_path).stem
    return _orig_prepare(svg_path, image, **kw)


def _relaxed_valid(svg_str, img, subtype="illustration"):
    if not svg_str or len(svg_str) < inf.MIN_SVG_LENGTH:
        return False, "too_short"
    if "<svg" not in svg_str:
        return False, "no_svg_tag"
    if img is None:
        return False, "render_failed"
    if np.array(img).min() >= 255:
        return False, "empty_image"
    return True, "ok"


if opts.relax_valid:
    inf.is_valid_candidate = _relaxed_valid
inf.extract_skeleton_and_replacement_sections = _extract
inf.generate_candidates = _generate
inf.find_code_complement_samples = _find
inf.prepare_code_complement_inputs = _prepare

max_pix_len = max(args.max_length, inf.MAX_MAX_LENGTH)
inf.load_models(
    args.model_size, args.weight_path, args.model_path,
    use_train_tokenizer=args.use_train_tokenizer,
    tokenization_config_path=args.tokenization_config,
    max_pix_len=max_pix_len,
)
inf.process_code_complement(args)
print("Done!")
