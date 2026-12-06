"""
Teacher-forced loss of several checkpoints on separate data subsets, to tell
apart "augmentation/mixing makes the task harder" from "the model is not learning".

  CUDA_VISIBLE_DEVICES=1 python scripts/diag_subset_loss.py --ckpts a.safetensors b.safetensors --n 48
"""

import argparse
import os
import sys

import numpy as np
import torch
from accelerate import Accelerator
from torch.utils.data import Subset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from transformers import AutoProcessor, AutoTokenizer  # noqa: E402

from train import create_collate_fn, compute_task_specific_losses, load_model, process_mixed_batch  # noqa: E402
from utils import OmniSVGDataset, create_dataloader  # noqa: E402
from utils.config import OmniSVGConfig  # noqa: E402

REAL = "/data/phd23_weiguang_zhang/works/svg/stage1_old2new_real"
MIX = "/data/phd23_weiguang_zhang/works/svg_generation/phd23_weiguang_zhang_3/noisy_stage3/FZCaoQBLSJW/stage1_old2new"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--config", default="train_config_zhuan_a6000_aug.yaml")
    ap.add_argument("--config_dir", default="./configs")
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--subsets", nargs="*", default=None, help="restrict to these subset names")
    args = ap.parse_args()

    config = OmniSVGConfig(config_dir=args.config_dir, train_file=args.config, model_size="4B")
    tc = config.training
    accelerator = Accelerator()
    tokenizer = AutoTokenizer.from_pretrained(config.base_model_path, padding_side="left")
    processor = AutoProcessor.from_pretrained(config.base_model_path, padding_side="left", use_fast=True)
    processor.tokenizer.padding_side = "left"

    def ds(root, meta, augment):
        d = OmniSVGDataset(meta_file=f"{root}/{meta}", svg_folder=f"{root}/svg", png_folder=f"{root}/png",
                           max_len=tc.max_seq_length, text_len=tc.text_max_length, tokenizer=tokenizer,
                           processor=processor, token_config=config.tokenization, train_config=tc,
                           target_image_size=tc.target_image_size, augment=augment)
        idx = np.random.default_rng(0).choice(len(d), min(args.n, len(d)), replace=False)
        return Subset(d, sorted(idx.tolist()))

    subsets = {
        "real_train_clean": ds(REAL, "train_meta.csv", False),
        "real_train_aug": ds(REAL, "train_meta.csv", True),
        "real_val_clean": ds(REAL, "val_meta.csv", False),
        "mix_train_clean": ds(MIX, "train_meta.csv", False),
        "mix_train_aug": ds(MIX, "train_meta.csv", True),
        "mix_val_clean": ds(MIX, "val_meta.csv", False),
    }
    if args.subsets:
        subsets = {k: v for k, v in subsets.items() if k in args.subsets}
    collate = create_collate_fn(processor, text_len=tc.text_max_length, text_only_ratio=0.0,
                                code_complement_ratio=tc.code_complement_ratio)

    results = {}
    for ck in args.ckpts:
        np.random.seed(0)
        model = load_model(model_size="4B", pix_len=tc.max_seq_length, text_len=tc.text_max_length,
                           use_flash_attn=tc.use_flash_attn, checkpoint_path=ck, use_gradient_checkpointing=False,
                           device_map=None, vocab_size=config.tokenization.extended_vocab_size)
        model = model.to(accelerator.device, dtype=torch.bfloat16).eval()
        results[ck] = {}
        for name, sub in subsets.items():
            losses = []
            dl = create_dataloader(sub, batch_size=1, shuffle=False, num_workers=4, collate_fn=collate)
            with torch.no_grad():
                for msgs, cond, pix, types in dl:
                    ids, am, pv, thw, labels, masks = process_mixed_batch(msgs, cond, pix, types, processor, config)
                    out = model(input_ids=ids.to(accelerator.device), attention_mask=am.to(accelerator.device),
                                pixel_values=pv.to(accelerator.device) if pv is not None else None,
                                image_grid_thw=thw.to(accelerator.device) if thw is not None else None, labels=None)
                    _, img_loss, _ = compute_task_specific_losses(out, labels.to(accelerator.device), masks)
                    losses.append(img_loss.item())
            results[ck][name] = float(np.mean(losses))
            print(f"{ck}  {name}: {results[ck][name]:.3f}", flush=True)
        del model
        torch.cuda.empty_cache()

    print("\n| checkpoint | " + " | ".join(subsets) + " |")
    print("|---" * (len(subsets) + 1) + "|")
    for ck, r in results.items():
        short = "/".join(ck.split("/")[-3:-1])
        print(f"| {short} | " + " | ".join(f"{r[k]:.3f}" for k in subsets) + " |")


if __name__ == "__main__":
    main()
