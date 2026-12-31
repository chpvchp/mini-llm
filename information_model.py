"""Inspect MiniLLM parameter counts, memory footprint, and weight stats.

Usage:
    .venv/bin/python information_model.py
    .venv/bin/python information_model.py --checkpoint checkpoints/ckpt.pt
    .venv/bin/python information_model.py --checkpoint checkpoints/ckpt.pt --stats
"""

import argparse
from collections import defaultdict
from pathlib import Path

import torch

from config_model import MiniLLMConfig
from model import MiniLLM


def format_num(n: int) -> str:
    if n >= 1e9:
        return f"{n / 1e9:.2f}B"
    if n >= 1e6:
        return f"{n / 1e6:.2f}M"
    if n >= 1e3:
        return f"{n / 1e3:.2f}K"
    return str(n)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to a .pt checkpoint")
    parser.add_argument("--stats", action="store_true", help="Print mean/std/min/max for each tensor")
    parser.add_argument("--detail", action="store_true", help="List every parameter tensor")
    args = parser.parse_args()

    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        raw_cfg = ckpt.get("config")
        config = raw_cfg if isinstance(raw_cfg, MiniLLMConfig) else MiniLLMConfig(**raw_cfg)
        model = MiniLLM(config)
        model.load_state_dict(ckpt["model"])
        step = ckpt.get("step", "unknown")
        print(f"Loaded checkpoint: {ckpt_path} (step={step})")
    else:
        config = MiniLLMConfig()
        model = MiniLLM(config)
        print("Instantiated fresh MiniLLM from default MiniLLMConfig")

    print("-" * 72)
    print(
        f"Config: vocab={config.vocab_size}, d_model={config.d_model}, "
        f"layers={config.n_layers}, heads={config.n_heads}, "
        f"d_ff={config.d_ff}, max_seq_len={config.max_seq_len}, "
        f"tie_weights={config.tie_weights}"
    )

    # Deduplicate shared tensors (e.g., weight-tied tok_emb and lm_head)
    unique_params = list(model.parameters())
    total_params = sum(p.numel() for p in unique_params)
    trainable_params = sum(p.numel() for p in unique_params if p.requires_grad)

    fp32_mb = total_params * 4 / 1e6
    bf16_mb = total_params * 2 / 1e6

    print(f"Total unique parameters : {total_params:,} ({format_num(total_params)})")
    print(f"Trainable parameters    : {trainable_params:,} ({format_num(trainable_params)})")
    print(f"Weights memory (approx) : {fp32_mb:.2f} MB (FP32) | {bf16_mb:.2f} MB (BF16/FP16)")
    print("-" * 72)

    # Breakdown by top-level module
    group_counts: dict[str, int] = defaultdict(int)
    seen_ptrs: set[int] = set()
    for name, param in model.named_parameters():
        top = name.split(".")[0]
        if param.data_ptr() in seen_ptrs:
            continue
        seen_ptrs.add(param.data_ptr())
        group_counts[top] += param.numel()

    print("Parameter breakdown by component:")
    for group, count in group_counts.items():
        pct = 100.0 * count / total_params
        print(f"  {group:<12} : {count:>12,} ({format_num(count):>7})  [{pct:5.2f}%]")

    # Optional per-tensor table
    if args.detail or args.stats:
        print("-" * 72)
        header = f"{'Name':<40} {'Shape':<18} {'Dtype':<10} {'Params':>10}"
        if args.stats:
            header += f" {'Mean':>9} {'Std':>9} {'Min':>9} {'Max':>9}"
        print(header)
        print("-" * len(header))

        for name, param in model.named_parameters():
            shape_str = str(tuple(param.shape))
            dtype_str = str(param.dtype).replace("torch.", "")
            line = f"{name:<40} {shape_str:<18} {dtype_str:<10} {param.numel():>10,}"
            if args.stats:
                t = param.detach().float()
                line += (
                    f" {t.mean().item():>9.5f} {t.std().item():>9.5f}"
                    f" {t.min().item():>9.4f} {t.max().item():>9.4f}"
                )
            print(line)


if __name__ == "__main__":
    main()