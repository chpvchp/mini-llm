"""Train MiniLLM on the token-ID binary produced by prepare_data.py.

Usage:
    .venv/bin/python train.py                          # steps mode: --max-steps 5000
    .venv/bin/python train.py --max-steps 10000
    .venv/bin/python train.py --epoch 3                # epoch mode (overrides --max-steps)
    .venv/bin/python train.py --resume                 # continue from --checkpoint
"""

import argparse
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from config_model import MiniLLMConfig
from model import MiniLLM


def save_checkpoint(model, optimizer, step, path) -> None:
    """Save model weights, optimizer state, config, step count, and RNG state to one .pt file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": asdict(model.config),
        "step": step,
        # RNG state so --resume reproduces the same batch stream
        "rng": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["rng_cuda"] = torch.cuda.get_rng_state()
    torch.save(state, path)


def load_checkpoint(path, device):
    """Rebuild a MiniLLM from a checkpoint. Returns (model, checkpoint_dict)."""
    ckpt = torch.load(path, map_location=device)
    config = MiniLLMConfig(**ckpt["config"])
    model = MiniLLM(config).to(device)
    model.load_state_dict(ckpt["model"])
    return model, ckpt


def lr_at(step: int, warmup_steps: int, max_steps: int, peak_lr: float, min_ratio: float = 0.1) -> float:
    """Linear warmup followed by cosine decay to min_ratio * peak_lr."""
    if step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps
    progress = min((step - warmup_steps) / max(1, max_steps - warmup_steps), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    min_lr = peak_lr * min_ratio
    return min_lr + (peak_lr - min_lr) * cosine


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/train_ids.bin")
    parser.add_argument("--checkpoint", default="checkpoints/latest.pt")
    parser.add_argument("--resume", action="store_true", help="continue from --checkpoint")
    parser.add_argument("--max-steps", type=int, default=5000, help="ignored when --epoch is set")
    parser.add_argument(
        "--epoch",
        type=int,
        default=None,
        help="train for N epochs (total steps = epoch * dataset_size // (batch_size * block_size)); overrides --max-steps",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default=None, help="e.g. cuda / cpu (default: cuda if available)")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    # Raw uint16 binary produced by prepare_data.py
    data = torch.from_numpy(np.fromfile(args.data, dtype=np.uint16).astype(np.int64))
    assert data.numel() > args.block_size + 1, "dataset too small for block_size"

    # Epoch mode takes precedence: derive the total step count from the dataset
    if args.epoch is not None:
        steps_per_epoch = data.numel() // (args.batch_size * args.block_size)
        assert steps_per_epoch >= 1, "dataset too small for one batch (batch_size * block_size)"
        max_steps = args.epoch * steps_per_epoch
    else:
        max_steps = args.max_steps

    if args.resume:
        model, ckpt = load_checkpoint(args.checkpoint, device)
        start_step = ckpt["step"]
        # Restore RNG state so the batch stream continues deterministically
        if "rng" in ckpt:
            torch.set_rng_state(ckpt["rng"])
        if "rng_cuda" in ckpt and torch.cuda.is_available():
            torch.cuda.set_rng_state(ckpt["rng_cuda"])
        if start_step >= max_steps:
            tqdm.write(
                f"Checkpoint is already at step {start_step} >= max_steps {max_steps} — "
                "nothing to train. Pass a larger --max-steps or --epoch."
            )
            return
    else:
        model = MiniLLM(MiniLLMConfig()).to(device)
        start_step = 0

    # No weight decay on 1-D params (RMSNorm scales); GPT-3-style betas
    decay, no_decay = [], []
    for _, param in model.named_parameters():
        (decay if param.ndim >= 2 else no_decay).append(param)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": args.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
    )
    if args.resume:
        optimizer.load_state_dict(ckpt["optimizer"])

    def get_batch():
        # Random contiguous slices; targets are shifted by one (next-token prediction)
        ix = torch.randint(data.numel() - args.block_size - 1, (args.batch_size,))
        x = torch.stack([data[i : i + args.block_size] for i in ix])
        y = torch.stack([data[i + 1 : i + args.block_size + 1] for i in ix])
        return x.to(device), y.to(device)

    model.train()
    done = start_step
    window_loss = 0.0
    window_steps = 0
    t0 = time.time()
    pbar = tqdm(range(start_step, max_steps))
    try:
        for step in pbar:
            lr = lr_at(step, args.warmup_steps, max_steps, args.lr)
            for group in optimizer.param_groups:
                group["lr"] = lr

            x, y = get_batch()
            _, loss = model(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            done = step + 1

            window_loss += loss.item()
            window_steps += 1
            n_done = step - start_step + 1
            tok_s = n_done * args.batch_size * args.block_size / max(time.time() - t0, 1e-9)
            pbar.set_postfix(loss=f"{window_loss / window_steps:.4f}", lr=f"{lr:.2e}", tok_s=f"{tok_s:.0f}")
            if window_steps == args.log_interval:
                tqdm.write(f"step {done:>6} | loss {window_loss / window_steps:.4f} | lr {lr:.2e}")
                window_loss = 0.0
                window_steps = 0
            if done % args.save_every == 0:
                save_checkpoint(model, optimizer, done, args.checkpoint)
    except KeyboardInterrupt:
        tqdm.write("Interrupted — saving checkpoint before exit.")

    save_checkpoint(model, optimizer, done, args.checkpoint)
    tqdm.write(f"Saved checkpoint (step {done}) to {args.checkpoint}")


if __name__ == "__main__":
    main()
