"""Train MiniLLM: pretrain on a token-ID binary, or SFT on chat-formatted data.

Usage:
    .venv/bin/python train.py                          # pretrain: --max-steps 5000
    .venv/bin/python train.py --max-steps 10000
    .venv/bin/python train.py --epoch 3                # epoch mode (overrides --max-steps)
    .venv/bin/python train.py --resume                 # continue from --checkpoint
    .venv/bin/python train.py --train-type sft         # SFT on data/sft.jsonl (chat JSONL)
    .venv/bin/python train.py --train-type sft --init-from checkpoints/latest.pt  # fine-tune from pretrain weights
"""

import argparse
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from tqdm import tqdm

from config_model import MiniLLMConfig
from model import MiniLLM
from sft_data import get_sft_batch, load_sft_dataset


def save_checkpoint(model, optimizer, step, path, best_val=None) -> None:
    """Save model weights, optimizer state, config, step count, best val loss, and RNG state to one .pt file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": asdict(model.config),
        "step": step,
        # Best validation loss so far, so --resume keeps tracking the best model
        "best_val": best_val,
        # RNG state so --resume reproduces the same batch stream
        "rng": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        # Save the RNG state of the device the model actually trains on,
        # not just the current CUDA device (matters on multi-GPU)
        dev = next(model.parameters()).device
        dev_idx = dev.index if dev.type == "cuda" and dev.index is not None else torch.cuda.current_device()
        state["rng_cuda"] = torch.cuda.get_rng_state(dev_idx)
    torch.save(state, path)


def load_checkpoint(path, device):
    """Rebuild a MiniLLM from a checkpoint. Returns (model, checkpoint_dict)."""
    # weights_only=True: checkpoints hold only tensors/dicts/primitives; explicit
    # for consistency with information_model.py and safety against default changes
    ckpt = torch.load(path, map_location=device, weights_only=True)
    config = MiniLLMConfig(**ckpt["config"])
    model = MiniLLM(config).to(device)
    model.load_state_dict(ckpt["model"])
    return model, ckpt


def load_checkpoint_config(path):
    """Read just the config from a checkpoint (weights_only=True, on CPU).

    Used to validate --block-size against the architecture the checkpoint
    actually encodes, instead of the default MiniLLMConfig.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    return MiniLLMConfig(**ckpt["config"])


def lr_at(step: int, warmup_steps: int, max_steps: int, peak_lr: float, min_ratio: float = 0.1) -> float:
    """Linear warmup followed by cosine decay to min_ratio * peak_lr."""
    if step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps
    progress = min((step - warmup_steps) / max(1, max_steps - warmup_steps), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    min_lr = peak_lr * min_ratio
    return min_lr + (peak_lr - min_lr) * cosine


def validate_args(args, max_seq_len: int) -> None:
    """Raise ValueError on invalid arguments. Called before loading the dataset so
    bad values fail fast instead of after a multi-GB load (or mid-training)."""
    if args.block_size <= 0:
        raise ValueError(f"--block-size ({args.block_size}) must be > 0")
    if args.block_size > max_seq_len:
        raise ValueError(f"--block-size ({args.block_size}) exceeds max_seq_len ({max_seq_len})")
    if args.batch_size <= 0:
        raise ValueError(f"--batch-size ({args.batch_size}) must be > 0")
    if args.eval_batches <= 0:
        raise ValueError(f"--eval-batches ({args.eval_batches}) must be > 0")
    if args.lr <= 0:
        raise ValueError(f"--lr ({args.lr}) must be > 0")
    if args.warmup_steps < 0:
        raise ValueError(f"--warmup-steps ({args.warmup_steps}) must be >= 0")
    for name, value in [
        ("--eval-every", args.eval_every),
        ("--save-every", args.save_every),
        ("--log-interval", args.log_interval),
        ("--accumulation-steps", args.accumulation_steps),
    ]:
        if value <= 0:
            raise ValueError(f"{name} must be > 0")


def get_batch(src, block_size: int, batch_size: int, device, generator=None):
    """Sample a batch of random contiguous slices; targets are shifted by one
    (next-token prediction). The dataset is int32, but cross_entropy requires Long
    targets, so cast at the batch boundary."""
    ix = torch.randint(src.numel() - block_size - 1, (batch_size,), generator=generator)
    x = torch.stack([src[i : i + block_size] for i in ix])
    y = torch.stack([src[i + 1 : i + block_size + 1] for i in ix])
    return x.long().to(device), y.long().to(device)


def _train_step_core(
    model,
    optimizer,
    next_batch,
    *,
    accumulation_steps: int,
    grad_clip: float,
    device,
    autocast_dtype,
) -> float:
    """One optimizer step = accumulation_steps micro-batches. The loss is scaled
    by 1/N so the update matches a single batch of N * batch_size (memory unchanged).
    ``next_batch`` is a zero-arg callable returning the next (x, y) pair.
    Returns the mean micro-batch loss, comparable across accumulation settings."""
    micro_loss = 0.0
    for _ in range(accumulation_steps):
        x, y = next_batch()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=autocast_dtype is not None):
            _, loss = model(x, y)
        (loss / accumulation_steps).backward()
        micro_loss += loss.item()
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return micro_loss / accumulation_steps


def train_step(
    model,
    optimizer,
    data,
    *,
    block_size: int,
    batch_size: int,
    accumulation_steps: int,
    grad_clip: float,
    device,
    autocast_dtype,
) -> float:
    """Pretrain step: random contiguous slices of the flat token stream, targets
    shifted by one (next-token prediction). See ``_train_step_core``."""
    return _train_step_core(
        model,
        optimizer,
        lambda: get_batch(data, block_size, batch_size, device),
        accumulation_steps=accumulation_steps,
        grad_clip=grad_clip,
        device=device,
        autocast_dtype=autocast_dtype,
    )


def train_step_sft(
    model,
    optimizer,
    inputs,
    labels,
    *,
    batch_size: int,
    accumulation_steps: int,
    grad_clip: float,
    device,
    autocast_dtype,
) -> float:
    """SFT step: random padded chat samples whose labels are already loss-masked
    (-100 off assistant turns). See ``_train_step_core``."""
    return _train_step_core(
        model,
        optimizer,
        lambda: get_sft_batch(inputs, labels, batch_size, device),
        accumulation_steps=accumulation_steps,
        grad_clip=grad_clip,
        device=device,
        autocast_dtype=autocast_dtype,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-type",
        choices=["pretrain", "sft"],
        default="pretrain",
        help="pretrain: next-token prediction on a flat token stream; "
        "sft: fine-tune on chat-formatted data (loss only on assistant turns)",
    )
    parser.add_argument(
        "--data",
        default=None,
        help="training data: uint16 token-ID binary for pretrain "
        "(default data/train_ids.bin), chat JSONL/JSON for sft "
        "(default data/sft.jsonl)",
    )
    parser.add_argument(
        "--tokenizer",
        default="tokenizer_model/tokenizer.json",
        help="tokenizer used to encode sft data (ignored for pretrain)",
    )
    parser.add_argument("--checkpoint", default="checkpoints/latest.pt")
    parser.add_argument("--resume", action="store_true", help="continue from --checkpoint")
    parser.add_argument(
        "--init-from",
        default=None,
        metavar="CKPT",
        help="load only model weights from CKPT (fresh optimizer, step=0, fresh LR schedule); "
        "the standard way to fine-tune a pretrained model — mutually exclusive with --resume",
    )
    parser.add_argument("--max-steps", type=int, default=5000, help="ignored when --epoch is set")
    parser.add_argument(
        "--epoch",
        type=int,
        default=None,
        help="train for N epochs (total steps = epoch * dataset_size // (batch_size * block_size * accumulation_steps)); overrides --max-steps",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument(
        "--accumulation-steps",
        type=int,
        default=1,
        help="accumulate gradients over N micro-batches per optimizer step (effective batch = N * batch_size, memory unchanged)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="peak learning rate (default: 3e-4 for pretrain, 2e-5 for sft)",
    )
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default=None, help="e.g. cuda / cpu (default: cuda if available)")
    parser.add_argument(
        "--dtype",
        choices=["bf16", "fp32"],
        default="bf16",
        help="compute dtype via torch.autocast (master weights stay fp32)",
    )
    parser.add_argument(
        "--val-data",
        default="data/val_ids.bin",
        help="validation token-ID binary; validation is skipped if the file does not exist",
    )
    parser.add_argument("--eval-every", type=int, default=500, help="run validation every N steps")
    parser.add_argument("--eval-batches", type=int, default=20, help="number of batches per validation run")
    args = parser.parse_args()

    if args.resume and args.init_from:
        parser.error("--resume and --init-from are mutually exclusive")

    # Resolve per-type defaults: --data and --lr depend on the training type.
    if args.data is None:
        args.data = "data/sft.jsonl" if args.train_type == "sft" else "data/train_ids.bin"
    if args.lr is None:
        args.lr = 2e-5 if args.train_type == "sft" else 3e-4

    # Fail fast on invalid arguments, before loading the (potentially multi-GB) dataset.
    # --resume/--init-from rebuild the model from the checkpoint's config, so
    # --block-size must be validated against that max_seq_len, not the defaults.
    if args.resume or args.init_from:
        ckpt_path = args.checkpoint if args.resume else args.init_from
        max_seq_len = load_checkpoint_config(ckpt_path).max_seq_len
    else:
        max_seq_len = MiniLLMConfig().max_seq_len
    try:
        validate_args(args, max_seq_len)
    except ValueError as e:
        parser.error(str(e))

    torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    # Warn when the GPU is too occupied to train on (e.g. shared with an inference server)
    if device.type == "cuda":
        free_bytes, _ = torch.cuda.mem_get_info(device)
        if free_bytes < 2 * 1024**3:
            tqdm.write(
                f"Warning: only {free_bytes / 1e9:.1f} GB free VRAM on "
                f"{torch.cuda.get_device_name(device)} — training may OOM; consider --device cpu"
            )

    log_path = Path(args.checkpoint).parent / "train.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        """Print to stderr and append the line to the training log file."""
        tqdm.write(msg)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    log(f"train type: {args.train_type} | lr {args.lr:.2e} | data {args.data}")

    if args.train_type == "sft":
        # Chat JSONL/JSON: tokenize on the fly into padded, loss-masked tensors.
        tokenizer = Tokenizer.from_file(args.tokenizer)
        sft_inputs, sft_labels, stats = load_sft_dataset(args.data, tokenizer, args.block_size)
        skipped = f", {stats['skipped_long']} skipped (too long)" if stats["skipped_long"] else ""
        log(f"SFT dataset: kept {stats['kept']}/{stats['total']} samples{skipped}")
        data = None
        # Throughput counts real tokens: SFT rows are padded to block_size, so
        # use the mean real length instead of block_size (review L6).
        tokens_per_sample = stats["mean_tokens"]
    else:
        # Raw uint16 binary produced by prepare_data.py. Vocab is 4096 (< 2^16), so
        # token IDs fit in int32 — halves dataset RAM vs int64.
        data = torch.from_numpy(np.fromfile(args.data, dtype=np.uint16).astype(np.int32))
        assert data.numel() > args.block_size + 1, "dataset too small for block_size"
        sft_inputs = sft_labels = None
        tokens_per_sample = args.block_size

    # Optional validation set; skipped when the file does not exist.
    # pretrain validates on a uint16 binary; sft validates on a chat JSONL
    # (only when --val-data points at a .jsonl/.json file, otherwise skipped).
    val_data = None
    val_sft = None
    if args.val_data and Path(args.val_data).exists():
        if args.train_type == "sft":
            if Path(args.val_data).suffix in (".jsonl", ".json"):
                val_tok = Tokenizer.from_file(args.tokenizer)
                v_inputs, v_labels, _ = load_sft_dataset(args.val_data, val_tok, args.block_size)
                val_sft = (v_inputs, v_labels)
        else:
            val_data = torch.from_numpy(np.fromfile(args.val_data, dtype=np.uint16).astype(np.int32))
            assert val_data.numel() > args.block_size + 1, "validation set too small for block_size"
    has_val = val_data is not None or val_sft is not None

    # Epoch mode takes precedence: derive the total step count from the dataset.
    # Steps count optimizer steps, so accumulation divides the per-epoch count.
    if args.epoch is not None:
        if args.train_type == "sft":
            # Each sample is one block_size sequence; a step consumes
            # batch_size * accumulation_steps samples.
            steps_per_epoch = sft_inputs.shape[0] // (args.batch_size * args.accumulation_steps)
        else:
            steps_per_epoch = data.numel() // (args.batch_size * args.block_size * args.accumulation_steps)
        assert steps_per_epoch >= 1, "dataset too small for one batch (batch_size * block_size * accumulation_steps)"
        max_steps = args.epoch * steps_per_epoch
    else:
        max_steps = args.max_steps

    best_val = None
    if args.resume:
        model, ckpt = load_checkpoint(args.checkpoint, device)
        start_step = ckpt["step"]
        # Restore RNG state so the batch stream continues deterministically
        if "rng" in ckpt:
            torch.set_rng_state(ckpt["rng"].cpu())
        if "rng_cuda" in ckpt and torch.cuda.is_available():
            # Restore to the device training actually runs on (multi-GPU safe)
            dev_idx = device.index if device.type == "cuda" and device.index is not None else torch.cuda.current_device()
            torch.cuda.set_rng_state(ckpt["rng_cuda"].cpu(), dev_idx)
        # Keep best-model tracking across resumes (older checkpoints lack the key)
        best_val = ckpt.get("best_val", None)
        if start_step >= max_steps:
            log(
                f"Checkpoint is already at step {start_step} >= max_steps {max_steps} — "
                "nothing to train. Pass a larger --max-steps or --epoch."
            )
            return
    elif args.init_from:
        # Fine-tuning path: load weights only, fresh optimizer/schedule/step/RNG.
        model, _ = load_checkpoint(args.init_from, device)
        start_step = 0
        log(f"init from {args.init_from} (fresh optimizer/schedule)")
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
    # --init-from deliberately skips this: fresh AdamW moments for fine-tuning.

    # bf16 autocast: master weights stay fp32, compute runs in bf16
    autocast_dtype = torch.bfloat16 if args.dtype == "bf16" else None

    # Independent RNG for validation sampling so eval never perturbs the train batch stream
    eval_gen = torch.Generator().manual_seed(args.seed)

    def evaluate() -> float:
        model.eval()
        total = 0.0
        try:
            with torch.inference_mode(), torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=autocast_dtype is not None
            ):
                for _ in range(args.eval_batches):
                    if val_sft is not None:
                        x, y = get_sft_batch(val_sft[0], val_sft[1], args.batch_size, device, generator=eval_gen)
                    else:
                        x, y = get_batch(val_data, args.block_size, args.batch_size, device, generator=eval_gen)
                    _, loss = model(x, y)
                    total += loss.item()
        finally:
            # Always restore train mode, even if validation raises mid-eval
            model.train()
        return total / args.eval_batches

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

            # One optimizer step = accumulation_steps micro-batches
            if args.train_type == "sft":
                mean_loss = train_step_sft(
                    model,
                    optimizer,
                    sft_inputs,
                    sft_labels,
                    batch_size=args.batch_size,
                    accumulation_steps=args.accumulation_steps,
                    grad_clip=args.grad_clip,
                    device=device,
                    autocast_dtype=autocast_dtype,
                )
            else:
                mean_loss = train_step(
                    model,
                    optimizer,
                    data,
                    block_size=args.block_size,
                    batch_size=args.batch_size,
                    accumulation_steps=args.accumulation_steps,
                    grad_clip=args.grad_clip,
                    device=device,
                    autocast_dtype=autocast_dtype,
                )
            done = step + 1

            # Average raw micro-batch loss (comparable across accumulation settings)
            window_loss += mean_loss
            window_steps += 1
            n_done = step - start_step + 1
            tok_s = n_done * args.accumulation_steps * args.batch_size * tokens_per_sample / max(time.time() - t0, 1e-9)
            pbar.set_postfix(loss=f"{window_loss / window_steps:.4f}", lr=f"{lr:.2e}", tok_s=f"{tok_s:.0f}")
            if window_steps == args.log_interval:
                log(f"step {done:>6} | loss {window_loss / window_steps:.4f} | lr {lr:.2e}")
                window_loss = 0.0
                window_steps = 0
            if has_val and done % args.eval_every == 0:
                val_loss = evaluate()
                log(f"step {done:>6} | val loss {val_loss:.4f}")
                if best_val is None or val_loss < best_val:
                    best_val = val_loss
                    best_path = Path(args.checkpoint).parent / "best.pt"
                    save_checkpoint(model, optimizer, done, best_path, best_val)
                    log(f"New best val loss {val_loss:.4f} — saved {best_path}")
            if done % args.save_every == 0:
                save_checkpoint(model, optimizer, done, args.checkpoint, best_val)
    except KeyboardInterrupt:
        log("Interrupted — saving checkpoint before exit.")

    # The loop already saves every --save-every steps; skip the redundant
    # final write when the last step was one of those (on an interrupt
    # mid-interval this save is still the only one). done == start_step means
    # the loop never ran (e.g. --max-steps 0), so nothing was saved yet.
    if done % args.save_every != 0 or done == start_step:
        save_checkpoint(model, optimizer, done, args.checkpoint, best_val)
        log(f"Saved checkpoint (step {done}) to {args.checkpoint}")
    else:
        log(f"Checkpoint already saved at step {done} (save-every interval).")


if __name__ == "__main__":
    main()
