# Training

This document covers the training loop in `train.py`: data loading, batching,
optimizer, LR schedule, checkpointing, and resuming.

## Pipeline position

```
prepare_data.py  →  data/train_ids.bin  →  train.py  →  checkpoints/latest.pt  →  generate.py
```

`train.py` reads the `uint16` token-ID binary produced by `prepare_data.py`
(see [data.md](data.md)) and trains MiniLLM (see [architecture.md](architecture.md))
with next-token prediction.

## Data loading & batching

- The binary is loaded with `np.fromfile(..., dtype=np.uint16)` and cast to
  `int64`; the script asserts the dataset is larger than one block.
- Each step samples `--batch-size` **random contiguous slices** of
  `--block-size` tokens. Targets are the same slices shifted by one position
  (`x[i : i+T]`, `y[i+1 : i+T+1]`) — the model's `forward()` does not shift
  internally, so the training loop owns the shift.
- Sampling is uniformly random over the whole corpus (no epoch shuffling, no
  replacement bookkeeping); `--epoch` mode simply derives a step count from the
  dataset size.

## Optimizer

AdamW with GPT-3-style settings:

| Setting | Value |
|---|---|
| `betas` | `(0.9, 0.95)` |
| `weight_decay` | `0.1` — **only on parameters with ≥2 dims** |
| `lr` | `3e-4` peak (set per-step by the schedule below) |

Weight decay is skipped for 1-D parameters (the RMSNorm scales), following the
standard practice of not decaying normalization gains.

## LR schedule

`lr_at(step, ...)` implements linear warmup followed by cosine decay:

- **Warmup** (`step < warmup_steps`): `peak_lr * (step + 1) / warmup_steps`.
- **Cosine decay**: from `peak_lr` down to `10%` of `peak_lr`
  (`min_ratio = 0.1`), following `0.5 * (1 + cos(pi * progress))` where
  `progress` spans the post-warmup steps.

The LR is written into every optimizer param group at the start of each step.

## Steps vs. epochs

- Default (`--max-steps N`): train for exactly N steps (default 5000).
- `--epoch N`: `steps_per_epoch = dataset_size // (batch_size * block_size)`,
  total steps = `N * steps_per_epoch`. **Overrides `--max-steps`.**

## Gradient clipping

`torch.nn.utils.clip_grad_norm_(model.parameters(), --grad-clip)` (default 1.0)
before every optimizer step.

## Checkpoints

Every `--save-every` steps (default 1000), on `Ctrl-C`, and at the end of
training, a single `.pt` file is written:

```python
{
    "model":     model.state_dict(),      # weights only (RoPE buffers are not persistent)
    "optimizer": optimizer.state_dict(),  # AdamW state, for --resume
    "config":    asdict(model.config),    # architecture is self-describing
    "step":      int,                     # steps completed
}
```

Because the config is stored inside the checkpoint, `load_checkpoint()` can
rebuild the exact architecture without any external arguments — this is how
`generate.py` and `information_model.py` load models.

> Note: RoPE cos/sin buffers are registered with `persistent=False`, so they
> are recomputed on construction and never appear in the checkpoint.

## Resuming

```bash
.venv/bin/python train.py --resume
```

`--resume` loads model + optimizer state from `--checkpoint` and continues from
the stored step count (the LR schedule picks up where it left off, since it is
a pure function of the step index). Without `--resume`, training starts from a
freshly initialized model.

## Logging

- A `tqdm` progress bar shows a rolling-window `loss`, current `lr`, and
  throughput in tokens/second (`tok_s`).
- Every `--log-interval` steps (default 50), a line is written:
  `step N | loss X | lr Y`.
- On `KeyboardInterrupt`, the checkpoint is saved before exit.

## Hyperparameter defaults

| Flag | Default |
|---|---|
| `--data` | `data/train_ids.bin` |
| `--checkpoint` | `checkpoints/latest.pt` |
| `--max-steps` | `5000` |
| `--batch-size` | `8` |
| `--block-size` | `512` |
| `--lr` | `3e-4` |
| `--warmup-steps` | `100` |
| `--weight-decay` | `0.1` |
| `--grad-clip` | `1.0` |
| `--save-every` | `1000` |
| `--log-interval` | `50` |
| `--seed` | `1337` |
| `--device` | `cuda` if available, else `cpu` |

One batch is `8 × 512 = 4,096` tokens; 5,000 steps ≈ 20.5M tokens ≈ 35% of an
epoch over the 57.8M-token corpus.

## Device notes

Everything runs on CPU. On a machine where the GPU is occupied by other
processes (or simply out of memory for your setup), pass `--device cpu` —
the 6.4M-parameter model trains at ~2 iterations per second (~7,300 tokens/s)
on CPU, which is enough for experimentation.

## Sample training log

A real run on CPU (822 steps, batch 8 × 512, `--log-interval 100`):

```text
step    100 | loss 7.5446 | lr 3.00e-04
step    200 | loss 6.3626 | lr 2.97e-04
step    300 | loss 5.9326 | lr 2.87e-04
step    400 | loss 5.6866 | lr 2.71e-04
step    500 | loss 5.5463 | lr 2.49e-04
step    600 | loss 5.4082 | lr 2.24e-04
step    700 | loss 5.3275 | lr 1.95e-04
step    800 | loss 5.2224 | lr 1.65e-04
```

Throughput was ~1.5–2.2 it/s (~7,300 tokens/s) on CPU. The initial loss of
~8.3 matches `ln(4096)` — the cross-entropy of a uniform distribution over the
vocabulary, i.e. an untrained model.