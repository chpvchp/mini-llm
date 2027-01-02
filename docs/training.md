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

## Dataset structure

`--train-type` selects one of two dataset shapes, each with its own on-disk
structure.

### Pretrain — raw text with `<|bos|> … <|eos|>` document markers

The pretraining corpus is a single raw UTF-8 text file in which **every
document is wrapped in `<|bos|> … <|eos|>` markers** — `<|bos|>` opens a
document, `<|eos|>` closes it:

```
<|bos|>document one text<|eos|><|bos|>document two text<|eos|>…
```

`prepare_data.py` tokenizes the file into a flat `uint16` token-ID binary
(`data/train_ids.bin`, plus `data/val_ids.bin` with `--split both`). The
markers are load-bearing, not decoration: `<|bos|>` is the **document
boundary** the parallel tokenizer aligns byte ranges and streaming chunks to,
which is what makes the parallel output identical to encoding the whole file
at once (see [data.md](data.md)). A corpus with no `<|bos|>` markers fails
loudly at data-prep time.

After tokenization the document boundaries are *not* preserved as separate
sequences — training samples random contiguous slices of one long token
stream (next-token prediction), as described in the next section.

### SFT — chat-completion `messages`

`--train-type sft` reads **chat-completion `messages` lists** — the same
shape as OpenAI-style chat APIs. Each sample is a JSON object with a
`messages` field (a bare list of messages is also accepted):

```json
{"messages": [
  {"role": "system",    "content": "Bạn là một trợ lý hữu ích."},
  {"role": "user",      "content": "Xin chào"},
  {"role": "assistant", "content": "Chào bạn! Tôi có thể giúp gì cho bạn?"}
]}
```

Structure rules enforced by `sft_data` (rendering and loss-mask details are in
the [SFT](#sft) section below):

- `role` ∈ `system` / `user` / `assistant`; a leading `system` message is
  optional.
- `content` is a non-empty string and must **not** contain any special token
  (`<|bos|>`, `<|user|>`, `<|end|>`, …) — those would break the turn
  structure.
- The **last message must be `assistant`** — that is the reply the model is
  trained to produce.
- The file is JSONL (one sample per line) or a JSON array; the default path
  is `data/sft.jsonl`.

Each conversation is rendered into the chat template
`<|bos|><|system|>…<|end|><|user|>…<|end|><|assistant|>…<|end|><|eos|>`, and
loss is computed only on the assistant turns.

## Data loading & batching

- The binary is loaded with `np.fromfile(..., dtype=np.uint16)` and cast to
  `int32` (vocab 4096 < 2^16, so IDs fit — halves dataset RAM); the script
  asserts the dataset is larger than one block.
- Each step samples `--batch-size` **random contiguous slices** of
  `--block-size` tokens. Targets are the same slices shifted by one position
  (`x[i : i+T]`, `y[i+1 : i+T+1]`) — the model's `forward()` does not shift
  internally, so the training loop owns the shift.
- Sampling is uniformly random over the whole corpus (no epoch shuffling, no
  replacement bookkeeping); `--epoch` mode simply derives a step count from the
  dataset size.

## SFT

`--train-type sft` fine-tunes the model on chat-formatted data instead of the
flat pretraining stream.

**Data format.** A JSONL file (one `{"messages": [...]}` per line) or a JSON
array of such objects. Each `messages` entry is `{"role": ..., "content": ...}`
with role in `system` / `user` / `assistant`; the last message must be
`assistant`. The default `--data` is `data/sft.jsonl`.

**Chat template.** `sft_data.render_chat` concatenates the turns with no
separator (the special tokens are the separators):

```
<|bos|><|system|>{sys}<|end|><|user|>{u1}<|end|><|assistant|>{a1}<|end|><|eos|>
```

There are no newlines between turns on purpose: the token right after an
assistant `<|end|>` is never a trainable target — mid-conversation it is the
next `<|user>`, which the model must not learn to emit — so a structural
newline there would only add masked noise. What matters is the end: with no
separator, the final `<|eos|>` sits directly after the last `<|end|>`, giving
a clean "stop here" signal.

**Loss mask.** Loss is computed only on assistant content, the `<|end|>` closing
each assistant turn, and the final `<|eos|>`. Every other position is `-100`,
which `F.cross_entropy` ignores by default — so `model.py` is unchanged. Samples
whose token sequence does not fit `--block-size` are skipped (counted in the log).

**LR.** The default peak LR drops to `2e-5` for SFT (vs `3e-4` for pretrain);
pass `--lr` to override.

**Validation.** For SFT, `--val-data` is used only when it points at an existing
`.jsonl`/`.json` file; otherwise validation is skipped (the default
`data/val_ids.bin` is a pretrain binary and is ignored).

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

All step counts (`--max-steps`, `--epoch`, `--eval-every`, `--save-every`) count
**optimizer steps**, not micro-batches — the LR schedule and resume semantics are
unchanged by `--accumulation-steps`.

- Default (`--max-steps N`): train for exactly N optimizer steps (default 5000).
- `--epoch N`: `steps_per_epoch = dataset_size // (batch_size * block_size * accumulation_steps)`,
  total steps = `N * steps_per_epoch`. **Overrides `--max-steps`.**

## Gradient accumulation

`--accumulation-steps N` (default 1) accumulates gradients over N micro-batches
before each `optimizer.step()`, so the effective batch is `N × batch_size` with
unchanged activation memory. The loss is scaled by `1/N` before `backward()`, so
the update matches a single large batch; gradient clipping and the LR schedule
still run once per optimizer step. The logged `loss` is the raw (unscaled)
micro-batch loss; `tok_s` counts every micro-batch processed (for SFT it uses
the mean real tokens per sample from `load_sft_dataset`'s stats — padding is
excluded, so the metric is not inflated).

## Gradient clipping

`torch.nn.utils.clip_grad_norm_(model.parameters(), --grad-clip)` (default 1.0)
before every optimizer step.

## Checkpoints

Every `--save-every` steps (default 1000), on `Ctrl-C`, and at the end of
training (skipped if the final step was already one of the `--save-every`
saves), a single `.pt` file is written:

```python
{
    "model":     model.state_dict(),      # weights only (RoPE buffers are not persistent)
    "optimizer": optimizer.state_dict(),  # AdamW state, for --resume
    "config":    asdict(model.config),    # architecture is self-describing
    "step":      int,                     # steps completed
    "best_val":  float | None,            # best val loss so far, for --resume
    "rng":       torch RNG state,         # so --resume reproduces the batch stream
    "rng_cuda":  CUDA RNG state,          # only when CUDA is available; of the training device
}
```

Because the config is stored inside the checkpoint, `load_checkpoint()` can
rebuild the exact architecture without any external arguments — this is how
`generate.py` and `information_model.py` load models. It reads the file with
`weights_only=True` (checkpoints hold only tensors/dicts/primitives, so this
is safe and explicit). `load_checkpoint_config()` reads just the config the
same way — `train.py` uses it to validate `--block-size` against the
checkpoint's architecture when resuming or fine-tuning.

> Note: RoPE cos/sin buffers are registered with `persistent=False`, so they
> are recomputed on construction and never appear in the checkpoint.

## Resuming

```bash
.venv/bin/python train.py --resume
```

`--resume` loads model + optimizer + RNG state from `--checkpoint` and continues
from the stored step count (the LR schedule picks up where it left off, since it
is a pure function of the step index; the restored RNG state makes the batch
stream continue exactly where a fresh run would be). The stored `best_val` is
restored too, so `best.pt` is only overwritten when the resumed run beats the
pre-interruption best (older checkpoints lack the key and restart best-model
tracking). Without `--resume`, training starts from a freshly initialized model.
If the checkpoint is already at or beyond `max_steps`, training warns and exits
without overwriting the checkpoint. `--block-size` is validated against the
checkpoint's `max_seq_len` (not the default config) before training starts, so
resuming into a smaller-context checkpoint fails fast with a clear error.

## Fine-tuning with --init-from

```bash
.venv/bin/python train.py --train-type sft --init-from checkpoints/latest.pt
```

`--init-from CKPT` loads **only the model weights** from CKPT and starts with a
fresh optimizer (AdamW moments reset), step counter (`start_step=0`), LR schedule
(fresh warmup + cosine), RNG state, and `best_val=None`. This is the standard
workflow for fine-tuning a pretrained model: it avoids inheriting the old
optimizer state and schedule that would make `--resume` continue the pretrain LR
decay (e.g. starting at 10% peak instead of fresh warmup). The flag is mutually
exclusive with `--resume`. As with `--resume`, `--block-size` is validated
against the checkpoint's `max_seq_len` before training starts.

## bf16 autocast

Training runs in bf16 by default (`--dtype bf16`): the forward pass is wrapped
in `torch.autocast(device_type, dtype=torch.bfloat16)`, so matmul-heavy compute
runs in bf16 while the master weights stay fp32 (standard practice — avoids
AdamW update underflow). Pass `--dtype fp32` for full-precision training.

## Validation

If `--val-data` (default `data/val_ids.bin`, created by `prepare_data.py
--split both`) exists, every `--eval-every` steps (default 500) the script
averages the loss over `--eval-batches` (default 20) random val slices under
`torch.inference_mode()` and logs it. Validation sampling uses an independent
RNG generator, so it never perturbs the training batch stream, and train mode
is restored via `try/finally` even if validation raises mid-eval. The lowest
val loss so far is checkpointed to `checkpoints/best.pt` (same format as
`latest.pt`). If the val file does not exist, validation is skipped silently.

## Logging

- A `tqdm` progress bar shows a rolling-window `loss`, current `lr`, and
  throughput in tokens/second (`tok_s`).
- Every `--log-interval` steps (default 50), a line is written:
  `step N | loss X | lr Y`.
- Every log line is also appended to `train.log` next to the checkpoint
  (e.g. `checkpoints/train.log`).
- On `KeyboardInterrupt`, the checkpoint is saved before exit.

## Hyperparameter defaults

| Flag | Default |
|---|---|
| `--train-type` | `pretrain` |
| `--data` | `data/train_ids.bin` (pretrain) / `data/sft.jsonl` (sft) |
| `--tokenizer` | `tokenizer_model/tokenizer.json` |
| `--checkpoint` | `checkpoints/latest.pt` |
| `--max-steps` | `5000` |
| `--batch-size` | `8` |
| `--block-size` | `512` |
| `--accumulation-steps` | `1` |
| `--lr` | `3e-4` (pretrain) / `2e-5` (sft) |
| `--warmup-steps` | `100` |
| `--weight-decay` | `0.1` |
| `--grad-clip` | `1.0` |
| `--save-every` | `1000` |
| `--log-interval` | `50` |
| `--seed` | `1337` |
| `--device` | `cuda` if available, else `cpu` |
| `--dtype` | `bf16` |
| `--val-data` | `data/val_ids.bin` |
| `--eval-every` | `500` |
| `--eval-batches` | `20` |

One batch is `8 × 512 = 4,096` tokens; 5,000 steps ≈ 20.5M tokens — a small
fraction (~4–5%) of an epoch over the ~460M-token corpus.

## Device notes

Everything runs on CPU. On a machine where the GPU is occupied by other
processes (or simply out of memory for your setup), pass `--device cpu` —
the 4.07M-parameter model trains at ~2 iterations per second (~7,300 tokens/s)
on CPU, which is enough for experimentation. When CUDA is selected, the script
checks free VRAM and warns if less than ~2 GB is available (a shared GPU
occupied by an inference server is the common case).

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