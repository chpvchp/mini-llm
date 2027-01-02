# MiniLLM

A compact decoder-only Transformer language model (~4.07M parameters) built from
scratch in PyTorch, paired with a byte-level BPE tokenizer trained on a
Vietnamese corpus (~2.15 GB of raw text → ~460M tokens).

The whole pipeline — tokenization, training, and sampling — lives in a handful
of small, readable scripts with no framework dependencies beyond PyTorch.

## Architecture at a glance

| | |
|---|---|
| Parameters | 4,065,536 (4.07M) |
| Architecture | 4 pre-norm decoder blocks |
| `d_model` / heads / head_dim | 256 / 4 / 64 |
| FFN hidden size (SwiGLU) | 640 |
| Vocabulary (byte-level BPE) | 4,096 |
| Context length | 1,024 tokens |
| Positional encoding | RoPE (split-half convention) |
| Attention | causal, `F.scaled_dot_product_attention` |
| Weight tying | input embeddings ↔ LM head |

Modern LLM conventions throughout: RMSNorm, bias-free projections, SwiGLU
feed-forwards, and GPT-2-style scaled residual initialization. See
[docs/architecture.md](docs/architecture.md) for a component-by-component
walkthrough.

## Repository layout

```
mini-llm/
├── config_model.py          # MiniLLMConfig — all model hyperparameters
├── model.py                 # MiniLLM: RMSNorm, RoPE, attention, SwiGLU, generate()
├── prepare_data.py          # corpus text → uint16 token-ID binary
├── train.py                 # training loop (AdamW, warmup + cosine LR, checkpoints)
├── sft_data.py              # chat-template rendering + loss-masked SFT batching
├── generate.py              # sample text from a trained checkpoint
├── information_model.py     # parameter counts, memory footprint, weight stats
├── tests/                   # pytest regression suite (see pytest.ini)
├── tokenizer_model/
│   ├── tokenizer.json       # the committed byte-level BPE tokenizer (vocab 4096)
│   └── tokenizer_llm.py     # script to retrain the tokenizer from scratch
├── docs/
│   ├── architecture.md      # model internals
│   ├── data.md              # tokenizer & data pipeline
│   ├── training.md          # training loop & hyperparameters
│   └── reviews/             # historical code review reports
├── requirements.txt
├── requirements-dev.txt     # dev/test deps (pytest, ruff)
├── pytest.ini               # pytest config (pythonpath = repo root)
├── AGENTS.md                # notes for AI coding agents working on this repo
├── data/                    # (gitignored) train_ids.bin, val_ids.bin
└── checkpoints/             # (gitignored) latest.pt
```

## Requirements

- Python 3.13
- A CUDA GPU is optional — everything runs fine on CPU

Dependencies are pinned in `requirements.txt`:

```
torch==2.16.0
tokenizers==0.23.3
numpy==2.6.0
tqdm==4.70.2
```

Dev/test dependencies (pytest, ruff) are pinned separately in
`requirements-dev.txt`, so the runtime install stays minimal.

## Setup

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Quickstart

All commands assume you are in the repo root and use the venv interpreter.

### 1. Tokenize the corpus

`prepare_data.py` encodes a raw text file with the repo's BPE tokenizer and
writes a flat `uint16` binary (load it with `np.fromfile(path, dtype=np.uint16)`).
Encoding is parallel (`--workers`, default 6): the corpus is split into
`<|bos|>`-aligned byte ranges that worker processes encode concurrently — the
output is identical to single-process encoding. Point `--input` at your corpus;
the default is the 2 GB corpus on the author's machine.

```bash
.venv/bin/python prepare_data.py --input /path/to/corpus.txt
# → data/train_ids.bin

# optional: also cut a sequential validation slice
.venv/bin/python prepare_data.py --input /path/to/corpus.txt --split both --ratio 0.95
```

The script asserts that the tokenizer vocabulary matches `config_model.py`'s
`vocab_size` (4096), so the two can never silently drift apart.

### 2. Train

```bash
# pretrain (default): next-token prediction on the flat token stream
.venv/bin/python train.py --max-steps 5000

# SFT: fine-tune on chat-formatted data (loss only on assistant turns)
.venv/bin/python train.py --train-type sft --data data/sft.jsonl
```

Checkpoints are written to `checkpoints/latest.pt` every `--save-every` steps
(default 1000) and on `Ctrl-C`. Resume with `--resume`. Training runs in bf16
by default (`--dtype bf16`, autocast with fp32 master weights); pass
`--dtype fp32` for full precision. If `data/val_ids.bin` exists (created by
`prepare_data.py --split both`), validation loss is logged every `--eval-every`
steps and the best model is saved to `checkpoints/best.pt`. Every log line is
also appended to `checkpoints/train.log`. If your GPU runs out of memory, pass
`--device cpu` — the 4.07M-parameter model still trains at ~2 iterations per
second on CPU.

**SFT** (`--train-type sft`) reads a chat dataset — JSONL (one
`{"messages": [{"role": ..., "content": ...}, ...]}` per line) or a JSON array —
and renders each conversation into the chat template
`<|bos|><|system|>…<|end|><|user|>…<|end|><|assistant|>…<|end|><|eos|>`. Loss is
computed only on assistant content, the `<|end|>` closing each assistant turn,
and the final `<|eos|>`; everything else is masked. The default learning rate
drops to `2e-5` for SFT (vs `3e-4` for pretrain). To fine-tune a pretrained model,
pass `--init-from checkpoints/latest.pt` — this loads only the weights and starts
with a fresh optimizer, step counter, and LR schedule (the standard workflow;
`--resume` would continue the old schedule). See
[docs/training.md](docs/training.md#sft) for details.

### 3. Generate

```bash
# raw prompt (pretrain checkpoints)
.venv/bin/python generate.py --prompt "Xin chào" --max-new-tokens 120

# chat mode (SFT checkpoints): renders the prompt through the chat template
# and prints only the model's reply
.venv/bin/python generate.py --chat --prompt "Xin chào" --system "Bạn là trợ lý"
```

## Sample output

The example below comes from a short demo run — 822 steps (~3.4M tokens, ~6%
of the then-268 MB corpus) on CPU. At this stage the model produces
grammatically plausible but often nonsensical Vietnamese; quality improves
substantially with longer training.

```console
$ .venv/bin/python generate.py --prompt "Trong năm hoạt động đầu tiên" \
    --max-new-tokens 100 --temperature 0.8 --top-k 40 --device cpu
Trong năm hoạt động đầu tiên là một số người trong một loại.
Một số những người tiêu hóa và các hoạt động của mình và các trường hợp lý, phát triển khai thác các doanh nghiệp này ở các dự án này thì họ sẽ làm việc.
Thầy chính của các công ty là các hành vi, và chúng tôi cần phải nhận được các cơ hội (HMK)
Trao đổi của Đảng), nếu bạn có thể được các khách hàng có thể sử dụng các nước.
Các loại vật
```

Training loss over the same run (windowed average, logged every 100 steps):

| step | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 |
|------|-----|-----|-----|-----|-----|-----|-----|-----|
| loss | 7.54 | 6.36 | 5.93 | 5.69 | 5.55 | 5.41 | 5.33 | 5.22 |

## CLI reference

### `prepare_data.py`

| Flag | Default | Description |
|---|---|---|
| `--input` | `/home/chp/projects/get_data_huggingface/datasets/data_raw_2gb.txt` | Raw UTF-8 text file to tokenize |
| `--tokenizer` | `tokenizer_model/tokenizer.json` | Tokenizer to use |
| `--out-dir` | `data` | Output directory for the `.bin` files |
| `--workers` | `6` | Parallel encoding processes (`1` = sequential) |
| `--split` | `train` | `train` (whole corpus) or `both` (train + val slice) |
| `--ratio` | `0.95` | Train fraction when `--split both` |
| `--tmp-dir` | — | Parent directory for the temporary part files (default: system temp dir; use when `/tmp` is a small tmpfs) |

### `train.py`

| Flag | Default | Description |
|---|---|---|
| `--train-type` | `pretrain` | `pretrain` (flat token stream) or `sft` (chat-formatted data) |
| `--data` | `data/train_ids.bin` (pretrain) / `data/sft.jsonl` (sft) | uint16 token-ID binary for pretrain; chat JSONL/JSON for sft |
| `--tokenizer` | `tokenizer_model/tokenizer.json` | Tokenizer used to encode sft data (ignored for pretrain) |
| `--checkpoint` | `checkpoints/latest.pt` | Checkpoint path |
| `--resume` | off | Continue training from `--checkpoint` (restores optimizer, step, RNG) |
| `--init-from` | — | Load only weights from CKPT; fresh optimizer/step/schedule (fine-tuning workflow) |
| `--max-steps` | `5000` | Total steps (ignored when `--epoch` is set) |
| `--epoch` | — | Train for N epochs; derives total steps, overrides `--max-steps` |
| `--batch-size` | `8` | Sequences per step |
| `--block-size` | `512` | Sequence length per sample (validated against the checkpoint's `max_seq_len` on `--resume`/`--init-from`) |
| `--accumulation-steps` | `1` | Micro-batches per optimizer step (effective batch = N × batch-size, memory unchanged) |
| `--lr` | `3e-4` (pretrain) / `2e-5` (sft) | Peak learning rate |
| `--warmup-steps` | `100` | Linear warmup length |
| `--weight-decay` | `0.1` | Applied to params with ≥2 dims only |
| `--grad-clip` | `1.0` | Gradient norm clipping |
| `--save-every` | `1000` | Checkpoint interval (steps) |
| `--log-interval` | `50` | Loss log interval (steps) |
| `--seed` | `1337` | Random seed |
| `--device` | auto | e.g. `cuda` / `cpu` |
| `--dtype` | `bf16` | Compute dtype via autocast (`bf16` / `fp32`; weights stay fp32) |
| `--val-data` | `data/val_ids.bin` | Validation binary (pretrain) or chat JSONL (sft); skipped if it does not exist / is not a chat file for sft |
| `--eval-every` | `500` | Run validation every N steps |
| `--eval-batches` | `20` | Batches per validation run |

### `generate.py`

| Flag | Default | Description |
|---|---|---|
| `--checkpoint` | `checkpoints/latest.pt` | Checkpoint to load |
| `--tokenizer` | `tokenizer_model/tokenizer.json` | Tokenizer to use |
| `--prompt` | `Xin chào` | Prompt text |
| `--chat` | off | Render the prompt through the SFT chat template (use with an SFT checkpoint); prints only the continuation |
| `--system` | — | Optional system message for `--chat` (requires `--chat`) |
| `--max-new-tokens` | `100` | Maximum tokens to generate (must be > 0) |
| `--temperature` | `1.0` | Sampling temperature (`0` = greedy; must be ≥ 0) |
| `--top-k` | — | Restrict sampling to top-k tokens (must be > 0) |
| `--frequency-penalty` | `0.0` | Subtract `penalty × count` from the logits of tokens generated so far (anti-repetition; `0` = off) |
| `--presence-penalty` | `0.0` | Subtract `penalty` from the logits of tokens generated at least once (anti-repetition; `0` = off) |
| `--device` | auto | e.g. `cuda` / `cpu` |

### `information_model.py`

| Flag | Default | Description |
|---|---|---|
| `--checkpoint` | — | Inspect a checkpoint instead of a fresh model |
| `--stats` | off | Per-tensor mean/std/min/max |
| `--detail` | off | List every parameter tensor |

## Documentation

- [docs/architecture.md](docs/architecture.md) — model internals: RMSNorm, RoPE,
  causal attention, SwiGLU, weight tying, and the `generate()` loop
- [docs/data.md](docs/data.md) — the byte-level BPE tokenizer, the `uint16`
  binary format, and retraining the tokenizer
- [docs/training.md](docs/training.md) — optimizer, LR schedule, checkpoint
  format, and resuming
- [docs/reviews/](docs/reviews/) — dated code review reports, the evidence
  trail behind the fix commits

## Testing

The regression suite lives in `tests/` and runs on CPU in ~20 seconds — it
uses a small model config and synthetic data, so it never touches `data/` or
`checkpoints/`:

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest
```

What the suite guards:

- `tests/test_model.py` — forward/loss contract, KV-cache decoding equivalence
  (greedy, sampling, batched, rolling window, chunked decoding incl. a chunk
  that fills `max_seq_len`), `generate()` parameter validation, repetition penalties, weight tying,
  RoPE buffer/checkpoint invariants, and unit tests for RMSNorm / RoPE / SwiGLU.
- `tests/test_train.py` — checkpoint save/load roundtrip (weights, config,
  step, `best_val`, RNG state), legacy-checkpoint compatibility, the LR
  schedule, gradient accumulation (bitwise against a hand-written baseline),
  int32 dataset → long target casting, fail-fast argument validation, and
  `--resume`/`--init-from` block-size validation against the checkpoint config.
- `tests/test_prepare_data.py` — `<|bos|>`-aligned byte-range splitting, the
  worker encoder (output identical to sequential encoding), and the
  tokenizer ↔ `config.vocab_size` sync.
- `tests/test_sft_data.py` — chat-template rendering, the loss mask (only
  assistant content + the closing `<|end|>` + the final `<|eos|>` are trained),
  JSONL/JSON-array loading, padding, long-sample skipping, and the batching
  contract.
- `tests/test_generate.py` — `--chat` end-to-end smoke (renders the chat
  template, prints only the continuation), a penalty-flags smoke test, and
  parser validation (`--system` requires `--chat`; `--max-new-tokens` must be > 0).

CI (`.github/workflows/tests.yml`) runs the suite on every push and pull
request to `main`, on CPU-only torch wheels.

## Notes & gotchas

- **`vocab_size` must stay in sync with the tokenizer.** `config_model.py`
  declares `vocab_size=4096`; `prepare_data.py` asserts the tokenizer matches,
  but changing one without the other breaks embedding shapes.
- **RoPE cos/sin buffers are not in checkpoints.** They are registered with
  `persistent=False`, so they are recomputed on load and never appear in
  `state_dict`.
- **`generate()` uses a KV cache.** It prefills the prompt once, then feeds
  only the newest token at each step, appending its K/V to a per-layer cache
  (`forward(..., past_key_values=...)`). This makes each generated token O(T)
  instead of O(T²) and matches the uncached output exactly. When the context
  would exceed `max_seq_len`, the oldest cached entries are dropped (window
  roll), consistent with the previous cropping behavior. A cached forward call
  with more than one token (chunked decoding) applies an explicit causal mask,
  so it stays causal like the uncached path.
- **Callers shift targets themselves.** `model.forward(input_ids, targets)`
  expects `targets` to already be the next-token sequence; it does not shift
  internally.

## License

MIT — see [LICENSE](LICENSE).