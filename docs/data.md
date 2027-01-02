# Data

This document covers the byte-level BPE tokenizer, the `uint16` token-ID
binary format produced by `prepare_data.py`, and how to retrain the tokenizer.

## The tokenizer

The committed tokenizer lives at `tokenizer_model/tokenizer.json` and is a
**byte-level BPE** trained with HuggingFace `tokenizers`:

| Property | Value |
|---|---|
| Algorithm | Byte-level BPE (`tokenizers.models.BPE`) |
| Vocabulary size | 4,096 |
| `min_frequency` | 2 |
| Pre-tokenizer | `ByteLevel(add_prefix_space=False)` |
| Decoder | `ByteLevel` |
| Unknown token | `<unk>` |
| Special tokens | `<\|pad\|>`, `<\|unk\|>`, `<\|bos\|>`, `<\|eos\|>`, `<\|system\|>`, `<\|user\|>`, `<\|assistant\|>`, `<\|end\|>` |

Byte-level BPE operates on raw bytes, so it can represent **any** UTF-8 text
without unknown-token fallbacks — a good fit for a small vocabulary. The
committed vocab was retrained on the 2 GB corpus (see Corpus below) and covers
every byte-level character that occurs there. Control characters (`\x00`–`\x1f`,
`\x7f`) are **not** in the vocab and the corpus contains none; a corpus with
control bytes would fail loudly at data-prep time with an unk-token error.

The vocabulary size is a hard contract with the model: `config_model.py`
declares `vocab_size=4096`, and `prepare_data.py` asserts that the tokenizer's
vocabulary matches before writing any data. Changing one without the other
fails loudly at data-prep time (and would break embedding shapes otherwise).

### Retraining the tokenizer

`tokenizer_model/tokenizer_llm.py` retrains the tokenizer from scratch:

- It globs **all `*.txt` files** in `--data-dir` (default:
  `/home/chp/projects/get_data_huggingface/datasets` — override the flag when
  running elsewhere).
- It trains with the same settings as above (`vocab_size=4096`,
  `min_frequency=2`, the eight special tokens — the four base tokens plus the
  four chat-template tokens `<|system|>`, `<|user|>`, `<|assistant|>`,
  `<|end|>` used by SFT).
- It saves to `--out`, which defaults to **`tokenizer_model/tokenizer.json`** —
  the canonical, committed tokenizer. Retraining overwrites it in place; pass
  `--out` to write somewhere else (e.g. a scratch copy) instead.

After retraining, verify the vocabulary is still 4,096; if you change the
vocabulary size, update `vocab_size` in `config_model.py` in the same commit.

> **Retraining shifts every BPE id.** The chat tokens were added by retraining
> from scratch (not by appending to the existing file), so all merge ids moved.
> After any retrain you must regenerate the token-ID binaries
> (`prepare_data.py`) and retrain the model — old `data/*.bin` and checkpoints
> refer to the previous id layout.

## The token-ID binary format

`prepare_data.py` converts a raw UTF-8 corpus into a flat binary file of
**unsigned 16-bit token IDs** (numpy `uint16`, no header, no delimiter):

```
data/train_ids.bin   # uint16 token IDs, no header
data/val_ids.bin     # optional, with --split both
```

`data/` currently holds `train_ids.bin` (~876 MB, ~437M tokens) and
`val_ids.bin` (~46 MB), regenerated from the 2 GB corpus with the commands
below. Both are gitignored — regenerate them any time.

Load it with:

```python
import numpy as np
ids = np.fromfile("data/train_ids.bin", dtype=np.uint16)
```

The `uint16` format is only valid while `vocab_size < 65536`; `prepare_data.py`
asserts this.

### How it works

Encoding is parallel (`--workers`, default 6):

1. The corpus is split into byte ranges (~8 MB each, several per worker) that
   each start at a `<|bos|>` document boundary (range 0 starts at byte 0; each
   later range starts at the first `<|bos|>` at or after its proportional
   target). `<|bos|>` is pure ASCII, so byte offsets are always
   character-aligned in the UTF-8 file. Workers pull ranges from the pool, so
   the progress bar updates every few seconds even on a multi-GB corpus. A
   corpus too small for the requested number of ranges fails with an error
   suggesting fewer `--workers` (or a larger corpus).
2. Each range is decoded incrementally, accumulated until it reaches
   **`CHUNK_CHARS` (1M) characters**, then cuts at the last `<|bos|>`
   document boundary: the whole documents before the cut are encoded with
   `add_special_tokens=False` (the corpus already contains `<|bos|>` markers,
   so none are added), and the remainder — starting with `<|bos|>` — is carried
   over to the next block. Cutting at `<|bos|>` boundaries keeps every chunk
   aligned with the tokenizer's special tokens, so the output is **identical to
   encoding the whole file at once**, while peak memory stays around a few
   hundred MB per worker. Each worker writes its `uint16` tokens to a temp file
   and returns the token count.
3. The main process concatenates the parts in order, applying the `--split`
   cut on the fly:
   - `train` (default): the whole corpus is written to `train_ids.bin`.
   - `both`: a **sequential** cut at `--ratio` (default 0.95) writes
     `train_ids.bin` + `val_ids.bin`. The split is positional, not shuffled —
     fine for a corpus with `<|bos|>`-delimited documents. `train.py` uses
     `val_ids.bin` as its default `--val-data` for periodic validation; the
     training batches themselves are random slices of `train_ids.bin`.
4. A tqdm bar tracks completed worker ranges; summary stats are printed:
   total tokens, number of `<|bos|>` markers found, and wall-clock time.

### Usage

```bash
# default: whole corpus → data/train_ids.bin
.venv/bin/python prepare_data.py --input /path/to/corpus.txt

# with a validation slice
.venv/bin/python prepare_data.py --input /path/to/corpus.txt --split both --ratio 0.95
```

| Flag | Default | Description |
|---|---|---|
| `--input` | `/home/chp/projects/get_data_huggingface/datasets/data_raw_2gb.txt` | Raw UTF-8 text file |
| `--tokenizer` | `tokenizer_model/tokenizer.json` | Tokenizer to use |
| `--out-dir` | `data` | Output directory |
| `--workers` | `6` | Parallel encoding processes (`1` = sequential) |
| `--split` | `train` | `train` or `both` |
| `--ratio` | `0.95` | Train fraction when `--split both` |
| `--tmp-dir` | — | Parent directory for the temporary part files (default: system temp dir; use when `/tmp` is a small tmpfs) |

## Corpus

The training corpus is ~2.15 GB of Vietnamese text
(`/home/chp/projects/get_data_huggingface/datasets/data_raw_2gb.txt`), which
tokenizes to roughly **460M tokens** (~920 MB as `uint16`; the exact count is
printed by `prepare_data.py`). It replaces the old ~268 MB `data_raw.txt`
corpus. It is not committed to this repository (`data/` is gitignored); supply
your own corpus via `--input`.
