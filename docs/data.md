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
| Special tokens | `<\|pad\|>`, `<\|unk\|>`, `<\|bos\|>`, `<\|eos\|>` |

Byte-level BPE operates on raw bytes, so it can represent **any** UTF-8 text
without unknown-token fallbacks — a good fit for a small vocabulary.

The vocabulary size is a hard contract with the model: `config_model.py`
declares `vocab_size=4096`, and `prepare_data.py` asserts that the tokenizer's
vocabulary matches before writing any data. Changing one without the other
fails loudly at data-prep time (and would break embedding shapes otherwise).

### Retraining the tokenizer

`tokenizer_model/tokenizer_llm.py` retrains the tokenizer from scratch:

- It globs **all `*.txt` files** in a hardcoded directory
  (`/home/chp/projects/get_data_huggingface/datasets`) — edit the path before
  running it elsewhere.
- It trains with the same settings as above (`vocab_size=4096`,
  `min_frequency=2`, the four special tokens).
- It saves to **`data/tokenizer.json`**, *not* to
  `tokenizer_model/tokenizer.json`. The committed tokenizer is the one under
  `tokenizer_model/`, so after retraining you must copy the new file over (or
  point `--tokenizer` at the new path) — the two locations can drift.

After retraining, verify the vocabulary is still 4,096; if you change the
vocabulary size, update `vocab_size` in `config_model.py` in the same commit.

## The token-ID binary format

`prepare_data.py` converts a raw UTF-8 corpus into a flat binary file of
**unsigned 16-bit token IDs** (numpy `uint16`, no header, no delimiter):

```
data/train_ids.bin   # 57,815,470 tokens → 115,630,940 bytes (~116 MB)
data/val_ids.bin     # optional, with --split both
```

Load it with:

```python
import numpy as np
ids = np.fromfile("data/train_ids.bin", dtype=np.uint16)
```

The `uint16` format is only valid while `vocab_size < 65536`; `prepare_data.py`
asserts this.

### How it works

1. The corpus is read in **32 MB character chunks** (bounds peak memory) and
   each chunk is encoded with `add_special_tokens=False` — the corpus already
   contains `<|bos|>` markers, so no special tokens are added.
2. Encoded chunks are concatenated into one `uint16` array.
3. Depending on `--split`:
   - `train` (default): the whole corpus is written to `train_ids.bin`.
   - `both`: a **sequential** cut at `--ratio` (default 0.95) writes
     `train_ids.bin` + `val_ids.bin`. The split is positional, not shuffled —
     fine for a corpus with `<|bos|>`-delimited documents, but note that
     `train.py` samples random slices anyway and does not use `val_ids.bin`.
4. Summary stats are printed: total tokens, number of `<|bos|>` markers found,
   and wall-clock time.

### Usage

```bash
# default: whole corpus → data/train_ids.bin
.venv/bin/python prepare_data.py --input /path/to/corpus.txt

# with a validation slice
.venv/bin/python prepare_data.py --input /path/to/corpus.txt --split both --ratio 0.95
```

| Flag | Default | Description |
|---|---|---|
| `--input` | *(author's corpus path)* | Raw UTF-8 text file |
| `--tokenizer` | `tokenizer_model/tokenizer.json` | Tokenizer to use |
| `--out-dir` | `data` | Output directory |
| `--split` | `train` | `train` or `both` |
| `--ratio` | `0.95` | Train fraction when `--split both` |

## Corpus

The training corpus is ~268 MB of Vietnamese text
(`/home/chp/projects/get_data_huggingface/datasets/data_raw.txt`), which
tokenizes to **57,815,470 tokens** (~116 MB as `uint16`). It is not committed
to this repository (`data/` is gitignored); supply your own corpus via
`--input`.