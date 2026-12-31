"""Tokenize the raw corpus into flat uint16 token-ID binary files.

Reads the raw text, encodes it with the repo's Byte-level BPE tokenizer,
and saves raw binary files (numpy uint16, load with np.fromfile):

  --split train (default): all tokens  -> <out-dir>/train_ids.bin
  --split both:            split by --ratio (sequential cut) ->
                           <out-dir>/train_ids.bin + <out-dir>/val_ids.bin

The corpus already contains <|bos|> markers, so tokens are encoded with
add_special_tokens=False.

Usage:
    .venv/bin/python prepare_data.py
    .venv/bin/python prepare_data.py --split both --ratio 0.9
    .venv/bin/python prepare_data.py --input /path/to/corpus.txt --out-dir data
"""

import argparse
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from config_model import MiniLLMConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default="/home/chp/projects/get_data_huggingface/datasets/data_raw.txt",
    )
    parser.add_argument("--tokenizer", default="tokenizer_model/tokenizer.json")
    parser.add_argument("--out-dir", default="data")
    parser.add_argument(
        "--split",
        choices=["train", "both"],
        default="train",
        help="train: write the full corpus to train_ids.bin; both: also write a val_ids.bin slice",
    )
    parser.add_argument(
        "--ratio",
        type=float,
        default=0.95,
        help="train fraction of the corpus when --split both (ignored otherwise)",
    )
    args = parser.parse_args()

    if args.split == "both":
        assert 0.0 < args.ratio < 1.0, "--ratio must be in (0, 1) when --split both"

    config = MiniLLMConfig()
    tokenizer = Tokenizer.from_file(args.tokenizer)
    vocab_size = tokenizer.get_vocab_size()
    assert vocab_size == config.vocab_size, (
        f"tokenizer vocab ({vocab_size}) != config.vocab_size ({config.vocab_size})"
    )
    assert vocab_size < 65536, "vocab too large for the uint16 binary format"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Encode the whole corpus in one pass: chunked encoding would split BPE
    # merges across chunk boundaries and corrupt tokens at the seams. The
    # corpus (~268 MB) fits comfortably in memory.
    t0 = time.time()
    with open(args.input, encoding="utf-8") as f:
        text = f.read()
    print(f"Read {len(text):,} chars in {time.time() - t0:.1f}s; encoding...")
    t1 = time.time()
    all_ids = np.asarray(tokenizer.encode(text, add_special_tokens=False).ids, dtype=np.uint16)
    print(f"Encoded {all_ids.shape[0]:,} tokens in {time.time() - t1:.1f}s")
    n_total = int(all_ids.shape[0])

    def save(arr: np.ndarray, name: str) -> Path:
        path = out_dir / name
        arr.tofile(path)
        return path

    if args.split == "train":
        # Default: the whole corpus goes to training
        paths = [save(all_ids, "train_ids.bin")]
    else:
        split_idx = int(n_total * args.ratio)
        paths = [
            save(all_ids[:split_idx], "train_ids.bin"),
            save(all_ids[split_idx:], "val_ids.bin"),
        ]

    bos_id = tokenizer.token_to_id("<|bos|>")
    n_bos = int(np.count_nonzero(all_ids == bos_id)) if bos_id is not None else 0
    for path in paths:
        print(f"Wrote {path} ({path.stat().st_size / 1e6:.0f} MB)")
    print(
        f"{n_total:,} tokens total; found {n_bos:,} <|bos|> markers; "
        f"took {time.time() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
