"""Tokenize the raw corpus into flat uint16 token-ID binary files.

Reads the raw text, encodes it with the repo's Byte-level BPE tokenizer,
and saves raw binary files (numpy uint16, load with np.fromfile):

  --split train (default): all tokens  -> <out-dir>/train_ids.bin
  --split both:            split by --ratio (sequential cut) ->
                           <out-dir>/train_ids.bin + <out-dir>/val_ids.bin

The corpus already contains <|bos|> markers, so tokens are encoded with
add_special_tokens=False.

The corpus is encoded in streaming chunks (CHUNK_CHARS) cut at <|bos|>
document boundaries to bound peak memory. Every document is wrapped in
<|bos|> ... <|eos|>, and these are special tokens the tokenizer recognizes
as whole units independent of context, so cutting at <|bos|> boundaries keeps
each chunk aligned with the tokenizer — the output is identical to encoding
the entire file at once, at a fraction of the RAM.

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
from tqdm import tqdm

from config_model import MiniLLMConfig

# Characters per encoding chunk (bounds peak memory to a few hundred MB)
CHUNK_CHARS = 1_000_000
# Characters read per I/O block (smaller than CHUNK_CHARS to bound read memory)
BLOCK_CHARS = 1 * 1024 * 1024
# Document marker: the corpus wraps each document in <|bos|> ... <|eos|>.
# Chunks are cut at <|bos|> boundaries so every chunk starts with a special
# token and ends at a document boundary.
BOS_MARKER = "<|bos|>"


def count_chars(path: str) -> int:
    """Count the characters in a text file (one read pass, no tokenizing)."""
    n = 0
    with open(path, encoding="utf-8") as f:
        while block := f.read(BLOCK_CHARS):
            n += len(block)
    return n


def encode_streaming(
    tokenizer: Tokenizer, path: str, chunk_chars: int = CHUNK_CHARS, progress: bool = True
) -> np.ndarray:
    """Encode a text file in chunks cut at <|bos|> document boundaries.

    Text is accumulated until it reaches ``chunk_chars``, then cut at the last
    complete ``<|bos|>`` marker: everything before the cut is a run of whole
    documents and is encoded; the remainder (starting with ``<|bos|>``) is kept
    as carry for the next block. At EOF the remaining carry is encoded. Because
    <|bos|>/<|eos|> are special tokens recognized as whole units regardless of
    context, this produces exactly the same token stream as encoding the whole
    file at once, while peak memory stays around ``chunk_chars`` worth of text.

    When ``progress`` is True (the default), the file is first read once to
    count its characters, so the tqdm bar on stderr can show the percentage
    processed along with the rate and ETA.

    Raises ValueError if a chunk-sized window contains no <|bos|> marker (the
    corpus is expected to have document markers throughout).
    """
    chunks: list[np.ndarray] = []
    carry = ""
    total = count_chars(path) if progress else None
    with open(path, encoding="utf-8") as f, tqdm(
        total=total, unit="chars", unit_scale=True, disable=not progress
    ) as pbar:
        while True:
            block = f.read(BLOCK_CHARS)
            pbar.update(len(block))
            buf = carry + block
            if not buf:
                break
            if not block:  # EOF: encode whatever remains
                chunks.append(np.asarray(tokenizer.encode(buf, add_special_tokens=False).ids, dtype=np.uint16))
                break
            if len(buf) >= chunk_chars:
                cut = buf.rfind(BOS_MARKER)
                if cut == -1:
                    raise ValueError(
                        f"no {BOS_MARKER!r} marker found in the first {len(buf):,} characters; "
                        "this script requires a corpus with <|bos|> document markers"
                    )
                chunks.append(np.asarray(tokenizer.encode(buf[:cut], add_special_tokens=False).ids, dtype=np.uint16))
                carry = buf[cut:]
            else:
                carry = buf
    if not chunks:
        return np.empty(0, dtype=np.uint16)
    return np.concatenate(chunks)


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

    # Stream the corpus in chunks (see encode_streaming) to bound peak memory
    t0 = time.time()
    all_ids = encode_streaming(tokenizer, args.input)
    print(f"Encoded {all_ids.shape[0]:,} tokens in {time.time() - t0:.1f}s")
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
