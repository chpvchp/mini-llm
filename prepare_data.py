"""Tokenize the raw corpus into flat uint16 token-ID binary files.

Reads the raw text, encodes it with the repo's Byte-level BPE tokenizer,
and saves raw binary files (numpy uint16, load with np.fromfile):

  --split train (default): all tokens  -> <out-dir>/train_ids.bin
  --split both:            split by --ratio (sequential cut) ->
                           <out-dir>/train_ids.bin + <out-dir>/val_ids.bin

The corpus already contains <|bos|> markers, so tokens are encoded with
add_special_tokens=False.

Encoding is parallel (--workers, default 6): the file is split into byte
ranges (several per worker, ~8 MB each) that each start at a <|bos|>
document boundary; workers pull ranges from the pool and encode them in
streaming chunks (CHUNK_CHARS) cut at <|bos|> boundaries, writing uint16
tokens to per-range temp files, and the main process concatenates the parts
in order. Because <|bos|>/<|eos|> are special tokens the tokenizer
recognizes as whole units independent of context, cutting at <|bos|>
boundaries keeps every chunk aligned with the tokenizer — the output is
identical to encoding the entire file at once, at a fraction of the RAM.

Usage:
    .venv/bin/python prepare_data.py
    .venv/bin/python prepare_data.py --split both --ratio 0.9
    .venv/bin/python prepare_data.py --workers 12 --input /path/to/corpus.txt --out-dir data
"""

import argparse
import codecs
import os
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
from tqdm import tqdm

from config_model import MiniLLMConfig

# Characters per encoding chunk (bounds per-worker peak memory to a few hundred MB)
CHUNK_CHARS = 1_000_000
# Bytes read per I/O block inside a worker (small, to bound read memory)
BLOCK_BYTES = 1 * 1024 * 1024
# Document marker: the corpus wraps each document in <|bos|> ... <|eos|>.
# Chunks and worker ranges are cut at <|bos|> boundaries so every chunk
# starts with a special token and ends at a document boundary.
BOS_MARKER = "<|bos|>"
BOS_BYTES = BOS_MARKER.encode("ascii")
# Bytes scanned per step when locating the next <|bos|> for a range boundary
# (documents are a few KB, so a few MB is ample; the scan loops if needed)
BOS_SCAN_WINDOW = 4 * 1024 * 1024
# Target bytes per range (~8 MB encodes in ~4 s per worker, so the progress
# bar updates smoothly even on a multi-GB corpus) and the per-worker cap
RANGE_BYTES = 8 * 1024 * 1024
MAX_RANGES_PER_WORKER = 40

# Per-worker tokenizer, loaded once per process by _init_worker
_tokenizer: Tokenizer | None = None


def _init_worker(tokenizer_path: str) -> None:
    """Load the tokenizer once per worker process (ProcessPoolExecutor initializer)."""
    global _tokenizer
    _tokenizer = Tokenizer.from_file(tokenizer_path)


def _encode_chunk(out, text: str) -> int:
    """Encode text and append its uint16 ids to the open part file; return the count."""
    ids = _tokenizer.encode(text, add_special_tokens=False).ids
    out.write(np.asarray(ids, dtype=np.uint16).tobytes())
    return len(ids)


def _encode_range(job: tuple) -> int:
    """Encode byte range [start, end) of the corpus into a temp uint16 file.

    The range starts at a <|bos|> boundary (or at byte 0), so the chunk cuts
    below are aligned with the tokenizer and the concatenation of all ranges
    equals encoding the whole file. Text is decoded incrementally (range
    boundaries are character-aligned), accumulated until CHUNK_CHARS, then cut
    at the last complete <|bos|> marker; the remainder is carried over. At the
    end of the range the remaining carry is encoded. Returns the token count.

    Raises ValueError if a chunk-sized window contains no <|bos|> marker (the
    corpus is expected to have document markers throughout).
    """
    path, start, end, out_path = job
    n_tokens = 0
    decoder = codecs.getincrementaldecoder("utf-8")()
    carry = ""
    with open(path, "rb") as f, open(out_path, "wb") as out:
        f.seek(start)
        remaining = end - start
        while True:
            block = f.read(min(BLOCK_BYTES, remaining))
            if not block:
                if remaining > 0:
                    raise ValueError(
                        f"unexpected end of file reading byte range [{start}, {end})"
                    )
                break
            remaining -= len(block)
            text = decoder.decode(block, final=(remaining == 0))
            buf = carry + text
            if remaining == 0:  # end of range: encode whatever remains
                if buf:
                    n_tokens += _encode_chunk(out, buf)
                break
            if len(buf) >= CHUNK_CHARS:
                cut = buf.rfind(BOS_MARKER)
                if cut == -1:
                    raise ValueError(
                        f"no {BOS_MARKER!r} marker found in a {CHUNK_CHARS:,}-character window; "
                        "this script requires a corpus with <|bos|> document markers"
                    )
                n_tokens += _encode_chunk(out, buf[:cut])
                carry = buf[cut:]
            else:
                carry = buf
    return n_tokens


def _find_bos_at_or_after(f, offset: int, size: int) -> int | None:
    """Byte offset of the first <|bos|> at or after offset, or None if there is none."""
    while offset < size:
        f.seek(offset)
        data = f.read(BOS_SCAN_WINDOW)
        pos = data.find(BOS_BYTES)
        if pos != -1:
            return offset + pos
        if offset + len(data) >= size:
            return None
        # step back 6 bytes so a marker straddling the window edge is not missed
        offset += len(data) - (len(BOS_BYTES) - 1)
    return None


def _split_ranges(path: str, n_ranges: int) -> list[tuple[int, int]]:
    """Split the file into n_ranges byte ranges, each starting at a <|bos|> boundary.

    <|bos|> is pure ASCII, so byte offsets of its occurrences are always
    character-aligned in the UTF-8 file. Range 0 starts at byte 0; each later
    range starts at the first <|bos|> at or after its proportional target
    (and strictly after the previous boundary).
    """
    size = os.path.getsize(path)
    if size == 0:
        return [(0, 0)] * n_ranges
    starts = [0]
    with open(path, "rb") as f:
        for i in range(1, n_ranges):
            target = max(i * size // n_ranges, starts[-1] + 1)
            pos = _find_bos_at_or_after(f, target, size)
            if pos is None:
                raise ValueError(
                    f"no {BOS_MARKER!r} marker found at or after byte {target:,}; "
                    f"cannot split the corpus into {n_ranges} ranges — the corpus "
                    f"may be too small for this many ranges (try fewer --workers "
                    f"or a larger corpus)"
                )
            starts.append(pos)
    starts.append(size)
    return [(starts[i], starts[i + 1]) for i in range(n_ranges)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default="/home/chp/projects/get_data_huggingface/datasets/data_raw_2gb.txt",
    )
    parser.add_argument("--tokenizer", default="tokenizer_model/tokenizer.json")
    parser.add_argument("--out-dir", default="data")
    parser.add_argument(
        "--workers",
        type=int,
        default=6,
        help="number of parallel encoding processes (1 = sequential)",
    )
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
    parser.add_argument(
        "--tmp-dir",
        default=None,
        help="parent directory for the temporary part files (default: the system "
        "temp dir; use this when /tmp is a small tmpfs and the corpus is large)",
    )
    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be >= 1")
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

    input_path = str(Path(args.input).resolve())
    tokenizer_path = str(Path(args.tokenizer).resolve())

    t0 = time.time()
    if args.tmp_dir:
        Path(args.tmp_dir).mkdir(parents=True, exist_ok=True)
    # mkdtemp creates its own subdirectory, so cleanup below only removes our
    # parts — never the user-supplied --tmp-dir itself
    tmp_dir = tempfile.mkdtemp(prefix="mini_llm_prepare_", dir=args.tmp_dir)
    try:
        # Split the corpus into <|bos|-aligned byte ranges; several ranges per
        # worker keep the progress bar updating smoothly on large corpora
        size = os.path.getsize(input_path)
        n_ranges = min(
            max(args.workers, size // RANGE_BYTES),
            args.workers * MAX_RANGES_PER_WORKER,
        )
        ranges = _split_ranges(input_path, n_ranges)
        part_paths = [
            os.path.join(tmp_dir, f"part_{i:05d}.bin") for i in range(len(ranges))
        ]
        jobs = [
            (input_path, start, end, part)
            for (start, end), part in zip(ranges, part_paths)
        ]

        # Workers pull ranges from the pool; the bar tracks completed ranges
        n_total = 0
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(tokenizer_path,),
        ) as pool:
            futures = [pool.submit(_encode_range, job) for job in jobs]
            try:
                with tqdm(total=len(jobs), unit="range") as pbar:
                    for future in as_completed(futures):
                        n_total += future.result()
                        pbar.update(1)
            except BaseException:
                # On error or Ctrl+C, don't wait for the remaining ranges
                pool.shutdown(cancel_futures=True)
                raise
        print(f"Encoded {n_total:,} tokens in {time.time() - t0:.1f}s ({args.workers} workers)")

        # Concatenate the parts in order, applying the --ratio split on the fly
        bos_id = tokenizer.token_to_id("<|bos|>")
        split_idx = int(n_total * args.ratio) if args.split == "both" else n_total
        n_bos = 0
        written = 0
        train_path = out_dir / "train_ids.bin"
        val_path = out_dir / "val_ids.bin"
        with ExitStack() as stack:
            f_train = stack.enter_context(open(train_path, "wb"))
            f_val = (
                stack.enter_context(open(val_path, "wb"))
                if args.split == "both"
                else None
            )
            for part in part_paths:
                arr = np.fromfile(part, dtype=np.uint16)
                if bos_id is not None:
                    n_bos += int(np.count_nonzero(arr == bos_id))
                take_train = max(0, min(len(arr), split_idx - written))
                if take_train:
                    f_train.write(arr[:take_train].tobytes())
                if f_val is not None and len(arr) > take_train:
                    f_val.write(arr[take_train:].tobytes())
                written += len(arr)
        assert written == n_total, "concatenated token count mismatch"

        paths = [train_path] + ([val_path] if args.split == "both" else [])
        for path in paths:
            print(f"Wrote {path} ({path.stat().st_size / 1e6:.0f} MB)")
        print(
            f"{n_total:,} tokens total; found {n_bos:,} <|bos|> markers; "
            f"took {time.time() - t0:.1f}s"
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()