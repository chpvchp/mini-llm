"""Regression tests for prepare_data.py and the tokenizer/config contract.

Guards the parallel tokenization helpers (byte-range splitting aligned to
<|bos|> document boundaries) and the vocab_size sync between the committed
tokenizer and MiniLLMConfig (AGENTS.md: changing one without the other
silently breaks embedding shapes).
"""

from pathlib import Path

import numpy as np
import pytest
from tokenizers import Tokenizer

import prepare_data
from config_model import MiniLLMConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_PATH = REPO_ROOT / "tokenizer_model" / "tokenizer.json"


@pytest.fixture(scope="module")
def tokenizer():
    return Tokenizer.from_file(str(TOKENIZER_PATH))


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    """Synthetic corpus wrapped in <|bos|> ... <|eos|> markers, like the real one.

    Large enough (8 documents, ~2 KB) that _split_ranges can find a <|bos|>
    boundary near every proportional split point.
    """
    docs = [
        f"Tai lieu so {i}: " + "noi dung lap lai de dai van ban hon. " * 8
        for i in range(8)
    ]
    text = "".join(f"<|bos|>{d}<|eos|>" for d in docs)
    path = tmp_path_factory.mktemp("data") / "corpus.txt"
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Tokenizer <-> config sync (the cheapest, highest-value guard)
# ---------------------------------------------------------------------------


class TestVocabSync:
    def test_tokenizer_vocab_matches_config(self, tokenizer):
        assert tokenizer.get_vocab_size() == MiniLLMConfig().vocab_size

    def test_special_tokens_present(self, tokenizer):
        for tok in ("<|bos|>", "<|eos|>", "<|pad|>", "<|unk|>"):
            assert tokenizer.token_to_id(tok) is not None


# ---------------------------------------------------------------------------
# _find_bos_at_or_after
# ---------------------------------------------------------------------------


class TestFindBosAtOrAfter:
    def test_finds_marker_at_or_after_offset(self, corpus):
        data = corpus.read_bytes()
        first = data.find(b"<|bos|>")
        with open(corpus, "rb") as f:
            assert prepare_data._find_bos_at_or_after(f, 0, len(data)) == first
            # offset inside the first document -> next marker
            assert prepare_data._find_bos_at_or_after(f, first + 1, len(data)) == (
                data.find(b"<|bos|>", first + 1)
            )

    def test_offset_exactly_on_marker_returns_it(self, corpus):
        data = corpus.read_bytes()
        first = data.find(b"<|bos|>")
        with open(corpus, "rb") as f:
            assert prepare_data._find_bos_at_or_after(f, first, len(data)) == first

    def test_returns_none_when_no_marker_ahead(self, corpus):
        data = corpus.read_bytes()
        last = data.rfind(b"<|bos|>")
        with open(corpus, "rb") as f:
            assert prepare_data._find_bos_at_or_after(f, last + 1, len(data)) is None


# ---------------------------------------------------------------------------
# _split_ranges
# ---------------------------------------------------------------------------


class TestSplitRanges:
    def test_ranges_cover_file_and_start_at_bos(self, corpus):
        size = corpus.stat().st_size
        ranges = prepare_data._split_ranges(str(corpus), 4)
        assert len(ranges) == 4
        assert ranges[0][0] == 0
        assert ranges[-1][1] == size
        for (s0, e0), (s1, e1) in zip(ranges, ranges[1:]):
            assert e0 == s1  # contiguous, no gaps or overlaps
        data = corpus.read_bytes()
        for start, _ in ranges[1:]:
            assert data[start : start + len(b"<|bos|>")] == b"<|bos|>"

    def test_empty_file(self, tmp_path):
        path = tmp_path / "empty.txt"
        path.write_bytes(b"")
        assert prepare_data._split_ranges(str(path), 3) == [(0, 0)] * 3

    def test_raises_when_no_marker_ahead(self, tmp_path):
        path = tmp_path / "nomarker.txt"
        path.write_text("khong co marker nao o day", encoding="utf-8")
        with pytest.raises(ValueError, match="--workers") as exc_info:
            prepare_data._split_ranges(str(path), 2)
        assert "<|bos|>" in str(exc_info.value)


# ---------------------------------------------------------------------------
# _encode_range: worker output equals sequential encoding
# ---------------------------------------------------------------------------


class TestEncodeRange:
    def test_matches_sequential_encoding(self, corpus, tokenizer, tmp_path):
        prepare_data._init_worker(str(TOKENIZER_PATH))  # sets the worker global
        text = corpus.read_text(encoding="utf-8")
        size = len(text.encode("utf-8"))

        out_path = tmp_path / "part.uint16"
        n_tokens = prepare_data._encode_range((str(corpus), 0, size, str(out_path)))

        ids = np.fromfile(out_path, dtype=np.uint16)
        expected = tokenizer.encode(text, add_special_tokens=False).ids
        assert n_tokens == len(expected)
        assert list(ids) == expected

    def test_range_boundaries_are_character_aligned(self, corpus, tokenizer, tmp_path):
        # Split at a <|bos|> boundary: concatenation of the two ranges must
        # equal encoding the whole file (the property parallel encoding relies on).
        prepare_data._init_worker(str(TOKENIZER_PATH))
        data = corpus.read_bytes()
        cut = data.find(b"<|bos|>", data.find(b"<|bos|>") + 1)  # second document
        size = len(data)

        p1, p2 = tmp_path / "p1.bin", tmp_path / "p2.bin"
        prepare_data._encode_range((str(corpus), 0, cut, str(p1)))
        prepare_data._encode_range((str(corpus), cut, size, str(p2)))

        combined = np.concatenate(
            [np.fromfile(p1, dtype=np.uint16), np.fromfile(p2, dtype=np.uint16)]
        )
        expected = tokenizer.encode(corpus.read_text(encoding="utf-8"), add_special_tokens=False).ids
        assert list(combined) == expected

    def test_chunk_cuts_at_bos_boundaries(self, corpus, tokenizer, tmp_path, monkeypatch):
        # The chunk-cut/carry-over path only triggers on multi-MB corpora in
        # production; shrink the I/O block and chunk size so this tiny file
        # exercises it. Output must still equal sequential encoding.
        monkeypatch.setattr(prepare_data, "BLOCK_BYTES", 100)
        monkeypatch.setattr(prepare_data, "CHUNK_CHARS", 200)
        prepare_data._init_worker(str(TOKENIZER_PATH))
        text = corpus.read_text(encoding="utf-8")
        size = len(text.encode("utf-8"))

        out_path = tmp_path / "chunked.uint16"
        n_tokens = prepare_data._encode_range((str(corpus), 0, size, str(out_path)))
        ids = np.fromfile(out_path, dtype=np.uint16)
        expected = tokenizer.encode(text, add_special_tokens=False).ids
        assert n_tokens == len(expected)
        assert list(ids) == expected