"""Shared pytest fixtures for the MiniLLM regression suite.

Tests use a small config + synthetic data so they run fast on CPU and never
touch the gitignored data/ or checkpoints/ directories.
"""

import numpy as np
import pytest
import torch

from config_model import MiniLLMConfig
from model import MiniLLM


@pytest.fixture
def small_config() -> MiniLLMConfig:
    """A tiny config (fast on CPU) that still exercises every model path."""
    return MiniLLMConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=2,
        d_ff=64,
        max_seq_len=32,
    )


@pytest.fixture
def small_model(small_config) -> MiniLLM:
    torch.manual_seed(0)
    return MiniLLM(small_config)


@pytest.fixture
def synthetic_tokens() -> torch.Tensor:
    """int32 token stream (matches the on-disk dataset dtype) for train tests."""
    rng = np.random.default_rng(1337)
    return torch.from_numpy(rng.integers(0, 64, size=4096, dtype=np.int32))


@pytest.fixture
def cpu_device() -> torch.device:
    return torch.device("cpu")