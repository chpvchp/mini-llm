"""Smoke tests for generate.py.

The --chat path renders the prompt through the SFT chat template and prints
only the model's continuation. Uses the full default config: the repo tokenizer
emits ids up to 4095, so a small-config checkpoint could not index it — and
generating a few tokens is still fast on CPU.
"""

import subprocess
import sys
from pathlib import Path

import torch

from config_model import MiniLLMConfig
from model import MiniLLM
from train import save_checkpoint

REPO_ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_PATH = REPO_ROOT / "tokenizer_model" / "tokenizer.json"


def _make_checkpoint(tmp_path):
    torch.manual_seed(0)
    model = MiniLLM(MiniLLMConfig())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    ckpt_path = tmp_path / "ckpt.pt"
    save_checkpoint(model, optimizer, step=0, path=ckpt_path)
    return ckpt_path


class TestGenerateChat:
    def test_chat_mode_prints_continuation(self, tmp_path):
        ckpt_path = _make_checkpoint(tmp_path)
        result = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "generate.py"),
                "--checkpoint", str(ckpt_path),
                "--tokenizer", str(TOKENIZER_PATH),
                "--chat",
                "--system", "Bạn là trợ lý.",
                "--prompt", "Xin chào",
                "--max-new-tokens", "4",
                "--device", "cpu",
            ],
            capture_output=True,
            text=True,
            timeout=300,
            cwd=REPO_ROOT,
        )
        assert result.returncode == 0, result.stderr
        # Chat mode prints only the generated continuation (non-empty: at least
        # one token is always produced, even if it is <|eos|>).
        assert result.stdout.strip(), "expected a non-empty continuation"

    def test_system_without_chat_errors(self):
        # --system is rejected by the parser before any model loading
        result = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "generate.py"),
                "--system", "x",
                "--max-new-tokens", "1",
            ],
            capture_output=True,
            text=True,
            timeout=60,
            cwd=REPO_ROOT,
        )
        assert result.returncode != 0
        assert "--system requires --chat" in result.stderr


class TestGenerateArgValidation:
    def test_non_positive_max_new_tokens_errors(self):
        # A negative value used to produce an empty range() — generate()
        # silently returned the prompt unchanged, reading as a broken model.
        # The parser must reject it before any model loading.
        result = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "generate.py"),
                "--max-new-tokens", "-5",
            ],
            capture_output=True,
            text=True,
            timeout=60,
            cwd=REPO_ROOT,
        )
        assert result.returncode != 0
        assert "--max-new-tokens" in result.stderr


class TestGeneratePenalties:
    def test_penalty_flags_smoke(self, tmp_path):
        # --frequency-penalty/--presence-penalty flow through to generate()
        # without crashing; the continuation is still non-empty.
        ckpt_path = _make_checkpoint(tmp_path)
        result = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "generate.py"),
                "--checkpoint", str(ckpt_path),
                "--tokenizer", str(TOKENIZER_PATH),
                "--prompt", "Xin chào",
                "--max-new-tokens", "4",
                "--frequency-penalty", "1.5",
                "--presence-penalty", "0.5",
                "--device", "cpu",
            ],
            capture_output=True,
            text=True,
            timeout=300,
            cwd=REPO_ROOT,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip(), "expected a non-empty continuation"