"""Regression tests for train.py.

Guards the checkpoint contract (issue #3: best_val + RNG persistence), the LR
schedule, gradient accumulation (issue #5), the SFT step (train_step_sft),
int32 dataset handling (issue #6), and fail-fast argument validation.
"""

import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch

from model import MiniLLM
from sft_data import get_sft_batch
from train import (
    get_batch,
    load_checkpoint,
    load_checkpoint_config,
    lr_at,
    save_checkpoint,
    train_step,
    train_step_sft,
    validate_args,
)


def _make_model_optimizer(config):
    torch.manual_seed(0)
    model = MiniLLM(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    return model, optimizer


# ---------------------------------------------------------------------------
# Checkpoint save/load (issue #3)
# ---------------------------------------------------------------------------


class TestCheckpoint:
    def test_roundtrip_preserves_everything(self, tmp_path, small_config):
        model, optimizer = _make_model_optimizer(small_config)
        path = tmp_path / "ckpt.pt"
        save_checkpoint(model, optimizer, step=42, path=path, best_val=1.234)

        model2, ckpt = load_checkpoint(path, torch.device("cpu"))
        for p1, p2 in zip(model.parameters(), model2.parameters()):
            assert torch.equal(p1, p2)
        assert ckpt["config"] == small_config.__dict__
        assert ckpt["step"] == 42
        assert ckpt["best_val"] == 1.234

    def test_load_checkpoint_config_reads_config(self, tmp_path, small_config):
        # The resume/init-from validation path reads the config without
        # rebuilding the model; it must round-trip the saved config exactly.
        model, optimizer = _make_model_optimizer(small_config)
        path = tmp_path / "ckpt.pt"
        save_checkpoint(model, optimizer, step=0, path=path)
        assert load_checkpoint_config(path) == small_config

    def test_rng_state_is_saved_and_restores_batch_stream(self, tmp_path, small_config):
        model, optimizer = _make_model_optimizer(small_config)
        path = tmp_path / "ckpt.pt"
        torch.manual_seed(7)
        save_checkpoint(model, optimizer, step=1, path=path)
        expected = torch.randint(0, 100, (5,))  # first draw after the saved state

        # A different seed must not matter once the saved RNG state is restored
        torch.manual_seed(999)
        torch.randint(0, 1000, (3,))  # perturb the stream
        _, ckpt = load_checkpoint(path, torch.device("cpu"))
        torch.set_rng_state(ckpt["rng"].cpu())
        assert torch.equal(torch.randint(0, 100, (5,)), expected)

    def test_legacy_checkpoint_without_best_val_loads(self, tmp_path, small_config):
        # Checkpoints written before issue #3 have no "best_val" key; the
        # resume path uses ckpt.get("best_val", None), so loading must not crash.
        model, optimizer = _make_model_optimizer(small_config)
        path = tmp_path / "legacy.pt"
        save_checkpoint(model, optimizer, step=5, path=path, best_val=0.5)
        state = torch.load(path, map_location="cpu")
        del state["best_val"]
        torch.save(state, path)

        model2, ckpt = load_checkpoint(path, torch.device("cpu"))
        assert ckpt.get("best_val", None) is None
        assert ckpt["step"] == 5

    def test_resume_with_legacy_checkpoint_runs_end_to_end(
        self, tmp_path, small_config
    ):
        # Full train.py --resume path against a checkpoint missing "best_val"
        # (pre-#3 format). Uses the small config so it stays fast on CPU.
        repo_root = Path(__file__).resolve().parents[1]
        data = tmp_path / "synthetic.bin"
        rng = np.random.default_rng(0)
        rng.integers(0, small_config.vocab_size, size=4096, dtype=np.uint16).tofile(data)

        ckpt_path = tmp_path / "ckpt.pt"
        model, _ = _make_model_optimizer(small_config)
        # Same optimizer structure as train.py main() (decay / no_decay groups),
        # otherwise load_state_dict rejects the parameter-group mismatch
        decay, no_decay = [], []
        for _, param in model.named_parameters():
            (decay if param.ndim >= 2 else no_decay).append(param)
        optimizer = torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": 0.1},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=3e-4,
            betas=(0.9, 0.95),
        )
        save_checkpoint(model, optimizer, step=0, path=ckpt_path, best_val=0.5)
        state = torch.load(ckpt_path, map_location="cpu")
        del state["best_val"]
        torch.save(state, ckpt_path)

        result = subprocess.run(
            [
                sys.executable,
                str(repo_root / "train.py"),
                "--data", str(data),
                "--checkpoint", str(ckpt_path),
                "--resume",
                "--max-steps", "1",
                "--batch-size", "2",
                "--block-size", "16",
                "--eval-every", "1000",
                "--save-every", "1000",
                "--log-interval", "1",
                "--device", "cpu",
                "--dtype", "fp32",
                "--val-data", str(tmp_path / "nonexistent.bin"),
            ],
            capture_output=True,
            text=True,
            timeout=300,
            cwd=repo_root,
        )
        assert result.returncode == 0, result.stderr
        assert "Saved checkpoint" in result.stdout + result.stderr

    def test_init_from_loads_weights_but_fresh_optimizer(self, tmp_path, small_config):
        # --init-from: load weights from a checkpoint, but start_step=0 and fresh AdamW.
        repo_root = Path(__file__).resolve().parents[1]
        data = tmp_path / "synthetic.bin"
        rng = np.random.default_rng(0)
        rng.integers(0, small_config.vocab_size, size=4096, dtype=np.uint16).tofile(data)

        ckpt_path = tmp_path / "pretrain.pt"
        model, _ = _make_model_optimizer(small_config)
        decay, no_decay = [], []
        for _, param in model.named_parameters():
            (decay if param.ndim >= 2 else no_decay).append(param)
        optimizer = torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": 0.1},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=3e-4,
            betas=(0.9, 0.95),
        )
        save_checkpoint(model, optimizer, step=42, path=ckpt_path, best_val=0.5)

        new_ckpt_path = tmp_path / "new_latest.pt"
        result = subprocess.run(
            [
                sys.executable,
                str(repo_root / "train.py"),
                "--data", str(data),
                "--init-from", str(ckpt_path),
                "--checkpoint", str(new_ckpt_path),
                "--max-steps", "2",
                "--batch-size", "2",
                "--block-size", "16",
                "--eval-every", "1000",
                "--save-every", "1000",
                "--log-interval", "1",
                "--device", "cpu",
                "--dtype", "fp32",
                "--val-data", str(tmp_path / "nonexistent.bin"),
            ],
            capture_output=True,
            text=True,
            timeout=300,
            cwd=repo_root,
        )
        assert result.returncode == 0, result.stderr
        output = result.stdout + result.stderr
        assert "init from" in output
        # The new checkpoint must have step=2 (not 44), proving start_step=0
        assert new_ckpt_path.exists()
        new_model, new_ckpt = load_checkpoint(new_ckpt_path, torch.device("cpu"))
        assert new_ckpt["step"] == 2
        # Weights must have changed from the init checkpoint (2 training steps ran)
        init_model, _ = load_checkpoint(ckpt_path, torch.device("cpu"))
        assert any(
            not torch.equal(p1, p2)
            for p1, p2 in zip(init_model.parameters(), new_model.parameters())
        )

    def test_init_from_validates_block_size_against_checkpoint_config(
        self, tmp_path, small_config
    ):
        # --init-from rebuilds the model from the checkpoint's config, so
        # --block-size must be validated against that max_seq_len (32 here),
        # not the default config's 1024. Before the fix, block_size=64 passed
        # validation and training crashed with an AssertionError at step 1.
        repo_root = Path(__file__).resolve().parents[1]
        ckpt_path = tmp_path / "small.pt"
        model, optimizer = _make_model_optimizer(small_config)
        save_checkpoint(model, optimizer, step=0, path=ckpt_path)

        result = subprocess.run(
            [
                sys.executable,
                str(repo_root / "train.py"),
                "--init-from", str(ckpt_path),
                "--block-size", "64",  # > small_config.max_seq_len (32), <= default 1024
                "--device", "cpu",
            ],
            capture_output=True,
            text=True,
            timeout=300,
            cwd=repo_root,
        )
        assert result.returncode != 0
        assert "--block-size" in result.stderr

    def test_resume_and_init_from_are_mutually_exclusive(self, tmp_path):
        repo_root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [
                sys.executable,
                str(repo_root / "train.py"),
                "--resume",
                "--init-from", "dummy.pt",
                "--max-steps", "1",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            cwd=repo_root,
        )
        assert result.returncode != 0
        assert "mutually exclusive" in result.stderr

    @pytest.mark.parametrize(
        "max_steps,save_every,expected",
        [
            # Last step is a multiple of save-every: the loop already saved at
            # that step, so the final save must be skipped (no redundant write)
            (4, 2, "Checkpoint already saved at step 4"),
            # Last step is mid-interval: the final save is the only one
            (3, 2, "Saved checkpoint (step 3)"),
            # Loop never ran (--max-steps 0): the final save is the only one
            (0, 2, "Saved checkpoint (step 0)"),
        ],
    )
    def test_final_save_skipped_when_loop_already_saved(
        self, tmp_path, small_config, max_steps, save_every, expected
    ):
        repo_root = Path(__file__).resolve().parents[1]
        data = tmp_path / "synthetic.bin"
        rng = np.random.default_rng(0)
        rng.integers(0, small_config.vocab_size, size=4096, dtype=np.uint16).tofile(data)

        result = subprocess.run(
            [
                sys.executable,
                str(repo_root / "train.py"),
                "--data", str(data),
                "--checkpoint", str(tmp_path / "ckpt.pt"),
                "--max-steps", str(max_steps),
                "--batch-size", "2",
                "--block-size", "16",
                "--eval-every", "1000",
                "--save-every", str(save_every),
                "--log-interval", "1000",
                "--device", "cpu",
                "--dtype", "fp32",
                "--val-data", str(tmp_path / "nonexistent.bin"),
            ],
            capture_output=True,
            text=True,
            timeout=300,
            cwd=repo_root,
        )
        assert result.returncode == 0, result.stderr
        output = result.stdout + result.stderr
        assert expected in output
        assert (tmp_path / "ckpt.pt").exists()
        if max_steps == 4:
            assert "Saved checkpoint (step 4)" not in output


# ---------------------------------------------------------------------------
# LR schedule
# ---------------------------------------------------------------------------


class TestLrSchedule:
    def test_warmup_is_linear(self):
        peak, warmup, max_steps = 1e-3, 10, 100
        assert lr_at(0, warmup, max_steps, peak) == pytest.approx(peak / warmup)
        assert lr_at(warmup - 1, warmup, max_steps, peak) == pytest.approx(peak)
        lrs = [lr_at(s, warmup, max_steps, peak) for s in range(warmup)]
        assert lrs == sorted(lrs)  # monotonically increasing

    def test_cosine_decay_reaches_floor_at_max_steps(self):
        peak, warmup, max_steps, min_ratio = 1e-3, 10, 100, 0.1
        assert lr_at(warmup, warmup, max_steps, peak) == pytest.approx(peak)
        assert lr_at(max_steps, warmup, max_steps, peak) == pytest.approx(
            min_ratio * peak
        )
        mid = lr_at((warmup + max_steps) // 2, warmup, max_steps, peak)
        assert min_ratio * peak < mid < peak

    def test_beyond_max_steps_stays_at_floor(self):
        peak, warmup, max_steps, min_ratio = 1e-3, 10, 100, 0.1
        assert lr_at(max_steps + 500, warmup, max_steps, peak) == pytest.approx(
            min_ratio * peak
        )


# ---------------------------------------------------------------------------
# get_batch (issue #6: int32 dataset, long targets)
# ---------------------------------------------------------------------------


class TestGetBatch:
    def test_returns_long_tensors_of_expected_shape(self, synthetic_tokens, cpu_device):
        x, y = get_batch(synthetic_tokens, block_size=16, batch_size=3, device=cpu_device)
        assert x.dtype == torch.long  # cross_entropy requires Long targets
        assert y.dtype == torch.long
        assert x.shape == (3, 16)
        assert y.shape == (3, 16)

    def test_targets_are_shifted_by_one(self, cpu_device):
        src = torch.arange(1000, dtype=torch.int32)
        gen = torch.Generator().manual_seed(5)
        x, y = get_batch(src, block_size=8, batch_size=2, device=cpu_device, generator=gen)

        gen2 = torch.Generator().manual_seed(5)
        ix = torch.randint(src.numel() - 8 - 1, (2,), generator=gen2)
        assert torch.equal(x, torch.stack([src[i : i + 8] for i in ix]).long())
        assert torch.equal(
            y, torch.stack([src[i + 1 : i + 9] for i in ix]).long()
        )

    def test_generator_makes_sampling_reproducible(self, synthetic_tokens, cpu_device):
        gen_a = torch.Generator().manual_seed(11)
        gen_b = torch.Generator().manual_seed(11)
        x1, y1 = get_batch(synthetic_tokens, 16, 2, cpu_device, generator=gen_a)
        x2, y2 = get_batch(synthetic_tokens, 16, 2, cpu_device, generator=gen_b)
        assert torch.equal(x1, x2)
        assert torch.equal(y1, y2)


# ---------------------------------------------------------------------------
# Gradient accumulation (issue #5)
# ---------------------------------------------------------------------------


class TestTrainStep:
    def test_accum1_matches_manual_baseline(self, small_config, synthetic_tokens, cpu_device):
        # One micro-batch: train_step must equal a hand-written train step
        data = synthetic_tokens
        model, optimizer = _make_model_optimizer(small_config)
        torch.manual_seed(42)
        mean_loss = train_step(
            model, optimizer, data,
            block_size=16, batch_size=4, accumulation_steps=1,
            grad_clip=1.0, device=cpu_device, autocast_dtype=None,
        )

        model_ref, opt_ref = _make_model_optimizer(small_config)
        torch.manual_seed(42)
        x, y = get_batch(data, 16, 4, cpu_device)
        _, loss = model_ref(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model_ref.parameters(), 1.0)
        opt_ref.step()
        opt_ref.zero_grad(set_to_none=True)

        for p1, p2 in zip(model.parameters(), model_ref.parameters()):
            assert torch.equal(p1, p2)
        assert 0.0 < mean_loss < 20.0

    def test_accum_n_matches_manual_average_of_micro_batches(
        self, small_config, synthetic_tokens, cpu_device
    ):
        # N micro-batches with loss/N, one clip + one optimizer step
        data = synthetic_tokens
        n = 4
        model, optimizer = _make_model_optimizer(small_config)
        torch.manual_seed(42)
        train_step(
            model, optimizer, data,
            block_size=16, batch_size=4, accumulation_steps=n,
            grad_clip=1.0, device=cpu_device, autocast_dtype=None,
        )

        model_ref, opt_ref = _make_model_optimizer(small_config)
        torch.manual_seed(42)
        for _ in range(n):
            x, y = get_batch(data, 16, 4, cpu_device)
            _, loss = model_ref(x, y)
            (loss / n).backward()
        torch.nn.utils.clip_grad_norm_(model_ref.parameters(), 1.0)
        opt_ref.step()
        opt_ref.zero_grad(set_to_none=True)

        for p1, p2 in zip(model.parameters(), model_ref.parameters()):
            assert torch.equal(p1, p2)

    def test_gradients_are_cleared_after_step(self, small_config, synthetic_tokens, cpu_device):
        model, optimizer = _make_model_optimizer(small_config)
        train_step(
            model, optimizer, synthetic_tokens,
            block_size=16, batch_size=2, accumulation_steps=2,
            grad_clip=1.0, device=cpu_device, autocast_dtype=None,
        )
        assert all(p.grad is None for p in model.parameters())

    def test_mean_loss_is_reproducible_with_same_seed(
        self, small_config, synthetic_tokens, cpu_device
    ):
        losses = []
        for _ in range(2):
            model, optimizer = _make_model_optimizer(small_config)
            torch.manual_seed(42)
            losses.append(
                train_step(
                    model, optimizer, synthetic_tokens,
                    block_size=16, batch_size=4, accumulation_steps=2,
                    grad_clip=1.0, device=cpu_device, autocast_dtype=None,
                )
            )
        assert losses[0] == losses[1]


# ---------------------------------------------------------------------------
# train_step_sft (SFT step: padded rows, -100-masked labels)
# ---------------------------------------------------------------------------


def _make_sft_tensors(n_samples=8, block_size=16, vocab_size=64, seed=0):
    """Synthetic padded SFT tensors: random token inputs; labels are valid
    token ids where trainable and -100 (masked) elsewhere."""
    gen = torch.Generator().manual_seed(seed)
    inputs = torch.randint(0, vocab_size, (n_samples, block_size), generator=gen, dtype=torch.int32)
    labels = inputs.clone()
    mask = torch.randint(0, 2, (n_samples, block_size), generator=gen, dtype=torch.int32).bool()
    labels[mask] = -100
    return inputs, labels


class TestTrainStepSft:
    def test_accum1_matches_manual_baseline(self, small_config, cpu_device):
        # One micro-batch: train_step_sft must equal a hand-written SFT step
        inputs, labels = _make_sft_tensors()
        model, optimizer = _make_model_optimizer(small_config)
        torch.manual_seed(42)
        mean_loss = train_step_sft(
            model, optimizer, inputs, labels,
            batch_size=4, accumulation_steps=1,
            grad_clip=1.0, device=cpu_device, autocast_dtype=None,
        )

        model_ref, opt_ref = _make_model_optimizer(small_config)
        torch.manual_seed(42)
        x, y = get_sft_batch(inputs, labels, 4, cpu_device)
        _, loss = model_ref(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model_ref.parameters(), 1.0)
        opt_ref.step()
        opt_ref.zero_grad(set_to_none=True)

        for p1, p2 in zip(model.parameters(), model_ref.parameters()):
            assert torch.equal(p1, p2)
        assert 0.0 < mean_loss < 20.0

    def test_accum_n_matches_manual_average_of_micro_batches(
        self, small_config, cpu_device
    ):
        # N micro-batches with loss/N, one clip + one optimizer step
        inputs, labels = _make_sft_tensors()
        n = 4
        model, optimizer = _make_model_optimizer(small_config)
        torch.manual_seed(42)
        train_step_sft(
            model, optimizer, inputs, labels,
            batch_size=4, accumulation_steps=n,
            grad_clip=1.0, device=cpu_device, autocast_dtype=None,
        )

        model_ref, opt_ref = _make_model_optimizer(small_config)
        torch.manual_seed(42)
        for _ in range(n):
            x, y = get_sft_batch(inputs, labels, 4, cpu_device)
            _, loss = model_ref(x, y)
            (loss / n).backward()
        torch.nn.utils.clip_grad_norm_(model_ref.parameters(), 1.0)
        opt_ref.step()
        opt_ref.zero_grad(set_to_none=True)

        for p1, p2 in zip(model.parameters(), model_ref.parameters()):
            assert torch.equal(p1, p2)

    def test_gradients_are_cleared_after_step(self, small_config, cpu_device):
        inputs, labels = _make_sft_tensors()
        model, optimizer = _make_model_optimizer(small_config)
        train_step_sft(
            model, optimizer, inputs, labels,
            batch_size=2, accumulation_steps=2,
            grad_clip=1.0, device=cpu_device, autocast_dtype=None,
        )
        assert all(p.grad is None for p in model.parameters())

    def test_mean_loss_is_reproducible_with_same_seed(
        self, small_config, cpu_device
    ):
        inputs, labels = _make_sft_tensors()
        losses = []
        for _ in range(2):
            model, optimizer = _make_model_optimizer(small_config)
            torch.manual_seed(42)
            losses.append(
                train_step_sft(
                    model, optimizer, inputs, labels,
                    batch_size=4, accumulation_steps=2,
                    grad_clip=1.0, device=cpu_device, autocast_dtype=None,
                )
            )
        assert losses[0] == losses[1]


# ---------------------------------------------------------------------------
# Argument validation (fail fast, before loading the dataset)
# ---------------------------------------------------------------------------


def _valid_args(**overrides):
    args = Namespace(
        block_size=512,
        batch_size=8,
        eval_every=500,
        eval_batches=20,
        save_every=1000,
        log_interval=50,
        accumulation_steps=1,
        lr=3e-4,
        warmup_steps=100,
    )
    for k, v in overrides.items():
        setattr(args, k, v)
    return args


class TestValidateArgs:
    def test_valid_args_pass(self):
        validate_args(_valid_args(), max_seq_len=1024)  # must not raise

    def test_block_size_exceeding_max_seq_len_raises(self):
        with pytest.raises(ValueError, match="--block-size"):
            validate_args(_valid_args(block_size=2048), max_seq_len=1024)

    @pytest.mark.parametrize(
        "field", ["eval_every", "save_every", "log_interval", "accumulation_steps"]
    )
    def test_non_positive_intervals_raise(self, field):
        with pytest.raises(ValueError, match=field.replace("_", "-")):
            validate_args(_valid_args(**{field: 0}), max_seq_len=1024)

    @pytest.mark.parametrize(
        "field,value",
        [
            ("batch_size", 0),
            ("eval_batches", 0),
            ("block_size", 0),
            ("block_size", -16),
            ("lr", 0.0),
            ("lr", -1e-4),
            ("warmup_steps", -1),
        ],
    )
    def test_invalid_values_raise(self, field, value):
        with pytest.raises(ValueError, match=field.replace("_", "-")):
            validate_args(_valid_args(**{field: value}), max_seq_len=1024)

    def test_zero_warmup_steps_is_allowed(self):
        # 0 = no warmup (LR starts at peak) — a valid choice
        validate_args(_valid_args(warmup_steps=0), max_seq_len=1024)  # must not raise