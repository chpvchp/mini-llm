"""Regression tests for model.py.

Guards the KV-cache decoding (issue #4), generate() parameter validation
(issue #7), the repetition penalties, and the core model invariants (shapes,
weight tying, RoPE buffers).
"""

import pytest
import torch
import torch.nn.functional as F

from model import (
    MiniLLM,
    RMSNorm,
    RotaryEmbedding,
    SwiGLU,
    _apply_repetition_penalties,
    apply_rope,
)


# ---------------------------------------------------------------------------
# forward() contract
# ---------------------------------------------------------------------------


class TestForward:
    def test_logits_shape_and_no_targets(self, small_model, small_config):
        ids = torch.randint(0, small_config.vocab_size, (2, 10))
        logits, loss = small_model(ids)
        assert logits.shape == (2, 10, small_config.vocab_size)
        assert loss is None

    def test_loss_is_scalar_and_matches_manual_cross_entropy(self, small_model, small_config):
        ids = torch.randint(0, small_config.vocab_size, (2, 10))
        targets = torch.randint(0, small_config.vocab_size, (2, 10))
        logits, loss = small_model(ids, targets)
        assert loss.shape == ()
        manual = F.cross_entropy(
            logits.reshape(-1, small_config.vocab_size), targets.reshape(-1)
        )
        assert torch.allclose(loss, manual)

    def test_sequence_longer_than_max_seq_len_raises(self, small_model, small_config):
        ids = torch.randint(0, small_config.vocab_size, (1, small_config.max_seq_len + 1))
        with pytest.raises(AssertionError):
            small_model(ids)


# ---------------------------------------------------------------------------
# KV cache: cached generate() must match full-recompute decoding (issue #4)
# ---------------------------------------------------------------------------


def _full_recompute_generate(model, prompt, max_new_tokens, temperature=0.0, top_k=None):
    """Reference decoder replicating the pre-KV-cache behavior: re-run the whole
    (cropped) sequence at every step. Used to prove the cache changes nothing."""
    ids = prompt.clone()
    for _ in range(max_new_tokens):
        idx = ids[:, -model.config.max_seq_len :]
        logits, _ = model(idx)
        logits = logits[:, -1, :]
        if temperature == 0.0:
            nxt = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
        ids = torch.cat((ids, nxt), dim=1)
    return ids


class TestKVCacheEquivalence:
    def test_greedy_matches_full_recompute(self, small_model, small_config):
        torch.manual_seed(123)
        prompt = torch.randint(0, small_config.vocab_size, (1, 8))
        cached = small_model.generate(prompt, max_new_tokens=20, temperature=0.0)
        ref = _full_recompute_generate(small_model, prompt, 20, temperature=0.0)
        assert torch.equal(cached, ref)

    def test_sampling_matches_full_recompute(self, small_model, small_config):
        torch.manual_seed(123)
        prompt = torch.randint(0, small_config.vocab_size, (1, 8))
        torch.manual_seed(789)
        cached = small_model.generate(prompt, max_new_tokens=20, temperature=0.8, top_k=10)
        torch.manual_seed(789)
        ref = _full_recompute_generate(small_model, prompt, 20, temperature=0.8, top_k=10)
        assert torch.equal(cached, ref)

    def test_batched_greedy_matches_full_recompute(self, small_model, small_config):
        torch.manual_seed(123)
        prompt = torch.randint(0, small_config.vocab_size, (3, 8))
        cached = small_model.generate(prompt, max_new_tokens=15, temperature=0.0)
        ref = _full_recompute_generate(small_model, prompt, 15, temperature=0.0)
        assert torch.equal(cached, ref)

    def test_rolling_window_matches_full_recompute(self, small_model, small_config):
        # prompt + generation exceeds max_seq_len -> exercises the window roll
        torch.manual_seed(456)
        prompt = torch.randint(0, small_config.vocab_size, (1, small_config.max_seq_len - 5))
        cached = small_model.generate(prompt, max_new_tokens=20, temperature=0.0)
        ref = _full_recompute_generate(small_model, prompt, 20, temperature=0.0)
        assert torch.equal(cached, ref)

    def test_eos_early_stop(self, small_model, small_config):
        torch.manual_seed(123)
        prompt = torch.randint(0, small_config.vocab_size, (1, 8))
        # Greedy decoding consumes no RNG, so both runs are deterministic and
        # produce the same tokens. Use the first generated token as EOS: the
        # loop must stop right after emitting it (prompt + 1 token).
        full = small_model.generate(prompt, max_new_tokens=10, temperature=0.0)
        eos_id = int(full[:, 8:9])
        out = small_model.generate(
            prompt, max_new_tokens=10, temperature=0.0, eos_token_id=eos_id
        )
        assert out.shape == (1, 9)
        assert torch.equal(out[:, 8:], full[:, 8:9])

    def test_chunked_decode_with_cache_matches_full_forward(
        self, small_model, small_config
    ):
        # Issue #15: a cached multi-token call must respect causality. Prefill
        # 5 tokens without cache, then feed the remaining 7 tokens WITH cache:
        # the result must match a single full-sequence forward (up to float
        # re-association noise) with identical argmax. Before the fix, the
        # missing mask leaked future keys (deviation ~3.5e-2 at the first
        # cached position).
        torch.manual_seed(123)
        ids = torch.randint(0, small_config.vocab_size, (1, 12))
        logits_full, _ = small_model(ids)

        past = []
        logits_pre, _ = small_model(ids[:, :5], past_key_values=past)
        logits_chunk, _ = small_model(ids[:, 5:], past_key_values=past)
        logits_cached = torch.cat((logits_pre, logits_chunk), dim=1)
        assert torch.allclose(logits_full, logits_cached, atol=1e-2)
        assert torch.equal(logits_full.argmax(-1), logits_cached.argmax(-1))

    def test_chunk_filling_max_seq_len_drops_entire_cache(
        self, small_model, small_config
    ):
        # A cached chunk whose length equals max_seq_len must drop the whole
        # cache: keep == 0 used to slice `-0:`, which keeps every entry, so
        # attention ran over past_len + max_seq_len positions while the RoPE
        # table only has max_seq_len (broadcast RuntimeError, e.g. 48 vs 32).
        # Prefill 16 tokens, then feed a 32-token (== max_seq_len) chunk with
        # cache: the result must match a full forward of the surviving window
        # — bitwise, since the dropped cache leaves the no-cache code path.
        torch.manual_seed(123)
        ids = torch.randint(0, small_config.vocab_size, (1, 48))
        ref, _ = small_model(ids[:, 16:])

        past = []
        small_model(ids[:, :16], past_key_values=past)
        logits, _ = small_model(ids[:, 16:], past_key_values=past)
        assert torch.equal(logits, ref)
        # The caller's cache list is updated in place to the new window
        assert past[0][0].shape[2] == small_config.max_seq_len

    def test_forward_with_cache_matches_full_forward(self, small_model, small_config):
        # The cache path generate() actually uses: prefill once (no cache), then
        # decode one token at a time. Prefill must be bitwise identical to a
        # full forward; decode steps must agree up to SDPA reduction-order noise
        # (shape-dependent float re-association) with the same argmax — that is
        # what makes generate() token-identical to full recompute.
        torch.manual_seed(123)
        ids = torch.randint(0, small_config.vocab_size, (1, 12))
        logits_full, _ = small_model(ids)

        past = []
        logits_pre, _ = small_model(ids, past_key_values=past)
        assert torch.equal(logits_pre, logits_full)

        ref = ids.clone()
        for _ in range(5):
            logits_cached, _ = small_model(ref[:, -1:], past_key_values=past)
            ref_full, _ = small_model(ref)
            assert torch.allclose(
                logits_cached[:, -1, :], ref_full[:, -1, :], atol=2e-2
            )
            assert torch.equal(
                logits_cached[:, -1, :].argmax(-1), ref_full[:, -1, :].argmax(-1)
            )
            ref = torch.cat((ref, ref_full[:, -1, :].argmax(-1, keepdim=True)), dim=1)


# ---------------------------------------------------------------------------
# generate() validation (issue #7)
# ---------------------------------------------------------------------------


class TestGenerateValidation:
    def test_negative_temperature_raises(self, small_model):
        ids = torch.randint(0, small_model.config.vocab_size, (1, 4))
        with pytest.raises(ValueError, match="temperature must be >= 0"):
            small_model.generate(ids, max_new_tokens=5, temperature=-1.0)

    @pytest.mark.parametrize("top_k", [0, -5])
    def test_non_positive_top_k_raises(self, small_model, top_k):
        ids = torch.randint(0, small_model.config.vocab_size, (1, 4))
        with pytest.raises(ValueError, match="top_k must be > 0 or None"):
            small_model.generate(ids, max_new_tokens=5, top_k=top_k)

    def test_invalid_call_does_not_leave_model_in_eval(self, small_model):
        small_model.train()
        ids = torch.randint(0, small_model.config.vocab_size, (1, 4))
        with pytest.raises(ValueError):
            small_model.generate(ids, max_new_tokens=5, temperature=-1.0)
        assert small_model.training is True

    def test_valid_params_still_generate(self, small_model, small_config):
        ids = torch.randint(0, small_config.vocab_size, (1, 4))
        assert small_model.generate(ids, max_new_tokens=5, temperature=0.0).shape[1] == 9
        assert small_model.generate(ids, max_new_tokens=5, temperature=0.8, top_k=40).shape[1] == 9
        # top_k > vocab_size is clamped, not an error
        assert small_model.generate(ids, max_new_tokens=5, top_k=10_000).shape[1] == 9

    def test_mode_restored_after_generate(self, small_model):
        small_model.train()
        ids = torch.randint(0, small_model.config.vocab_size, (1, 4))
        small_model.generate(ids, max_new_tokens=5, temperature=0.0)
        assert small_model.training is True


# ---------------------------------------------------------------------------
# generate() repetition penalties
# ---------------------------------------------------------------------------


class TestRepetitionPenalties:
    """Behavioral tests: penalties count only the tokens generated so far."""

    def test_zero_penalty_is_bitwise_noop(self, small_model):
        # Explicit 0.0 penalties must take the exact same code path as the
        # defaults (counts stays None), so the output is bitwise identical.
        ids = torch.randint(0, small_model.config.vocab_size, (1, 4))
        torch.manual_seed(0)
        baseline = small_model.generate(ids, max_new_tokens=6, temperature=0.8)
        torch.manual_seed(0)
        explicit = small_model.generate(
            ids,
            max_new_tokens=6,
            temperature=0.8,
            frequency_penalty=0.0,
            presence_penalty=0.0,
        )
        assert torch.equal(baseline, explicit)

    def test_presence_penalty_prevents_repetition(self, small_model):
        # Greedy + a huge penalty: every token generated so far is pushed far
        # below the unseen ones, so no generated token can repeat.
        ids = torch.randint(0, small_model.config.vocab_size, (1, 4))
        out = small_model.generate(
            ids, max_new_tokens=8, temperature=0.0, presence_penalty=1e4
        )
        generated = out[0, 4:].tolist()
        assert len(set(generated)) == len(generated)

    def test_frequency_penalty_prevents_repetition(self, small_model):
        ids = torch.randint(0, small_model.config.vocab_size, (1, 4))
        out = small_model.generate(
            ids, max_new_tokens=8, temperature=0.0, frequency_penalty=1e4
        )
        generated = out[0, 4:].tolist()
        assert len(set(generated)) == len(generated)

    def test_negative_penalties_are_accepted(self, small_model):
        # Negative values encourage repetition (OpenAI allows -2.0..2.0); they
        # must not raise.
        ids = torch.randint(0, small_model.config.vocab_size, (1, 4))
        out = small_model.generate(
            ids, max_new_tokens=3, frequency_penalty=-1.0, presence_penalty=-2.0
        )
        assert out.shape == (1, 7)

    def test_both_penalties_combine(self, small_model):
        ids = torch.randint(0, small_model.config.vocab_size, (1, 4))
        out = small_model.generate(
            ids, max_new_tokens=3, frequency_penalty=0.5, presence_penalty=0.5
        )
        assert out.shape == (1, 7)


class TestRepetitionPenaltyFormula:
    """Exact arithmetic of _apply_repetition_penalties (no sampling involved)."""

    def test_frequency_scales_with_count(self):
        logits = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        counts = torch.tensor([[0.0, 1.0, 2.0, 0.0]])
        out = _apply_repetition_penalties(
            logits, counts, frequency_penalty=0.5, presence_penalty=0.0
        )
        # count 1 -> -0.5, count 2 -> -1.0
        assert torch.allclose(out, torch.tensor([[1.0, 1.5, 2.0, 4.0]]))

    def test_presence_is_binary(self):
        logits = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        counts = torch.tensor([[0.0, 1.0, 2.0, 0.0]])
        out = _apply_repetition_penalties(
            logits, counts, frequency_penalty=0.0, presence_penalty=0.5
        )
        # seen at least once -> flat -0.5, regardless of the count (1 vs 2)
        assert torch.allclose(out, torch.tensor([[1.0, 1.5, 2.5, 4.0]]))

    def test_both_penalties_apply_together(self):
        logits = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        counts = torch.tensor([[0.0, 1.0, 2.0, 0.0]])
        out = _apply_repetition_penalties(
            logits, counts, frequency_penalty=0.5, presence_penalty=1.0
        )
        # frequency: [1, 2-0.5, 3-1.0, 4]; presence: -1.0 on the seen ones
        assert torch.allclose(out, torch.tensor([[1.0, 0.5, 1.0, 4.0]]))

    def test_none_counts_returns_logits_unchanged(self):
        logits = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        out = _apply_repetition_penalties(
            logits, None, frequency_penalty=0.5, presence_penalty=0.5
        )
        assert out is logits


# ---------------------------------------------------------------------------
# Structural invariants
# ---------------------------------------------------------------------------


class TestStructure:
    def test_weight_tying_shares_storage(self, small_config):
        model = MiniLLM(small_config)
        assert model.lm_head.weight is model.tok_emb.weight

    def test_rope_buffers_not_in_state_dict(self, small_model):
        # persistent=False: cos/sin are recomputed on load, never checkpointed
        keys = small_model.state_dict().keys()
        assert not any("cos_cached" in k or "sin_cached" in k for k in keys)

    def test_state_dict_roundtrip_preserves_weights(self, small_config):
        torch.manual_seed(0)
        model = MiniLLM(small_config)
        sd = {k: v.clone() for k, v in model.state_dict().items()}
        model2 = MiniLLM(small_config)
        model2.load_state_dict(sd)
        for (n1, p1), (n2, p2) in zip(model.named_parameters(), model2.named_parameters()):
            assert n1 == n2
            assert torch.equal(p1, p2)


# ---------------------------------------------------------------------------
# Component units
# ---------------------------------------------------------------------------


class TestUnits:
    def test_rmsnorm_shape_dtype_and_unit_rms(self):
        norm = RMSNorm(32)
        x = torch.randn(2, 5, 32)
        out = norm(x)
        assert out.shape == x.shape
        assert out.dtype == x.dtype
        # With weight=1, the normalized output has RMS ~ 1
        rms = out.pow(2).mean(dim=-1).sqrt()
        assert torch.allclose(rms, torch.ones_like(rms), atol=1e-2)

    def test_rmsnorm_preserves_bf16_under_fp32_compute(self):
        norm = RMSNorm(32)
        x = torch.randn(2, 5, 32, dtype=torch.bfloat16)
        out = norm(x)
        assert out.dtype == torch.bfloat16  # not upcast to fp32

    def test_apply_rope_shape_dtype_and_identity_at_position_zero(self):
        x = torch.randn(1, 2, 4, 16)
        rope = RotaryEmbedding(max_seq_len=8, head_dim=16)
        cos, sin = rope(4)
        out = apply_rope(x, cos, sin)
        assert out.shape == x.shape
        assert out.dtype == x.dtype
        # Position 0 has freqs=0 -> cos=1, sin=0 -> identity rotation
        out0 = apply_rope(x[:, :, :1, :], cos[:, :, :1, :], sin[:, :, :1, :])
        assert torch.allclose(out0, x[:, :, :1, :], atol=1e-6)

    def test_swiglu_shape_and_formula(self):
        ffn = SwiGLU(32, 64)
        x = torch.randn(2, 5, 32)
        out = ffn(x)
        assert out.shape == x.shape
        expected = ffn.down_proj(F.silu(ffn.gate_proj(x)) * ffn.up_proj(x))
        assert torch.allclose(out, expected)

    def test_rotary_embedding_shapes_and_slicing(self):
        rope = RotaryEmbedding(max_seq_len=16, head_dim=8)
        cos, sin = rope(16)
        assert cos.shape == (1, 1, 16, 4)
        assert sin.shape == (1, 1, 16, 4)
        cos5, sin5 = rope(5)
        assert cos5.shape == (1, 1, 5, 4)
        assert torch.equal(cos5, cos[:, :, :5, :])

    def test_rotary_embedding_rejects_over_max_seq_len(self):
        rope = RotaryEmbedding(max_seq_len=8, head_dim=8)
        with pytest.raises(AssertionError):
            rope(9)