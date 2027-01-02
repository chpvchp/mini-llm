# Architecture

MiniLLM is a decoder-only, pre-norm Transformer with 4,065,536 parameters.
This document walks through every component in `model.py`, top to bottom.

## Overview

```
input_ids (B, T)
   │
   ▼
tok_emb ──────────────────────────────┐  (weight-tied with lm_head)
   │                                  │
   ▼                                  │
┌─────────────────────────────┐       │
│ DecoderBlock × 4            │       │
│  x = x + attn(norm1(x))     │       │
│  x = x + ffn(norm2(x))      │       │
└─────────────────────────────┘       │
   │                                  │
   ▼                                  │
norm (final RMSNorm)                  │
   │                                  │
   ▼                                  │
lm_head ──────────────────────────────┘
   │
   ▼
logits (B, T, vocab_size)
```

RoPE cos/sin frequencies are computed once by a single shared `RotaryEmbedding`
instance and passed into every block.

## Configuration

All hyperparameters live in `config_model.py` as a dataclass:

| Field | Default | Meaning |
|---|---|---|
| `vocab_size` | `4096` | Tokenizer vocabulary size (must match `tokenizer.json`) |
| `d_model` | `256` | Embedding / residual stream width |
| `n_layers` | `4` | Number of decoder blocks |
| `n_heads` | `4` | Attention heads (head_dim = 256 / 4 = 64) |
| `d_ff` | `640` | SwiGLU hidden size (2.5 × `d_model`) |
| `max_seq_len` | `1024` | Maximum context length |
| `rope_base` | `10000.0` | RoPE frequency base |
| `norm_eps` | `1e-6` | RMSNorm epsilon |
| `tie_weights` | `True` | Share `tok_emb` and `lm_head` weights |

`__post_init__` asserts that `d_model` is divisible by `n_heads` and that the
resulting head dimension is even (required by RoPE).

## Components

### RMSNorm

Root-Mean-Square Layer Normalization: normalizes by the RMS of the last
dimension (no mean subtraction), then applies a learnable per-channel scale.
The RMS is computed in FP32, and the result is cast back to the input dtype
(the scale weight is FP32, so without the final cast it would upcast
BF16/FP16 activations), which keeps mixed-precision training stable.

### RotaryEmbedding & `apply_rope`

Positional information is injected by rotating the Q and K vectors per
position (RoPE), using the **split-half convention**: the head dimension is
split into two halves `x1, x2`, and the rotation is

```
rotated = cat(-x2, x1)
out = x * cos + rotated * sin
```

- Inverse frequencies: `1 / base^(2i / head_dim)` for `i in [0, head_dim/2)`.
- Cos/sin tables are precomputed for `max_seq_len` positions and registered as
  buffers with shape `(1, 1, T, head_dim // 2)` so they broadcast over
  `(B, n_heads, T, head_dim)`.
- The buffers are registered with `persistent=False`: they are **not** part of
  `state_dict` and are recomputed when the model is constructed. Checkpoints
  therefore never contain them.
- `cos`/`sin` are duplicated to the full head dimension and cast to the input
  dtype before the rotation, avoiding unintended FP32 upcasting.
- V is never rotated.

### CausalSelfAttention

Bias-free linear projections `q_proj`, `k_proj`, `v_proj`, `o_proj`
(`d_model → d_model` each). The sequence is reshaped into heads, RoPE is
applied to Q and K, and attention is computed with PyTorch's fused
`F.scaled_dot_product_attention(...)`. Heads are merged back and projected by
`o_proj`. An optional `past_key_value` cache of *unrotated* K/V can be passed
in: new K/V are appended to it, RoPE is re-applied over the full context, and
the updated cache is returned. Masking depends on the call shape: without a
cache, `is_causal=True`; with a cache and `T=1` (the `generate()` decode
step), the single query sits at the last position so every cached key is
visible and no mask is needed; with a cache and `T>1` (chunked decoding),
query `i` sits at absolute position `L-T+i` and an explicit causal mask
restricts it to keys `0..L-T+i` (issue #15).

### SwiGLU

The feed-forward network is a gated activation unit:

```
out = down_proj( silu(gate_proj(x)) * up_proj(x) )
```

Three bias-free matrices (`d_model → d_ff`, `d_model → d_ff`, `d_ff → d_model`)
with `d_ff = 640`.

### DecoderBlock

Pre-norm residual blocks:

```
attn_out, cache = attn(norm1(x), cos, sin, past_key_value)
x = x + attn_out
x = x + ffn(norm2(x))
return x, cache
```

Each block threads the per-layer KV cache through attention and returns the
updated cache alongside its output.

### MiniLLM

- Token embedding table `tok_emb` of shape `(vocab_size, d_model)`.
- One shared `RotaryEmbedding` for all layers.
- A stack of `n_layers` `DecoderBlock`s.
- A final `RMSNorm` before the LM head.
- Bias-free `lm_head` (`d_model → vocab_size`). With `tie_weights=True`
  (the default), `lm_head.weight` **is** `tok_emb.weight` — the same tensor,
  counted once.

**Initialization:** all Linear/Embedding weights use `N(0, 0.02)`. The
residual-output projections (`o_proj`, `down_proj`) are re-initialized with
the GPT-2-style scaled std `0.02 / sqrt(2 * n_layers)` to keep residual-stream
variance bounded as depth grows.

## Parameter count

Measured with `information_model.py` on the default config:

| Component | Params | Share |
|---|---:|---:|
| `tok_emb` (tied with `lm_head`) | 1,048,576 | 25.79% |
| `layers` (4 × decoder blocks) | 3,016,704 | 74.20% |
| `norm` (final RMSNorm) | 256 | 0.01% |
| **Total** | **4,065,536** | 100% |

Memory footprint: ~16.3 MB in FP32, ~8.1 MB in BF16/FP16.

Per decoder block: attention `4 × 256² = 262,144`, FFN `3 × 256 × 640 =
491,520`, two RMSNorm scales `512` → 754,176 per block.

## `forward()` contract

```python
logits, loss = model(input_ids, targets=None, past_key_values=None)
```

- `input_ids`: `(B, T)` token indices; `T` must not exceed `max_seq_len`.
- `targets`: optional `(B, T)` tensor. **The caller is responsible for
  shifting** — pass the next-token sequence as `targets` for next-token
  prediction. The model does not shift internally.
- `past_key_values`: optional per-layer KV cache (a list of `(K, V)` tuples,
  one per layer). Pass a list to enable caching — it is filled/updated **in
  place**. Used by `generate()` to avoid re-running the full sequence; leave it
  `None` for training. When the context would exceed `max_seq_len`, the oldest
  cached entries are dropped — a chunk that exactly fills `max_seq_len` drops
  the entire cache.
- Returns `(logits, loss)` where `loss` is the mean cross-entropy over all
  positions, or `None` when `targets` is not given.

## `generate()`

Autoregressive sampling loop:

- Decorated with `@torch.inference_mode()`; it saves the current train/eval
  mode, switches to `eval()`, and restores the caller's mode in a `finally`
  block — a model mid-training is never left stuck in eval mode.
- Uses a **KV cache**: the prompt is run once (prefill), then each step feeds
  only the newest token and appends its K/V to a per-layer cache passed via
  `forward(..., past_key_values=...)`. The cache stores *unrotated* K/V and
  RoPE is re-applied at the correct absolute positions on every call, so the
  window stays consistent. Only the last position's logits are kept.
- When the context would exceed `max_seq_len`, the oldest cached entries are
  dropped (window roll), matching the previous crop-and-recompute behavior.
- **Repetition penalties** (`frequency_penalty` / `presence_penalty`, default
  `0.0` = off): subtract `penalty × count` (frequency — scales with how often
  a token was generated) or a flat `penalty` (presence — once per token seen
  at least once) from the **raw logits, before** temperature scaling and
  top-k filtering, so greedy decoding is affected too. Counts track only the
  tokens generated so far — the prompt is never penalized. Negative values
  encourage repetition; with both at `0.0` the penalty path is skipped
  entirely and output is bitwise identical to the default.
- `temperature == 0.0` → greedy (`argmax`); otherwise logits are divided by the
  temperature, optionally filtered to top-k, and sampled with
  `torch.multinomial`.
- `temperature < 0` or `top_k <= 0` raise `ValueError` **before** the model is
  switched to eval mode, so an invalid call never leaves a mid-training model
  stuck in eval.
- Generation stops early when **every** sequence in the batch has produced
  `eos_token_id` (if provided).

Because each step now attends over the cached context instead of re-running the
full sequence, cost per generated token is O(T) rather than O(T²) — measured
~8–9x faster for long prompts on CPU.