import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from config_model import MiniLLMConfig


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (RMSNorm).

    Normalizes the input tensor using its root mean square along the last
    dimension without subtracting the mean, then applies a learnable scale.
    """

    def __init__(self, d_model: int, norm_eps: float = 1e-6):
        super().__init__()
        self.eps = norm_eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute RMS in FP32 for numerical stability in mixed-precision training
        x_fp32 = x.float()
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        normed = (x_fp32 * rms).to(x.dtype)
        # Cast back to the input dtype: self.weight is FP32, so without this
        # the multiply would upcast BF16/FP16 activations to FP32 under autocast
        return (normed * self.weight).to(x.dtype)


class RotaryEmbedding(nn.Module):
    """Precomputed Rotary Position Embedding (RoPE) cache."""

    def __init__(self, max_seq_len: int, head_dim: int, base: float = 10000.0):
        super().__init__()
        assert head_dim % 2 == 0, "head_dim must be even for RoPE"
        self.max_seq_len = max_seq_len
        self.head_dim = head_dim

        # Inverse frequencies: (head_dim // 2,)
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        # Position indices: (max_seq_len,)
        t = torch.arange(max_seq_len).float()
        # Outer product of positions and frequencies: (max_seq_len, head_dim // 2)
        freqs = torch.outer(t, inv_freq)

        # Register buffers with shape (1, 1, max_seq_len, head_dim // 2)
        # for broadcasting over (batch_size, n_heads, seq_len, head_dim)
        self.register_buffer("cos_cached", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", freqs.sin()[None, None, :, :], persistent=False)

    def forward(self, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        assert seq_len <= self.max_seq_len, (
            f"seq_len ({seq_len}) exceeds max_seq_len ({self.max_seq_len})"
        )
        return self.cos_cached[:, :, :seq_len, :], self.sin_cached[:, :, :seq_len, :]


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply Rotary Position Embedding (split-half convention) to Q or K.

    Args:
        x: Input tensor of shape (B, n_heads, T, head_dim).
        cos: Cosine frequencies of shape (1, 1, T, head_dim // 2).
        sin: Sine frequencies of shape (1, 1, T, head_dim // 2).

    Returns:
        Rotated tensor with the same shape and dtype as x.
    """
    half_dim = x.shape[-1] // 2
    x1 = x[..., :half_dim]
    x2 = x[..., half_dim:]
    rotated = torch.cat((-x2, x1), dim=-1)

    # Match dtype to x to avoid unintended FP32 upcasting during BF16/FP16 training
    cos = torch.cat((cos, cos), dim=-1).to(dtype=x.dtype)
    sin = torch.cat((sin, sin), dim=-1).to(dtype=x.dtype)
    return (x * cos) + (rotated * sin)


class CausalSelfAttention(nn.Module):
    """Multi-Head Causal Self-Attention with RoPE."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        # Bias-free linear projections following modern LLM conventions
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            x: Input tensor of shape (B, T, d_model).
            cos: RoPE cosine tensor of shape (1, 1, L, head_dim // 2), where
                L = T + cached length covers absolute positions 0..L-1.
            sin: RoPE sine tensor of shape (1, 1, L, head_dim // 2).
            past_key_value: Optional (K, V) cache of shape (B, n_heads, L_past,
                head_dim) holding the UNROTATED keys/values of the preceding context.

        Returns:
            (Output tensor of shape (B, T, d_model), updated (K, V) cache).
            The cache stores UNROTATED K/V; RoPE is re-applied at the correct
            absolute positions on every call, so window cropping stays consistent.
        """
        B, T, C = x.shape

        # Step 1: Project Q, K, V and split into attention heads
        # (B, T, C) -> (B, T, n_heads, head_dim) -> (B, n_heads, T, head_dim)
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # Step 2: Append the new K/V to the cache (cache holds UNROTATED K/V)
        if past_key_value is not None:
            past_k, past_v = past_key_value
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)
        L = k.shape[2]  # total context length = cached + new
        cache_k, cache_v = k, v

        # Step 3: Apply RoPE at absolute positions — K over 0..L-1, Q over its
        # own T positions (L-T..L-1). V remains unrotated.
        k = apply_rope(cache_k, cos, sin)
        q = apply_rope(q, cos[:, :, L - T :, :], sin[:, :, L - T :, :])

        # Step 4: Scaled Dot-Product Attention.
        # Full sequence (no cache): causal mask. Decode step (cache, T=1): the
        # single query sits at the last position, so every cached key is visible
        # and no mask is needed. Cached multi-token chunk (T>1): query i sits at
        # absolute position L-T+i and may only attend to keys 0..L-T+i, so an
        # explicit causal mask is required (issue #15).
        if past_key_value is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif T == 1:
            out = F.scaled_dot_product_attention(q, k, v)
        else:
            mask = torch.ones(T, L, dtype=torch.bool, device=q.device).tril(
                diagonal=L - T
            )
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

        # Step 5: Merge heads and project output back to d_model
        # (B, n_heads, T, head_dim) -> (B, T, n_heads, head_dim) -> (B, T, C)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        # Return the UNROTATED K/V for the cache (re-rotated on the next call)
        return self.o_proj(out), (cache_k, cache_v)


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, T, d_model) -> (B, T, d_ff) via element-wise gated activation
        gated = F.silu(self.gate_proj(x)) * self.up_proj(x)
        # Project back to (B, T, d_model)
        return self.down_proj(gated)


class DecoderBlock(nn.Module):
    """Pre-Norm Transformer Decoder Block for MiniLLM."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, norm_eps: float = 1e-6):
        super().__init__()
        # Sub-layer 1: Pre-Norm + Causal Self-Attention
        self.norm1 = RMSNorm(d_model, norm_eps=norm_eps)
        self.attn = CausalSelfAttention(d_model, n_heads)

        # Sub-layer 2: Pre-Norm + SwiGLU Feed-Forward Network
        self.norm2 = RMSNorm(d_model, norm_eps=norm_eps)
        self.ffn = SwiGLU(d_model, d_ff)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        # Attention sub-layer with residual connection
        attn_out, cache = self.attn(self.norm1(x), cos, sin, past_key_value)
        x = x + attn_out
        # Feed-forward sub-layer with residual connection
        x = x + self.ffn(self.norm2(x))
        return x, cache


def _apply_repetition_penalties(
    logits: torch.Tensor,
    counts: torch.Tensor | None,
    frequency_penalty: float,
    presence_penalty: float,
) -> torch.Tensor:
    """Subtract repetition penalties from raw logits, before temperature/top-k.

    Args:
        logits: Unnormalized logits of shape (B, vocab_size).
        counts: Per-token occurrence counts of shape (B, vocab_size), counting
            only the tokens generated so far (the prompt is never penalized).
            ``None`` disables the penalties (zero-penalty fast path).
        frequency_penalty: Penalty subtracted per occurrence of a token, so the
            subtraction scales with the count.
        presence_penalty: Flat penalty subtracted from every token seen at
            least once, regardless of how many times.

    Returns:
        Penalized logits (a new tensor when a penalty is active; ``logits``
        itself when ``counts`` is ``None``).
    """
    if counts is None:
        return logits
    if frequency_penalty != 0.0:
        logits = logits - frequency_penalty * counts
    if presence_penalty != 0.0:
        logits = logits - presence_penalty * (counts > 0).to(logits.dtype)
    return logits


class MiniLLM(nn.Module):
    """Decoder-only Transformer language model (MiniLLM)."""

    def __init__(self, config: MiniLLMConfig):
        super().__init__()
        self.config = config
        head_dim = config.d_model // config.n_heads

        # Token embedding table
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)

        # Shared RoPE frequency cache across all decoder layers
        self.rope = RotaryEmbedding(
            max_seq_len=config.max_seq_len,
            head_dim=head_dim,
            base=config.rope_base,
        )

        # Stack of Pre-Norm DecoderBlocks
        self.layers = nn.ModuleList(
            [
                DecoderBlock(config.d_model, config.n_heads, config.d_ff, config.norm_eps)
                for _ in range(config.n_layers)
            ]
        )

        # Final RMSNorm before projecting to vocabulary logits
        self.norm = RMSNorm(config.d_model, norm_eps=config.norm_eps)

        # Language modeling head (bias-free)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight tying between input embeddings and output projection
        if config.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        # Initialize all model weights
        self.apply(self._init_weights)

        # Apply scaled initialization to residual output projections (GPT-2 style)
        # to stabilize variance as depth grows
        residual_std = 0.02 / math.sqrt(2 * config.n_layers)
        for name, param in self.named_parameters():
            if name.endswith(("o_proj.weight", "down_proj.weight")):
                nn.init.normal_(param, mean=0.0, std=residual_std)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass of MiniLLM.

        Args:
            input_ids: Token indices of shape (B, T).
            targets: Optional target token indices of shape (B, T) for loss computation.
            past_key_values: Optional per-layer KV cache. Pass a (possibly empty)
                list to enable caching; it is filled/updated IN PLACE with each
                layer's (K, V) of shape (B, n_heads, L, head_dim) (unrotated).
                When the context would exceed max_seq_len, the oldest cached
                entries are dropped — matching generate()'s window cropping.

        Returns:
            A tuple (logits, loss):
                - logits: Unnormalized vocabulary scores of shape (B, T, vocab_size).
                - loss: Scalar cross-entropy loss if targets is provided, else None.
        """
        B, T = input_ids.shape
        assert T <= self.config.max_seq_len, (
            f"Input sequence length ({T}) exceeds max_seq_len ({self.config.max_seq_len})"
        )

        # Effective cached length; crop the window (drop oldest entries) so the
        # total stays within max_seq_len, matching generate()'s crop semantics
        cache = past_key_values if past_key_values else None
        past_len = cache[0][0].shape[2] if cache else 0
        if past_len + T > self.config.max_seq_len:
            keep = self.config.max_seq_len - T  # T <= max_seq_len is asserted above
            if keep == 0:
                # T == max_seq_len: the new tokens fill the whole window, so
                # the entire cache is dropped. (A `-0:` slice would keep
                # everything and overflow the RoPE table.)
                cache = None
            else:
                cache = [(k[:, :, -keep:, :], v[:, :, -keep:, :]) for (k, v) in cache]
            past_len = keep
        L = past_len + T  # total context length, <= max_seq_len

        # Embed token IDs: (B, T) -> (B, T, d_model)
        x = self.tok_emb(input_ids)

        # RoPE frequencies for the full context window (absolute positions 0..L-1)
        cos, sin = self.rope(L)

        # Pass through all decoder blocks, threading the per-layer cache
        new_cache = []
        for i, layer in enumerate(self.layers):
            x, (k, v) = layer(x, cos, sin, cache[i] if cache else None)
            new_cache.append((k, v))
        if past_key_values is not None:
            past_key_values[:] = new_cache  # update the caller's list in place

        # Final normalization and projection to vocab logits
        x = self.norm(x)
        logits = self.lm_head(x)

        # Compute cross-entropy loss if targets are supplied
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )

        return logits, loss

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        eos_token_id: int | None = None,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
    ) -> torch.Tensor:
        """Autoregressively generate new tokens given a prompt.

        Args:
            input_ids: Prompt token indices of shape (B, T).
            max_new_tokens: Maximum number of new tokens to generate.
            temperature: Sampling temperature (0.0 for greedy decoding; must be >= 0).
            top_k: If set, restrict sampling to the top-k highest-probability tokens
                (must be > 0).
            eos_token_id: Optional token ID that stops generation when produced
                by all sequences in the batch.
            frequency_penalty: Penalty subtracted per occurrence of a token from
                the logits (anti-repetition; 0.0 disables it, negative values
                encourage repetition).
            presence_penalty: Flat penalty subtracted from the logits of tokens
                generated at least once (0.0 disables it).

        Both penalties count only the tokens generated so far — the prompt is
        never penalized — and are applied to the raw logits before temperature
        scaling and top-k filtering, so greedy decoding is affected too.

        Returns:
            Token indices of shape (B, T + generated_len).

        Raises:
            ValueError: If temperature < 0 or top_k is set to a non-positive value.
        """
        if temperature < 0:
            raise ValueError(f"temperature must be >= 0, got {temperature}")
        if top_k is not None and top_k <= 0:
            raise ValueError(f"top_k must be > 0 or None, got {top_k}")

        was_training = self.training
        self.eval()

        try:
            # Repetition penalties count only the tokens generated so far (the
            # prompt is never penalized); counts stays None on the zero-penalty
            # fast path so the default behavior is untouched.
            counts = None
            if frequency_penalty != 0.0 or presence_penalty != 0.0:
                counts = torch.zeros(
                    (input_ids.size(0), self.config.vocab_size),
                    device=input_ids.device,
                )

            # KV cache: prefill the prompt once, then feed only the newest token
            # at each step. The list is filled/updated in place by forward().
            past_key_values: list = []
            idx_cond = input_ids[:, -self.config.max_seq_len :]
            logits, _ = self(idx_cond, past_key_values=past_key_values)
            logits = logits[:, -1, :]
            logits = _apply_repetition_penalties(
                logits, counts, frequency_penalty, presence_penalty
            )

            for i in range(max_new_tokens):
                if temperature == 0.0:
                    # Greedy decoding
                    next_token = torch.argmax(logits, dim=-1, keepdim=True)
                else:
                    logits = logits / temperature

                    # Optional top-k filtering
                    if top_k is not None:
                        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                        logits[logits < v[:, [-1]]] = float("-inf")

                    probs = F.softmax(logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)

                # Record the sampled token so later steps can penalize it
                if counts is not None:
                    counts.scatter_add_(
                        1, next_token, torch.ones_like(next_token, dtype=counts.dtype)
                    )

                # Append sampled token to sequence
                input_ids = torch.cat((input_ids, next_token), dim=1)

                # Early stop if every sequence generated EOS
                if eos_token_id is not None and (next_token == eos_token_id).all():
                    break

                # Decode step: forward only the newest token; the cache holds the
                # rest. Skipped on the last iteration (its logits are never used).
                if i < max_new_tokens - 1:
                    logits, _ = self(next_token, past_key_values=past_key_values)
                    logits = logits[:, -1, :]
                    logits = _apply_repetition_penalties(
                        logits, counts, frequency_penalty, presence_penalty
                    )
        finally:
            # Restore the caller's mode so generate() never leaves a
            # mid-training model stuck in eval()
            self.train(was_training)

        return input_ids