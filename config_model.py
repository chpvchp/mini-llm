from dataclasses import dataclass

@dataclass
class MiniLLMConfig:
    """Configuration for the MiniLLM model."""

    vocab_size: int = 4096
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 1408  # Typically ~8/3 * d_model, rounded to a multiple of 64 or 128
    max_seq_len: int = 1024
    rope_base: float = 10000.0
    norm_eps: float = 1e-6
    tie_weights: bool = True

    def __post_init__(self) -> None:
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"
        head_dim = self.d_model // self.n_heads
        assert head_dim % 2 == 0, "head_dim must be even for RoPE"