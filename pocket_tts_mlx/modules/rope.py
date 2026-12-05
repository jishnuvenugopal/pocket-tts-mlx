"""Rotary position embedding (RoPE) utilities for MLX."""

from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn


@lru_cache(maxsize=None)
def _rope_periods(dimension: int, max_period: float) -> mx.array:
    """max_period ** (2i / dimension) for each feature pair, computed in double precision.

    Passing these to mx.fast.rope keeps it as accurate as the manual rotation it replaced; with
    base= alone, its error at position 3000 is about twice as large.
    """
    return mx.array([max_period ** (2 * i / dimension) for i in range(dimension // 2)], dtype=mx.float32)


def apply_rope(q: mx.array, k: mx.array, offset: int | mx.array = 0, max_period: int | float = 10_000):
    """Apply RoPE to query and key tensors of shape [B, T, H, D].

    Consecutive pairs of features are rotated (the "traditional" layout). offset is the position
    of the first step: an int, or one position per batch row. q and k may have different head
    counts (grouped-query attention), so each gets its own fused call.
    """
    B, T, H, D = q.shape
    Bk, Tk, Hk, Dk = k.shape
    assert (B, T, D) == (Bk, Tk, Dk)
    assert D % 2 == 0

    periods = _rope_periods(D, float(max_period))

    def rotate(x: mx.array) -> mx.array:
        # mx.fast.rope expects time on the penultimate axis.
        x = mx.transpose(x, (0, 2, 1, 3))
        x = mx.fast.rope(x, D, traditional=True, base=None, scale=1.0, offset=offset, freqs=periods)
        return mx.transpose(x, (0, 2, 1, 3))

    return rotate(q), rotate(k)


class RotaryEmbedding(nn.Module):
    """Callable RoPE wrapper with stored max_period."""
    def __init__(self, max_period: float | int = 10000.0):
        super().__init__()
        self.max_period = max_period

    def __call__(self, q: mx.array, k: mx.array, offset: int | mx.array):
        return apply_rope(q, k, offset, self.max_period)
