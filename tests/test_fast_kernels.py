"""The fused MLX kernels match the manual attention and RoPE they replaced (no weights).

Cases adapted from PR #7 by 2b3pro, plus grouped-query attention and per-row RoPE offsets."""

import math

import mlx.core as mx
import numpy as np
import pytest

from pocket_tts_mlx.modules.attention import materialize_causal_mask
from pocket_tts_mlx.modules.rope import apply_rope


def _reference_attention(q, k, v, mask):
    if k.shape[1] != q.shape[1]:  # grouped-query attention, as torch repeat_interleave
        k = mx.repeat(k, q.shape[1] // k.shape[1], axis=1)
        v = mx.repeat(v, q.shape[1] // v.shape[1], axis=1)
    scores = mx.matmul(q, mx.transpose(k, (0, 1, 3, 2))) * q.shape[-1] ** -0.5
    if mask.dtype == mx.bool_:
        scores = mx.where(mask, scores, mx.full(scores.shape, -1e9))
    else:
        scores = scores + mask
    return mx.matmul(mx.softmax(scores, axis=-1), v)


def _reference_rope(x, offset, max_period=10_000):
    """The manual rotation used before PR #7; offset is an int or one position per batch row."""
    batch, steps, heads, dimension = x.shape
    frequencies = mx.exp(
        mx.arange(dimension // 2, dtype=mx.float32) * (-math.log(max_period) * 2 / dimension)
    )
    offset = mx.array(offset, dtype=mx.float32).reshape(-1, 1, 1, 1)
    positions = mx.arange(steps, dtype=mx.float32).reshape(1, -1, 1, 1) + offset
    pairs = x.reshape(batch, steps, heads, dimension // 2, 2)
    real, imaginary = pairs[..., 0], pairs[..., 1]
    cosine, sine = mx.cos(frequencies * positions), mx.sin(frequencies * positions)
    out = mx.stack([real * cosine - imaginary * sine, real * sine + imaginary * cosine], axis=-1)
    return out.reshape(batch, steps, heads, dimension)


def _close(actual, expected, atol):
    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), atol=atol, rtol=1e-5)


@pytest.mark.parametrize("offset", [0, 128, 3000])
def test_rope_matches_reference_with_grouped_heads(offset):
    mx.random.seed(0)
    q = mx.random.normal((1, 16, 8, 64))
    k = mx.random.normal((1, 16, 2, 64))
    actual_q, actual_k = apply_rope(q, k, offset=offset)
    # Angles grow with the position, so float32 rounding grows with it too.
    atol = 5e-5 + 4e-7 * offset
    _close(actual_q, _reference_rope(q, offset), atol)
    _close(actual_k, _reference_rope(k, offset), atol)


def test_rope_uses_one_offset_per_batch_row():
    mx.random.seed(1)
    q = mx.random.normal((2, 4, 8, 32))
    offsets = mx.array([5, 250], dtype=mx.int64)  # the Mimi state keeps int64 offsets
    actual_q, actual_k = apply_rope(q, q, offset=offsets)
    _close(actual_q, _reference_rope(q, [5, 250]), 5e-5)
    _close(actual_k, actual_q, 0)


@pytest.mark.parametrize(
    "heads, kv_heads, steps, keys",
    [(16, 16, 4, 9), (16, 16, 1, 256), (8, 2, 4, 9), (8, 2, 1, 40)],
)
def test_flow_causal_attention_matches_reference(heads, kv_heads, steps, keys):
    mx.random.seed(2)
    q = mx.random.normal((1, heads, steps, 64))
    k = mx.random.normal((1, kv_heads, keys, 64))
    v = mx.random.normal((1, kv_heads, keys, 64))
    expected = _reference_attention(q, k, v, materialize_causal_mask((steps, keys))[None, None])
    actual = mx.fast.scaled_dot_product_attention(q, k, v, scale=64**-0.5, mask="causal")
    _close(actual, expected, 1e-5)


def test_mimi_window_mask_matches_reference():
    mx.random.seed(3)
    q = mx.random.normal((2, 8, 16, 64))
    k = mx.random.normal((2, 8, 250, 64))
    v = mx.random.normal((2, 8, 250, 64))
    query_positions = mx.arange(16).reshape(1, 1, 16, 1) + mx.array([200, 30]).reshape(2, 1, 1, 1)
    key_positions = mx.arange(250).reshape(1, 1, 1, 250)
    delta = query_positions - key_positions
    mask = (delta >= 0) & (delta < 100)
    expected = _reference_attention(q, k, v, mask)
    actual = mx.fast.scaled_dot_product_attention(q, k, v, scale=64**-0.5, mask=mask)
    _close(actual, expected, 1e-5)


def test_rope_is_as_accurate_as_the_manual_rotation_far_into_a_stream():
    """Against a float64 rotation, the fused kernel must not lose precision the manual one kept
    (with base= instead of explicit periods its error at step 3000 doubles)."""
    mx.random.seed(4)
    x = mx.random.normal((1, 16, 8, 64))
    offset = 3000
    pairs = np.asarray(x).astype(np.float64).reshape(1, 16, 8, 32, 2)
    frequencies = np.exp(np.arange(32) * (-np.log(10_000) * 2 / 64))
    angles = frequencies * (np.arange(16) + offset).reshape(-1, 1, 1)
    cosine, sine = np.cos(angles), np.sin(angles)
    exact = np.stack(
        [pairs[..., 0] * cosine - pairs[..., 1] * sine, pairs[..., 0] * sine + pairs[..., 1] * cosine],
        axis=-1,
    ).reshape(1, 16, 8, 64)
    fused, _ = apply_rope(x, x, offset=offset)
    fused_error = np.abs(np.asarray(fused) - exact).max()
    manual_error = np.abs(np.asarray(_reference_rope(x, offset)) - exact).max()
    assert fused_error <= 1.5 * manual_error
