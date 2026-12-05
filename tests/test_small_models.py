"""Small-model architecture options from upstream a228e82 (no weights, no network)."""

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

import pocket_tts_mlx
from pocket_tts_mlx.models.tts_model import TTSModel
from pocket_tts_mlx.modules.attention import StreamingMultiheadAttention
from pocket_tts_mlx.modules.rope import RotaryEmbedding
from pocket_tts_mlx.modules.stateful_module import init_states
from pocket_tts_mlx.utils.config import load_config

CONFIG_DIR = Path(pocket_tts_mlx.__file__).parent / "config"
SMALL = [
    "english_18m_2026-10",
    "english_18m_refl_2026-10",
    "english_7m_2026-10",
    "english_7m_refl_2026-10",
    "english_2m_2026-10",
    "english_2m_refl_2026-10",
]


def _assemble(stem: str) -> TTSModel:
    config = load_config(CONFIG_DIR / f"{stem}.yaml")
    return TTSModel._assemble(config, 0.0, 1, None, config.default_eos_threshold)


@pytest.mark.parametrize("stem", SMALL)
def test_small_configs_build_with_their_options(stem: str, no_cached_tokenizer):
    config = load_config(CONFIG_DIR / f"{stem}.yaml")
    model = _assemble(stem)
    flow = model.flow_lm
    t = config.flow_lm.transformer
    attn = flow.transformer.layers[0].self_attn
    assert attn.attn_dim == (t.attn_dim or t.d_model)
    assert attn.num_kv_heads == (t.num_kv_heads or t.num_heads)
    assert flow.z_proj.weight.shape == (config.flow_lm.z_dim, t.d_model)
    assert flow.out_eos.weight.shape == (1, config.flow_lm.z_dim)
    rank = config.flow_lm.lookup_table.rank
    if rank is None:
        assert flow.conditioner.proj is None
    else:
        assert flow.conditioner.embed.weight.shape[1] == rank
        assert flow.conditioner.proj.weight.shape == (config.flow_lm.lookup_table.dim, rank)
    decoder = config.mimi.decoder_transformer
    assert model.mimi.decoder_transformer.transformer.layers[0].self_attn.embed_dim == decoder.d_model
    assert config.default_eos_threshold == -1.0


@pytest.mark.parametrize("stem", ["english_7m_2026-10", "english_2m_2026-10"])
def test_small_model_takes_a_generation_step_on_random_weights(stem: str, no_cached_tokenizer):
    model = _assemble(stem)
    state = init_states(model.flow_lm, batch_size=1, sequence_length=64)
    text = model.flow_lm.conditioner(model.flow_lm.conditioner.prepare("Hello there."))
    nan = mx.full((1, 1, model.flow_lm.ldim), mx.nan)
    latent, is_eos = model.flow_lm(nan, text, state, 1, 0.0, None, model.eos_threshold)
    assert latent.shape == (1, model.flow_lm.ldim)
    assert not bool(mx.any(mx.isnan(latent)))
    audio = model.mimi.decode_from_latent(latent[:, None, :], init_states(model.mimi, 1, 256))
    assert audio.shape[0] == 1 and audio.shape[-1] == model.mimi.frame_size


def test_grouped_query_attention_matches_explicitly_repeated_heads():
    mx.random.seed(0)
    d_model, heads, kv_heads, attn_dim = 16, 4, 2, 32
    gqa = StreamingMultiheadAttention(d_model, heads, RotaryEmbedding(), attn_dim, kv_heads)
    full = StreamingMultiheadAttention(d_model, heads, RotaryEmbedding(), attn_dim, heads)
    d = attn_dim // heads
    w = np.array(gqa.in_proj.weight)
    q_w, k_w, v_w = w[:attn_dim], w[attn_dim : attn_dim + kv_heads * d], w[attn_dim + kv_heads * d :]

    def repeat(x):  # each kv head serves consecutive query heads, as torch repeat_interleave
        return np.repeat(x.reshape(kv_heads, d, d_model), heads // kv_heads, axis=0).reshape(-1, d_model)

    full.in_proj.weight = mx.array(np.concatenate([q_w, repeat(k_w), repeat(v_w)]))
    full.out_proj.weight = gqa.out_proj.weight
    x = mx.random.normal((1, 5, d_model))
    s_gqa = {"self_attn": gqa.init_state(1, 8)}
    s_full = {"self_attn": full.init_state(1, 8)}
    gqa._module_absolute_name = full._module_absolute_name = "self_attn"
    assert s_gqa["self_attn"]["cache"].shape[3] == kv_heads
    out_gqa = gqa(x, s_gqa)
    out_full = full(x, s_full)
    assert np.allclose(np.array(out_gqa), np.array(out_full), atol=1e-5)


def test_full_size_config_keeps_the_default_eos_threshold():
    config = load_config(CONFIG_DIR / "english.yaml")
    assert config.default_eos_threshold == -4.0
