"""Voice cloning from audio, on random weights (no weights, no network).

Regression for issue #3: in 0.2.1, `_encode_audio` called `mx.transpose` with two
axes on the 3-D Mimi latent and every WAV voice crashed. The test idea comes from
PR #10 by 2b3pro.
"""

from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

import pocket_tts_mlx
from pocket_tts_mlx.models.tts_model import TTSModel
from pocket_tts_mlx.utils.config import load_config

CONFIG_DIR = Path(pocket_tts_mlx.__file__).parent / "config"


def _model(config_name: str) -> TTSModel:
    config = load_config(CONFIG_DIR / config_name)
    return TTSModel._assemble(config, 0.0, 1, None, -4.0)


@pytest.mark.parametrize("config_name", ["english.yaml", "b6369a24.yaml"])
def test_encode_audio_returns_batch_frames_and_model_width(config_name: str, no_cached_tokenizer):
    model = _model(config_name)
    sample_rate = model.config.mimi.sample_rate
    audio = mx.zeros((1, 1, sample_rate))
    conditioning = model._encode_audio(audio)
    frames = int(np.ceil(model.config.mimi.frame_rate))
    assert conditioning.ndim == 3
    assert conditioning.shape[0] == 1
    assert abs(conditioning.shape[1] - frames) <= 1
    assert conditioning.shape[2] == model.config.flow_lm.transformer.d_model


def test_audio_prompt_fills_the_flow_lm_state(no_cached_tokenizer):
    model = _model("english.yaml")
    sample_rate = model.config.mimi.sample_rate
    rng = np.random.default_rng(0)
    audio = rng.standard_normal((1, 2 * sample_rate)).astype(np.float32) * 0.1
    state = model.get_state_for_audio_prompt(mx.array(audio))
    caches = [module_state["cache"] for module_state in state.values() if "cache" in module_state]
    assert caches
    assert all(cache.shape[2] > 0 for cache in caches)
