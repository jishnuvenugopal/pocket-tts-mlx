"""Per-call temperature and seed (PR #9 by 2b3pro), on random weights (no weights, no network).

Random-weight Mimi decodes to silence, so the tests compare the generated latents.
"""

from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

import pocket_tts_mlx
from pocket_tts_mlx.models.tts_model import TTSModel
from pocket_tts_mlx.utils.config import load_config

CONFIG_DIR = Path(pocket_tts_mlx.__file__).parent / "config"
TEXT = "The keeper climbed the stairs. He lit the lamp at dusk."


@pytest.fixture
def model(no_cached_tokenizer) -> TTSModel:
    mx.random.seed(0)
    config = load_config(CONFIG_DIR / "english_2m_2026-10.yaml")
    model = TTSModel._assemble(config, 0.7, 1, None, config.default_eos_threshold)
    model._estimate_max_gen_len = lambda token_count: 6
    return model


@pytest.fixture
def voice(model):
    rng = np.random.default_rng(0)
    audio = rng.standard_normal((1, model.config.mimi.sample_rate)).astype(np.float32) * 0.1
    return model.get_state_for_audio_prompt(mx.array(audio))


def _run(model, monkeypatch, **kwargs):
    """Generated latents and the temperature of every flow call."""
    latents, temperatures = [], []
    original = model._run_flow_lm_and_increment_step

    def spy(model_state, text_tokens=None, backbone_input_latents=None, audio_conditioning=None, **kw):
        temperatures.append(kw.get("temperature"))
        out = original(model_state, text_tokens, backbone_input_latents, audio_conditioning, **kw)
        if text_tokens is None and audio_conditioning is None:
            latents.append(np.array(out[0]))
        return out

    monkeypatch.setattr(model, "_run_flow_lm_and_increment_step", spy)
    model.generate_audio(model._voice, TEXT, max_tokens=25, **kwargs)
    monkeypatch.setattr(model, "_run_flow_lm_and_increment_step", original)
    return latents, temperatures


@pytest.fixture
def run(model, voice, monkeypatch):
    model._voice = voice
    return lambda **kwargs: _run(model, monkeypatch, **kwargs)


def _equal(a, b) -> bool:
    return len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))


def test_same_seed_reproduces_whatever_the_global_rng(run):
    mx.random.seed(1)
    first, _ = run(seed=42)
    mx.random.seed(123)  # A different global state between requests.
    second, _ = run(seed=42)
    assert _equal(first, second)


def test_seeded_call_leaves_the_global_rng_alone(run):
    mx.random.seed(7)
    expected = np.array(mx.random.normal((4,)))
    mx.random.seed(7)
    run(seed=1)
    assert np.array_equal(np.array(mx.random.normal((4,))), expected)


def test_different_seeds_differ(run):
    a, _ = run(seed=42)
    b, _ = run(seed=43)
    assert not _equal(a, b)


def test_unseeded_calls_still_use_the_global_rng(run):
    mx.random.seed(5)
    a, _ = run()
    mx.random.seed(5)
    b, _ = run()
    c, _ = run()
    assert _equal(a, b)
    assert not _equal(b, c)


def test_temperature_override_reaches_every_flow_step(run, model):
    _, temperatures = run(seed=1, temperature=0.35)
    assert temperatures and all(t == 0.35 for t in temperatures)
    assert model.temp == 0.7


def test_temperature_zero_ignores_the_seed(run):
    a, _ = run(seed=1, temperature=0.0)
    b, _ = run(seed=2, temperature=0.0)
    assert _equal(a, b)


def test_negative_temperature_is_rejected(run):
    with pytest.raises(ValueError, match="non-negative"):
        run(temperature=-0.1)
