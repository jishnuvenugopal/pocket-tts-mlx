"""Chunked generation: copy_state and teacher_force_previous_chunk (upstream #401, #443).

Runs a small model on random weights at temperature 0 with a character tokenizer,
so no weights or network are needed. Random-weight Mimi decodes to silence, so the
tests compare the generated latents, not the audio.
"""

from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

import pocket_tts_mlx
from pocket_tts_mlx.models.text_chunking import split_into_best_sentences
from pocket_tts_mlx.models.tts_model import TTSModel
from pocket_tts_mlx.utils.config import load_config

CONFIG_DIR = Path(pocket_tts_mlx.__file__).parent / "config"
TEXT = (
    "The old keeper climbed the stairs. He lit the lamp at dusk. "
    "He wrote it all down. His granddaughter found the notebook."
)


@pytest.fixture
def model(no_cached_tokenizer) -> TTSModel:
    mx.random.seed(0)
    config = load_config(CONFIG_DIR / "english_2m_2026-10.yaml")
    model = TTSModel._assemble(config, 0.0, 1, None, config.default_eos_threshold)
    # Random weights rarely cross the EOS threshold; keep generations short.
    model._estimate_max_gen_len = lambda token_count: 8
    return model


@pytest.fixture
def voice(model):
    rng = np.random.default_rng(0)
    audio = rng.standard_normal((1, model.config.mimi.sample_rate)).astype(np.float32) * 0.1
    return model.get_state_for_audio_prompt(mx.array(audio))


def _chunks(model: TTSModel, max_tokens: int) -> list[str]:
    return split_into_best_sentences(
        model.flow_lm.conditioner.tokenizer, TEXT, max_tokens, **model._text_prompt_kwargs()
    )


def _same(a: mx.array, b: mx.array) -> bool:
    return a.shape == b.shape and np.array_equal(np.array(a), np.array(b))


def _latents(model: TTSModel, monkeypatch, generate) -> list[np.ndarray]:
    """Run `generate()` and return every latent the flow LM produced while generating."""
    produced = []
    original = model._run_flow_lm_and_increment_step

    def spy(model_state, text_tokens=None, backbone_input_latents=None, audio_conditioning=None, **kw):
        out = original(model_state, text_tokens, backbone_input_latents, audio_conditioning, **kw)
        if text_tokens is None and audio_conditioning is None:
            produced.append(np.array(out[0]))
        return out

    monkeypatch.setattr(model, "_run_flow_lm_and_increment_step", spy)
    generate()
    monkeypatch.setattr(model, "_run_flow_lm_and_increment_step", original)
    return produced


def _equal_runs(a: list[np.ndarray], b: list[np.ndarray]) -> bool:
    return len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))


def test_latents_depend_on_the_text(model, voice, monkeypatch):
    a = _latents(model, monkeypatch, lambda: model.generate_audio(voice, "Hello there friend."))
    b = _latents(model, monkeypatch, lambda: model.generate_audio(voice, "Other words entirely."))
    assert not _equal_runs(a, b)


def test_flag_off_generates_every_chunk_afresh_from_the_voice(model, voice, monkeypatch):
    chunks = _chunks(model, 25)
    assert len(chunks) > 1
    whole = _latents(model, monkeypatch, lambda: model.generate_audio(voice, TEXT, max_tokens=25))
    separate = []
    for chunk in chunks:
        separate += _latents(
            model, monkeypatch, lambda c=chunk: model.generate_audio(voice, c, max_tokens=25)
        )
    assert _equal_runs(whole, separate)


def test_copy_state_false_generates_every_chunk_afresh_from_the_voice(model, voice, monkeypatch):
    # Upstream #442/#443: chunks after the first used to start from the previous chunk's state.
    expected = _latents(model, monkeypatch, lambda: model.generate_audio(voice, TEXT, max_tokens=25))
    consumed = _latents(
        model,
        monkeypatch,
        lambda: model.generate_audio(voice, TEXT, max_tokens=25, copy_state=False),
    )
    assert _equal_runs(consumed, expected)


def test_flag_on_forces_exactly_the_previous_chunk_latents(model, voice, monkeypatch):
    calls = []
    original = model._generate_audio_stream_short_text

    def spy(**kwargs):
        calls.append(kwargs)
        yield from original(**kwargs)

    monkeypatch.setattr(model, "_generate_audio_stream_short_text", spy)
    audio = model.generate_audio(voice, TEXT, teacher_force_previous_chunk=True)
    chunks = _chunks(model, 25)
    assert len(calls) == len(chunks) > 1
    assert calls[0]["forced_latents"] is None
    for previous, current, chunk in zip(calls, calls[1:], chunks[1:]):
        produced = mx.concatenate(previous["latents_out"], axis=1)
        assert _same(current["forced_latents"], produced)
        assert chunk in current["text_to_generate"]
        assert current["copy_state"] is True
    assert audio.shape[0] > 0
