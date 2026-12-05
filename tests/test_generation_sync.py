"""One device sync per generated frame (PR #8 by 2b3pro), on random weights (no weights, no network)."""

from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

import pocket_tts_mlx
import pocket_tts_mlx.models.tts_model as tts_module
from pocket_tts_mlx.models.tts_model import TTSModel
from pocket_tts_mlx.utils.config import load_config

CONFIG_DIR = Path(pocket_tts_mlx.__file__).parent / "config"
EOS_STEP = 7  # at or after TTSModel._MIN_FRAMES_BEFORE_EOS
FRAMES_AFTER_EOS = 2


@pytest.fixture
def model(no_cached_tokenizer) -> TTSModel:
    mx.random.seed(0)
    config = load_config(CONFIG_DIR / "english_2m_2026-10.yaml")
    model = TTSModel._assemble(config, 0.7, 1, None, config.default_eos_threshold)
    model._estimate_max_gen_len = lambda token_count: 20
    return model


def test_eos_and_audio_share_one_eval_per_step(model, monkeypatch):
    rng = np.random.default_rng(0)
    audio = rng.standard_normal((1, model.config.mimi.sample_rate)).astype(np.float32) * 0.1
    voice = model.get_state_for_audio_prompt(mx.array(audio))

    # Keep the real (lazy) EOS graph, but make it fire at EOS_STEP.
    eos_flags = []
    original = model._run_flow_lm_and_increment_step

    def forced_eos(model_state, text_tokens=None, backbone_input_latents=None, audio_conditioning=None, **kw):
        latent, is_eos = original(model_state, text_tokens, backbone_input_latents, audio_conditioning, **kw)
        if text_tokens is None and audio_conditioning is None:
            is_eos = mx.logical_or(mx.logical_and(is_eos, False), len(eos_flags) == EOS_STEP)
            eos_flags.append(is_eos)
        return latent, is_eos

    evals = []
    real_eval = mx.eval
    monkeypatch.setattr(model, "_run_flow_lm_and_increment_step", forced_eos)
    monkeypatch.setattr(tts_module.mx, "eval", lambda *args: (evals.append(args), real_eval(*args))[1])
    try:
        chunks = list(model.generate_audio_stream(
            voice, "Hello there.", frames_after_eos=FRAMES_AFTER_EOS, warmup_frames=0
        ))
    finally:
        monkeypatch.undo()

    # Frames up to EOS and FRAMES_AFTER_EOS more are yielded; the step after them is
    # evaluated, then dropped.
    assert len(chunks) == EOS_STEP + FRAMES_AFTER_EOS
    assert len(eos_flags) == EOS_STEP + FRAMES_AFTER_EOS + 1
    step_evals = [args for args in evals if any(a is flag for a in args for flag in eos_flags)]
    assert len(step_evals) == len(eos_flags)
    assert all(len(args) == 2 for args in step_evals)
    # With no decoder warmup, no other eval runs during generation.
    assert len(evals) == len(step_evals)
