"""Header-only strict gate: every config's bundle names/shapes vs the model built from its YAML.

Fetches only safetensors headers (ungated repo, or the gated one with --gated), feeds zero tensors of those
shapes through the real assign_bundle_weights path, then takes one generation step.
"""
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from huggingface_hub import HfApi

import pocket_tts_mlx
import pocket_tts_mlx.conditioners.text as text_mod
import pocket_tts_mlx.models.tts_model as tm
import pocket_tts_mlx.utils.weight_conversion as tm_wc
from pocket_tts_mlx.modules.stateful_module import init_states
from pocket_tts_mlx.utils.config import load_config

sys.path.insert(0, str(Path(pocket_tts_mlx.__file__).parents[1] / "tests"))
from conftest import CharTokenizer  # noqa: E402

text_mod.build_tokenizer = lambda n_bins, path, kind="sentencepiece": CharTokenizer(n_bins)

GATED = "--gated" in sys.argv
REPO = "kyutai/pocket-tts" if GATED else "kyutai/pocket-tts-without-voice-cloning"
PREFIX = f"hf://{REPO}/"
CONFIG_DIR = Path(pocket_tts_mlx.__file__).parent / "config"
only = {a for a in sys.argv[1:] if a != "--gated"}

ok = fail = 0
for yaml in sorted(CONFIG_DIR.glob("*.yaml")):
    stem = yaml.stem
    if only and stem not in only:
        continue
    config = load_config(yaml)
    path = config.weights_path if GATED else config.weights_path_without_voice_cloning
    fn, _, rev = path[len(PREFIX):].partition("@")
    try:
        meta = HfApi().parse_safetensors_file_metadata(REPO, fn, revision=rev or None)
        shapes = {k: v.shape for k, v in meta.tensors.items()}
        bad = {v.dtype for v in meta.tensors.values()} - set(tm_wc._DTYPE_MAP)
        assert not bad, f"unsupported dtypes {bad}"
        model = tm.TTSModel._assemble(config, 0.0, 1, None, config.default_eos_threshold)
        tm.assign_bundle_weights(model, {k: np.zeros(s, np.float16) for k, s in shapes.items()})
        state = init_states(model.flow_lm, batch_size=1, sequence_length=64)
        txt = model.flow_lm.conditioner(model.flow_lm.conditioner.prepare("Hello there."))
        nan = mx.full((1, 1, model.flow_lm.ldim), mx.nan)
        latent, _ = model.flow_lm(nan, txt, state, 1, 0.0, None, model.eos_threshold)
        audio = model.mimi.decode_from_latent(latent[:, None, :], init_states(model.mimi, 1, 256))
        mx.eval(audio)
        layers = len(model.flow_lm.transformer.layers)
        assert latent.shape == (1, model.flow_lm.ldim) and audio.shape[-1] == model.mimi.frame_size
        print(f"PASS {stem:28s} tensors={len(shapes):4d} flow_layers={layers}")
        ok += 1
    except Exception as e:  # report and continue
        print(f"FAIL {stem:28s} {type(e).__name__}: {str(e)[:300]}")
        fail += 1
    finally:
        model = None
        mx.clear_cache()
print(f"{ok} pass, {fail} fail")
