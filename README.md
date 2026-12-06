# pocket-tts-mlx

MLX backend for [pocket-tts](https://github.com/kyutai-labs/pocket-tts) optimized for Apple Silicon.

Runtime is torch-free.

**What's New in 0.4.0**

- In step with upstream Pocket TTS v4 (`a228e82`). The default `english` model is now the `english_2026-10` weights; `english_2026-10_wer_rl` and `english_2026-09_2` are new.
- Small English models: `english_18m_2026-10`, `english_7m_2026-10`, `english_2m_2026-10`, and their `_refl` variants.
- Faster: 1.5x for `english`, 2.2x to 2.8x for the 7m and 2m models.
- Opt-in continuation mode (`--teacher-force-previous-chunk`) carries each chunk on from the previous one.
- `--seed` for reproducible output, per-call `temperature`, and pronunciation dictionaries (`--dictionary`).
- Text chunking keeps decimals, times, URLs, emails, titles and closing quotes with their sentence.
- Requires MLX 0.32 or later.
- Release notes: [v0.4.0](https://github.com/jishnuvenugopal/pocket-tts-mlx/blob/main/CHANGELOG.md).

**Installation**

PyPI install:

```bash
pip install pocket-tts-mlx
```

Local development:

```bash
pip install -e .
```

Model weights are downloaded from Hugging Face on first run. For voice cloning
weights, accept the model terms and authenticate:

```bash
hf auth login
```

**Quickstart**

```python
from pocket_tts_mlx import TTSModel

model = TTSModel.load_model()
state = model.get_state_for_audio_prompt("alba")
audio = model.generate_audio(state, "Hello from MLX!")
```

`load_model()` loads `english` (the `english_2026-10` weights). `load_model("english_2026-09")` loads the 0.3.0 default, and `load_model("b6369a24")` the original weights; pass `temp=0.7` for its old temperature. `load_model(language="french")` selects another shipped config. Pass `config` or `language`, not both.

**CLI**

```bash
pocket-tts-mlx --language english -o hello.wav "Hello, world!"
pocket-tts-mlx --language french -o bonjour.wav "Bonjour."
```

`--temperature` overrides the config value, and `--seed` makes a run reproducible. `--max-tokens` defaults to 50 (25 with `--teacher-force-previous-chunk`), `--frames-after-eos` is unset, and `--warmup-frames` defaults to 0. Text `-` reads stdin.

Small models load the same way: `--language english_7m_2026-10`. They are quicker but less robust than the full-size model.

`--teacher-force-previous-chunk`, or `generate_audio(..., teacher_force_previous_chunk=True)`, makes each chunk of a long text carry on from the previous one: the previous chunk's text and audio are fed in first. It costs one extra prefill per chunk and is off by default, as in upstream.

`generate_audio(..., seed=42)` gives the same output on every run without touching MLX's global random state. `temperature=` overrides the model's temperature for one call.

**Voices**

The default voice follows the language:

- english, and any other stem: `alba`
- french: `estelle`
- italian: `giovanni`
- german: `juergen`
- spanish: `lola`
- portuguese: `rafael`
- dutch: `daan`

Other built-in names (`marius`, `javert`, `jean`, and the rest of the upstream catalog) work with a model loaded from a shipped config. `b6369a24` keeps its original eight voices as audio prompts. A config from outside this package does not accept those names; pass an audio file instead.

**Loudness**

Output level depends on the voice. `juergen` (german) and `daan` (dutch) come out 6 to 9 dB quieter than `alba` or `estelle`, in upstream Pocket TTS as well. `--normalize`, or `generate_audio(..., normalize=True)`, scales speech to about -18 dBFS and holds peaks under -1 dBFS. It is off by default, so output matches upstream unless you ask. `generate_audio_stream` does not normalize.

```bash
pocket-tts-mlx --language german --normalize -o hallo.wav "Guten Morgen."
```

**Brightness**

The french `estelle` voice sounds muffled: above 2 kHz it is about 10 dB below `alba`, in upstream Pocket TTS as well. `--brighten`, or `generate_audio(..., brighten=True)`, adds a +10 dB high shelf at 1.5 kHz. It is off by default. Combined with `--normalize`, brightening runs first. `generate_audio_stream` does not brighten.

```bash
pocket-tts-mlx --language french --brighten --normalize -o bonjour.wav "Bonjour."
```

**Pronunciation dictionary**

A dictionary rewrites the text before generation, for names or acronyms the model says wrong. Write it as YAML or JSON:

```yaml
english:            # english and every english_* model
  - match: MLX
    replace: em el ex
  - match: "Dr\\.?\\s+(\\w+)"
    replace: "Doctor \\1"
    regex: true
common:             # every model
  - match: "&"
    replace: and
```

```bash
pocket-tts-mlx --dictionary ~/names.yaml -o out.wav "MLX & Dr. Who."
```

A plain `match` replaces whole words only, and `case_insensitive: true` ignores case. For a model loaded from `english_2026-10`, the `english` section runs first, then `english_2026-10`, then `common`. Repeat `--dictionary` to combine files; later files run after earlier ones. In Python, pass `dictionary=` a file path or a `UserDictionary` to `generate_audio` or `generate_audio_stream`. Nothing is loaded unless you ask.

**Onset options**

`--warmup-frames`, `--trim-start-ms`, and `--fade-in-ms` still trim or fade the start of the file. They default to 0. Each chunk also fades its first 5 ms on its own.

**Requirements**

- Python 3.10+
- Apple Silicon Mac (M1/M2/M3/M4)
- MLX 0.32 or later
- Internet access for initial model downloads

**Notes**

- Voice cloning requires Hugging Face access to `kyutai/pocket-tts`.
- Non-voice-cloning weights are used automatically when voice cloning is unavailable.

**Release Notes**

- Latest: [v0.4.0](https://github.com/jishnuvenugopal/pocket-tts-mlx/blob/main/CHANGELOG.md)
- Previous package: [PyPI 0.3.0](https://pypi.org/project/pocket-tts-mlx/0.3.0/)
