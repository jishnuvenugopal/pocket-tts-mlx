# Changelog

## v0.4.0 - 2026-12-06

In step with upstream Pocket TTS `a228e82` (v4.0.1 and later).

### Added

- `english_2026-09_2`, `english_2026-10`, and `english_2026-10_wer_rl` models.
- Six small English models: `english_18m_2026-10`, `english_7m_2026-10`, `english_2m_2026-10`, and their `_refl` variants. They need grouped-query attention, a separate attention width, a `z_dim` backbone projection, a low-rank text table, the `pointwise` sampler, and a narrower Mimi decoder; all of these are now supported.
- Opt-in continuation mode: `generate_audio(..., teacher_force_previous_chunk=True)` and `--teacher-force-previous-chunk`. Each chunk after the first continues the previous one: its text is fed together with the previous chunk's, and the previous chunk's audio is teacher-forced. Chunks default to 25 tokens in this mode. Off by default.
- Reproducible sampling: `generate_audio(..., seed=42)`, `generate_audio_stream(..., seed=42)` and `--seed`. Seeded calls draw noise from their own MLX keys, so they don't use or change the global random state. Unseeded calls behave as before. From PR #9 by 2b3pro.
- Pronunciation dictionaries: `generate_audio(..., dictionary=...)`, `generate_audio_stream(..., dictionary=...)` and `--dictionary FILE` (repeatable) rewrite the text before generation. Entries are whole-word literals or regular expressions, in YAML or JSON, under a language family (`english`), a config name, or `common`. Off unless asked. From PR #5 by 2b3pro; its decimal and currency rewrites are not included, since upstream doesn't make them and the chunker already keeps decimals whole.
- Per-call `temperature` on `generate_audio` and `generate_audio_stream`. It overrides the model's temperature for that call only.
- A config can set its own `default_eos_threshold`. The small models use -1.0. `load_model(eos_threshold=...)` still overrides it.

### Changed

- The default `english` model is now the `english_2026-10` weights.
- Requires MLX 0.32 or later (was 0.20). The fused attention and RoPE kernels are tested on 0.32.3.
- `max_tokens` and `--max-tokens` default to unset: 50 tokens per chunk, or 25 with continuation mode.
- Built-in voices use upstream's restored states, which end on a short pause.
- Text chunking follows upstream. Decimal numbers, decimal commas, times, URLs, emails, and titles such as "Dr." no longer end a chunk, and closing quotes stay with their sentence.
- Curly apostrophes, and dashes in some languages, are replaced before generation, as in upstream configs.

### Performance

- Faster generation: 1.5x for `english`, 2.8x for 7m, and 2.2x for 2m (5.3 s of audio on an M1 Pro: 719 to 480 ms, 1756 to 634 ms, 842 to 375 ms). Mimi cache writes are vectorized, attention and RoPE use MLX's fused kernels, and each generated frame needs one device sync instead of two, with the flow step queued before its decode is built. Temperature-0 output is unchanged or within float tolerance of upstream. From PRs #6, #7, and #8 by 2b3pro.

### Fixed

- Loading a voice state exported by another model now fails with a clear error.
- `stream_audio_chunks` closes the WAV when generation fails, and writes the real length into the header of seekable files.
- Configs are read as UTF-8.
- With `copy_state=False`, every chunk of a long text now starts from the voice prompt. Before, chunks after the first started from the previous chunk's state. Only the last chunk is generated in the caller's state.

## v0.3.0 - 2026-10-16

### Added

- Current Pocket TTS languages, including french, german, dutch, italian, portuguese, spanish, the 24-layer previews, and `english_drifting`.
- Drifting, flow-matching, and LSD samplers. `tokenizer.json` for current models. SentencePiece remains for `b6369a24`.
- Per-language built-in voices. The CLI default is `alba`, `estelle`, `giovanni`, `juergen`, `lola`, `rafael`, or `daan`.
- `--language`, `--config`, and `--temperature`. Text `-` reads stdin. `sampler_decode_steps` replaces `lsd_decode_steps`, which still works as a deprecated alias.
- Voice-state `.safetensors` files load as voices from a local path, `hf://`, or an http(s) URL.
- Opt-in brightening: `generate_audio(..., brighten=True)` and `--brighten` add a +10 dB high shelf at 1.5 kHz. The french `estelle` voice is about 10 dB darker than `alba` above 2 kHz, in upstream as well. Off by default; with `--normalize`, brightening runs first.
- Opt-in loudness normalization: `generate_audio(..., normalize=True)` and `--normalize` scale speech to about -18 dBFS with peaks under -1 dBFS. Off by default. `juergen` and `daan` speak 6 to 9 dB quieter than the other defaults, in upstream as well.

### Changed

- The default model is `english` (the `english_2026-09` weights) at temperature 0.3. That includes `b6369a24` unless `temp=0.7` is passed.
- Every model, including `b6369a24`, uses tanh GELU in the backbone FFN.
- The CLI voice is no longer `marius`.
- `--max-tokens` defaults to 50, down from 500. `--frames-after-eos` is unset, down from 7. `--warmup-frames` defaults to 0, down from 1.
- `generate_audio` and `generate_audio_stream` default `warmup_frames` to 0, down from 1.
- Loading raises on a weight bundle with missing, extra, or wrongly shaped tensors. v0.2.1 skipped them silently.
- New runtime dependency: `tokenizers>=0.21`.
- Text prompts follow each config's flags: capitalization, terminal punctuation, short-input padding, semicolon removal, and character replacements.

### Fixed

- EOS is ignored before frame 6.
- Each chunk fades in over its first 5 ms.
- Cloned voice prompts end on a short pause.
- Non-16-bit WAV prompts load through soundfile.
- Generation uses the prepared chunk text, not the raw chunk.

## v0.2.1 - 2026-02-11

### Added

- Startup artifact cleanup controls in CLI and Python API:
  - `warmup_frames` / `--warmup-frames`
  - `trim_start_ms` / `--trim-start-ms`
  - `fade_in_ms` / `--fade-in-ms`

### Improved

- Ported upstream dynamic KV cache sizing behavior to reduce unnecessary cache preallocation.
- Materialized generated audio in `generate_audio()` to align reported timing with end-to-end usage.
- README updated with recommended clean-onset command and option explanations.

## v0.2.0 - 2026-02-03

- Initial public MLX release on PyPI.
