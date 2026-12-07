---
plan: 003
title: Sync with upstream Pocket TTS v4 and settle the open PRs
issue: 003
type: implementation
status: approved
revision: 2
created: 2026-12-05
updated: 2026-12-05
---

# Plan 003: Sync with upstream Pocket TTS v4 and settle the open PRs

## Owner Decisions (5 Dec 2026)

The owner approved this plan as written ("plans are good") and asked to start fixing:

1. **Target SHA:** upstream `main` at `a228e82`.
2. **Small models:** in scope (S4).
3. **PRs:** follow the PR table below. Commenting on, closing or pushing anything still waits for the owner.
4. **Downloads:** still asked for one at a time. V0 needs the gated voice-cloning weights; S0 needs an upstream venv and the new weights.

Weight-free slices (S1, S2) run before V0 and S0, because they need no downloads.

## Progress (5 Dec 2026)

- **S2 done** (`1926df6`): the port's `text_chunking.py` equals upstream `a228e82` except for a local `Tokenizer` protocol. Upstream's 34 chunker tests pass. They skip when the english `tokenizer.json` is not cached. A SentencePiece spot check (`tokenizer.model`) handles decimals, titles, URLs and emails. It does not split after `"Stop."` with a closing quote, because SentencePiece merges `."` into one token. That is unchanged from 0.3.0.
- **S1 done** (`2a3abcc`). The real-model check is offline, `english` + `alba` at temperature 0, plain sentence with a decimal: `HEAD` and `v0.3.0` produce bit-identical audio, so the voice-state check accepts the published states. The CLI writes through soundfile, so the WAV header fix only affects `stream_audio_chunks` callers.
- **V0 weight-free half done**: `tests/test_voice_cloning.py` runs `_encode_audio` and a full audio-prompt state on random weights. It fails on the 0.2.1 transpose and passes now. A real WAV clone still waits on the gated `kyutai/pocket-tts` repo: the owner's token gets `GatedRepoError`, so the owner must accept its terms on Hugging Face.
- **S0 approach**: run the `a228e82` source through the existing `../parity/upstream-41cbc84-venv` (torch already installed). Do not build a new 900 MB venv. Keep the source checkout next to it, outside the repo, and print `pocket_tts.__file__` and the torch version before trusting any parity number.
- **Downloaded** (5 Dec 2026, owner approved) from `kyutai/pocket-tts-without-voice-cloning`, about 1.1 GB: `english` (`english_2026-10`), `english_2026-09_2` and `english_2026-10_wer_rl` at 219 MB each; 18m ×2 at 111.7 MB; 7m ×2 at 66.5 MB; 2m ×2 at 46.7 MB; plus small voice states.

- **S0 done**: the upstream source is at `../parity/upstream-a228e82-src`, run through `upstream-41cbc84-venv` (torch 2.14.1); `pocket_tts.__file__` resolves to the checkout. The owner approved the downloads, and about 1.1 GB is now cached.
- **S3 done**: `english` (now `english_2026-10`), `english_2026-09_2`, `english_2026-10` and `english_2026-10_wer_rl`, with the voice pin moved to `0fc1853`.
- **Parity at S3 HEAD (temperature 0)**: every case has the same length on both sides. Correlation:

  | case | corr |
  |---|---|
  | `english`/alba | 0.99892 |
  | `english`/alba, apostrophes, Dr., URL, dash, p.m. | 0.99837 |
  | `english_2026-09_2` | 0.99979 |
  | `english_2026-10_wer_rl` | 0.99962 |
  | `english_2026-09` | 0.99884 |
  | `french`/estelle | 0.99991 |
  | `german`/juergen | 0.99997 |

- **S4 done**: all six small configs load under the strict weight walker, and full-size MLX output is bit-identical before and after S4. Parity on two texts per model (temperature 0, same lengths everywhere):
  - 7m, 7m_refl, 2m and 2m_refl: corr 0.999–1.00000 (2m SNR 74–77 dB).
  - 18m and 18m_refl on "Hello world! I am Kyutai's pocket TTS…": corr 1.00000.
  - 18m and 18m_refl on two ordinary sentences ("She sells sea shells…", "Please call me back…"): corr 1.00000, SNR 52–81 dB, normal lengths.
  - 18m and 18m_refl on "The quick brown fox… 3.14 meters away.": corr 0.854 and 0.964. This is the models' own sensitivity, not a port bug:
    - The per-step latent error early on is the same size as for 7m and `english` (median 4e-6 relative).
    - Upstream torch drifts from itself by the same amount when 3e-6 relative noise is added at every step: corr 0.97 (18m), 0.83 (18m_refl), 0.992 (7m), 0.99999 (`english`).
    - A single nudge at step 0 does not do it; float differences that enter at every step do.

- **S5 done**: `teacher_force_previous_chunk` (#401) with 25-token chunks and a 12-frame decoder warmup, `--teacher-force-previous-chunk`, and the `copy_state=False` fix (#442/#443). Weight-free tests compare latents, because random-weight Mimi decodes to silence. The `copy_state` test fails on the old code.
- **S5 parity** on a four-sentence text at temperature 0, same length everywhere. Correlation port vs upstream:

  | model | flag off | flag on |
  |---|---|---|
  | `english` | 0.998 | 0.999 |
  | 2m | 1.00000 | 1.00000 |
  | 7m | 0.978 | 0.712 |

  Upstream drifts further from itself under 3e-6 noise per step: 7m 0.777 / 0.456, `english` 0.961 / 0.920. So the port is inside upstream's own numerical spread.

- **P1 done** (PR #9, reimplemented with credit): per-call `seed` and `temperature`, and CLI `--seed`.
  - Seeded calls split an MLX key per chunk and per flow step, prefills included, so the global random state is untouched.
  - Real weights: unseeded output at temperature 0.3 is bit-identical to before. `seed=42` reproduces across different global states, `seed=43` differs, and the CLI with `--seed 7` writes byte-identical files.
  - Weight-free tests fail when the key is ignored.
  - PR #9's CLI `--temperature` already existed, so only `--seed` is new.

- **P2 done** (PRs #6, #7, #8, reimplemented with credit, one commit each, plus one follow-up).
  - #6 (`9208969`): Mimi cache writes are one `mx.put_along_axis` per tensor instead of a Python loop with a device read per frame. Output bit-identical on all 19 parity cases. The new oversized-update `ValueError` is not reached by cloning: random-weight prompts of 1, 12 and 30 s load at HEAD as before P2.
  - #7 (`0256974`): `mx.fast.scaled_dot_product_attention` (FlowLM `mask="causal"`, GQA without repeating keys; Mimi boolean window mask) and `mx.fast.rope` per tensor, with per-row offsets for Mimi. RoPE passes periods computed in double precision. With `base=` alone, the kernel's error against float64 is twice the manual code's (1.0e-3 vs 5.1e-4 at step 3000).
    - Parity: 17 of 19 cases are unchanged to 3 decimals. Two of the cases that were already chaotic moved: 7m case 5 (corr 0.9998 to 0.998, 33 to 23 dB) and the 18m fox sentence (0.85 / 0.96 to 0.86 / 0.95).
    - Continuation: `english` 0.990 / 0.999 (flag off / on, was 0.998 / 0.999); 2m 1.0 / 1.0. 7m flag off fell from 0.978 to 0.59 and ends one frame early.
    - The 7m change is SDPA rounding, not RoPE: #6 reproduces S5 bit for bit, and HEAD with the old manual RoPE gives 0.59 too. Upstream with 3e-6 noise per step drifts from itself to 0.36 to 0.88 over four noise seeds, and two of the four also end one frame early. So it stays inside upstream's own spread.
  - #8 (`46f5f07`): the Mimi decode is built before EOS is read, and one `mx.eval(is_eos, audio)` per frame replaces two syncs. Output bit-identical to #7 on all 19 cases.
  - Follow-up (`273ff74`, not from a PR): `mx.async_eval(next_latent, is_eos)` starts the flow step before the decode graph is built. Without it, #8 alone made 2m about 9% slower than #7 (five interleaved rounds: 358 to 389 ms), because the GPU sat idle while Python built the decode. Output bit-identical, continuation mode included.
  - Warm median for 5.3 s of audio at temperature 0 (`koder/docs/parity-scripts/bench.py`, Apple M1 Pro, MLX 0.32.3). #7, #8 and the follow-up were measured interleaved, three rounds each, median of medians:

    | Model | Before | #6 | #7 | #8 | Follow-up | Speed-up |
    |---|---|---|---|---|---|---|
    | `english` | 719 ms (7.3x RT) | 673 | 535 | 516 | 480 (11.0x RT) | 1.50x |
    | 7m | 1756 ms (3.1x RT) | 968 | 738 | 718 | 634 (8.5x RT) | 2.77x |
    | 2m | 842 ms (6.2x RT) | 635 | 367 | 385 | 375 (13.9x RT) | 2.25x |

    Single runs vary by up to 15%, so compare only interleaved runs.

- **P3 done** (PR #5, dictionary part only, with credit): `pocket_tts_mlx/dictionary.py` (`UserDictionary`, `DictionaryEntry`), `dictionary=` on `generate_audio` and `generate_audio_stream` (an object or a file path), and repeatable CLI `--dictionary FILE`.
  - Applied to the whole text before chunking. Sections run in the order: language family (config name up to the first `_`; `b6369a24` counts as `english`), exact config name, `common`.
  - Left out: the PR's built-in decimal and currency rewrites, because upstream does not make them and they would change default output. Auto-loading from `~/.config/pocket-tts/` is also left out, pending the owner's decision. Without a dictionary the code path is unchanged.
  - Fixed from the PR: literal entries inserted `replace` through `re.sub`, so a backslash was read as an escape. Unknown entry keys and bad group references now fail when the file is loaded.
  - Checks: 23 weight-free tests; mutation checks (literal `re.sub`, dictionary not applied, family section dropped) each fail a test. On the real `english` model at temperature 0, `--dictionary` on "MLX & Python are fast." writes a file byte-identical to generating "em el ex and Python are fast." directly.

- **R prepared** (6 Dec 2026): version 0.4.0, `mlx>=0.32` (was 0.20; `mask="causal"` SDPA and `freqs=` RoPE are tested on 0.32.3 and 0.32.5, older releases are not), README "What's New", CHANGELOG `v0.4.0 - 2026-12-06`, AGENTS current release.
  - Build: sdist and wheel are in `dist/` next to the 0.3.0 files. On 6 Dec 2026 their package files, README and metadata (`0.4.0`, `mlx>=0.32`) were checked identical to `git archive 318d417`; tag `318d417`, since later commits touch `koder/` only. `twine check` passes. Setuptools warns that the license metadata format is deprecated; the warning is unchanged since 0.3.0.
  - Fresh-venv smoke test from the wheel (MLX 0.32.5, outside the repo, HF offline): default `english`, 2m with `--seed 7` (two runs byte-identical), and french with `--dictionary` and `--teacher-force-previous-chunk` all write finite audio at -19 to -22 dBFS. No ASR check: the Whisper model was pruned from the cache.
  - Tagging, pushing and PyPI upload stay with the owner.
  - Acceptance status:
    - Configs: corrected on 6 Dec 2026. 15 of 29 bundles are in the local HF cache (not 16). The 14 missing are dutch, italian, portuguese, spanish, `english_2026-01`, `english_2026-04`, and all eight `_24l` variants.
    - Header gate (6 Dec 2026, `koder/docs/parity-scripts/header_gate.py`): 29 of 29 pass. For each config, the bundle's tensor names and shapes from the ungated repo match the model built from the YAML through `assign_bundle_weights`, and the model takes one flow step and one Mimi decode. That includes the eight `_24l` variants (24 flow layers, 358 tensors), so the S4/P2 attention changes run at 24 layers. All dtypes are BF16 or F32, which the loader supports (the `english_2026-0x_24l` files mix both). This is a header-and-shape gate with zero weights, not a strict load of real values. Real-weight numerics for `_24l` and the other 14 uncached bundles were not checked; their code path is the 6-layer one already at parity, with more layers.
    - Correlation: at least 0.995 for `english`, french, german, 7m and 2m. 18m reaches 1.0 on ordinary sentences but 0.86 / 0.95 on the fox sentence, which was shown to be the model's sensitivity, not a port bug.
    - Upstream chunker cases pass, the weight-free tests pass (197), and `git diff --check` is clean.
    - **Voice cloning verified** (7 Dec 2026, after the owner accepted the `kyutai/pocket-tts` terms):
      - Header gate with `--gated`: 29 of 29 gated bundles pass, the same as the ungated ones. The gated and ungated files have the same size and layout and different values.
      - Temperature 0, WAV prompt from `../samples/`, upstream `a228e82` torch vs the port: `english` <- `english_alba.wav` corr 0.99943 (SNR 29.4 dB); `english` <- `french_estelle.wav` 0.99998; `german` <- `german_juergen.wav` 0.99995; `english_7m_2026-10` and `english_2m_2026-10` <- `english_alba.wav` 1.00000. Lengths and levels are equal.
      - `b6369a24` (port-only; upstream `a228e82` dropped the config) loads with `has_voice_cloning = True` and clones to finite audio. The CLI `--voice FILE.wav --language german` works too.
      - The prompt WAVs are model outputs of stock voices, not human recordings. Issue #3's crash is fixed per the weight-free test and this run.

## Capability Statement

`pocket-tts-mlx` `0.4.0` loads every upstream inference config at the target SHA, including the new default `english` (`english_2026-10`). It matches upstream at temperature 0. It chunks text the way upstream does, and voice cloning from a WAV works. Useful work from the external PRs lands on top, with credit.

## Evidence (5 Dec 2026)

- The repo is clean and level with `origin/main` (`8dc7a1f`). `.venv/bin/python -m pytest -q` gives 74 passed on MLX 0.32.3. One earlier run gave 73 passed and 1 skipped; the skip did not recur.
- Upstream diff `41cbc84...a228e82` touches 111 files. The inference files are `text_chunking.py`, `tts_model.py`, `flow_lm.py`, `mimi.py`, `model_state.py`, `attention.py`, `transformer.py`, `text_conditioner.py`, `mlp.py`, `utils/config.py`, `default_parameters.py`, `data/audio*.py`, `main.py`, and the configs. Out of scope: `rust/`, `training/`, the `serve` and API changes, the RL and distillation work, the README community lists, and CI.
- **Issue #3 / PR #10:** 0.3.0 no longer has the bad `mx.transpose(encoded, (-1, -2))`. `MimiModel.encode_to_latent` returns `[B, T, C]` (`pocket_tts_mlx/models/mimi.py:88`), and `_encode_audio` uses it as it is (`pocket_tts_mlx/models/tts_model.py:428`). This conclusion comes from reading the code only. Cloning from a real WAV has never been run, because the local HF cache holds only `pocket-tts-without-voice-cloning`.
- **PR #4:** `main` already sub-splits oversized sentences on `,;:` (`text_chunking.py:166`). Two small gaps remain: no warning when a clause still cannot be split, and no regression test for the 104-token example.
- **PR #9:** `--temperature` already exists. Only `seed` and per-generation RNG keys are new.
- **PR #5:** upstream now keeps decimals intact in the chunker (#399, #409, #411), but it has no pronunciation dictionary. That part is new.
- **PRs #6, #7, #8:** standalone performance work. #7 and #6 touch `attention.py`, which S4 changes (GQA and `attn_dim`). #8 touches `tts_model.py`, which S5 changes.

## PR Table

| PR | What it does | Proposal |
|---|---|---|
| #10 voice-cloning swapaxes | Fixes the 0.2.1 crash | Close as fixed in 0.3.0 once V0 passes. Adopt its regression test idea, with credit. Then close issue #3. |
| #4 oversized sentence chunking | Clause fallback | Close as superseded by the 0.3.0 and S2 chunker. Fold the warning and the 104-token test into S2, with credit. |
| #9 seed and temperature | Reproducible sampling | Reimplement `seed` (P1) after the sync, with credit. |
| #8 single sync per step | About 18% lower latency | Reimplement after S5 (P2), with a parity check and a benchmark. |
| #7 fused SDPA and RoPE | About 55% faster attention | Reimplement after S4 (P2). `mx.fast.scaled_dot_product_attention` handles GQA natively. |
| #6 vectorized Mimi cache | Faster cache writes | Reimplement (P2), with a parity check and a benchmark. |
| #5 normalization and dictionaries | Decimal and currency text, user dictionaries | Upstream S2 covers the decimals. A dictionary feature is optional (P3). Auto-loading from `~/.config` is an owner call. |

## Slices

Each slice gets one commit, a clean tree in between, weight-free tests, and a temperature-0 parity check against the upstream venv at the target SHA, where weights apply.

- **V0 Verify issue #3.** Run a real `--voice some.wav` generation with the cloning weights, after the owner approves the download. Add a weight-free `_encode_audio` shape test. Stop if cloning fails: fix it first.
- **S0 Parity harness.** Make a new upstream venv at the target SHA, outside the repo, as in `koder/docs/parity-harness.md`. Pin the new configs and weight revisions.
- **S1 Small upstream fixes:**
  - UTF-8 config reads (#392);
  - `replace_characters` for curly apostrophes and dashes (#387);
  - capitalization after an opening quote or bracket (#437);
  - a `default_eos_threshold` per config;
  - the `POCKET_TTS_ERROR_WITHOUT_EOS` rename (#436);
  - float sample rates (#435);
  - rejecting a voice state from another model (#450);
  - closing the WAV writer on failure (#451).
- **S2 Chunker:** inner punctuation, titles, URLs and emails, decimal commas, never ending a chunk on a decimal number, and closing quotes kept with their sentence (#399, #409, #411, #415). Port upstream's new tests in `tests/test_split_sentences.py`. Add the PR #4 warning and its 104-token test.
- **S3 Configs and full-size weights** (the voice pin moves here, not in S1: at `ab24877` and at the target pin `0fc1853`, `languages/english` voice states belong to the newer English weights, not to `english_2026-09`): `english_2026-09_2`, `english_2026-10` (the new default `english`), `english_2026-10_wer_rl`, the pinned predefined voice states (#378), and the new config schema fields.
- **S4 Small models (if in scope):**
  - FlowLM `z_dim` projection, `attn_dim`, `num_kv_heads` (GQA) and `dim_feedforward`;
  - a low-rank LUT (`rank`);
  - the `pointwise` flow type;
  - Mimi `decoder_seanet` and `decoder_transformer`, and a separate Mimi weights override;
  - the six `english_{18m,7m,2m}[_refl]_2026-10` configs.
  Check parity for each size.
- **S5 Continuation mode:** `teacher_force_previous_chunk` (#401) with 25-token chunks and decoder warmup frames. Also the `copy_state=False` semantics: every chunk starts from the voice prompt (#443). Add a CLI flag if upstream's `generate` has one.
- **P1 Seed (PR #9).** **P2 Performance (PRs #6, #7, #8):** one commit each, each with a parity check and a before/after benchmark on MLX 0.32.3. **P3 Dictionaries (PR #5):** optional.
- **R Release `0.4.0`:** `CHANGELOG.md`, README, AGENTS "Current release", build, `twine check`, and a fresh-venv smoke test. Tagging, pushing and publishing to PyPI stay with the owner.

## Acceptance Criteria

- Every in-scope upstream YAML at the target SHA loads under strict weight checks.
- At temperature 0, correlation with upstream is at least 0.995 for `english`, one non-English language, and each small-model size in scope.
- Upstream's chunker test cases pass against the port's chunker.
- Voice cloning from a WAV produces speech.
- The weight-free tests pass, and `git diff --check` is clean.

## Risks

- Weight revisions on HF move. Pin every `@sha`.
- GQA and low-rank paths can load wrongly shaped tensors silently. The strict loader from plan 001 must stay on.
- Without temperature-0 parity, the performance PRs can change the audio. Gate each one.
