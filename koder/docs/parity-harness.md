# Parity harness (rebuild notes)

The harness lived outside the repo at `../parity/` (914 MB venv plus scripts). It was written for issue 002 and may be deleted. Rebuild with the steps below; copies of the scripts are in `parity-scripts/` (they assume the `../parity/` layout).

```

upstream-41cbc84-venv/  torch + upstream pocket-tts installed from git at 41cbc84 (the port's reference).
                        Not PyPI pocket-tts 3.3.0: that tag is older and ships older non-English models.
                        Moved from a session scratchpad, so its bin/pip shebang is stale: use
                        upstream-41cbc84-venv/bin/python -m pip ...
parity-scripts/gen.py          one clip: gen.py torch|mlx LANGUAGE VOICE TEMP OUT.wav "TEXT"
parity-scripts/compare.py      compare.py REF.wav TEST.wav   (length, corr, SNR, peak, active RMS)
                        compare.py --levels A.wav B.wav ...
parity-scripts/sweep.py        voices x seeds for german/dutch/french; writes ./sweep/ in the current directory
parity-scripts/longrun.py      long paragraphs, plain vs normalized, limiter stats; writes ../samples/issue002/long_*
parity-scripts/cache_prune.py  dry-run list of pocket-tts HF cache files the port at HEAD never loads (--delete removes them)
parity-scripts/header_gate.py  every config: bundle header (names, shapes) from the ungated repo vs the model built
                        from its YAML, through assign_bundle_weights, plus one generation step. Downloads
                        only headers. Run from the repo: .venv/bin/python koder/docs/parity-scripts/header_gate.py [--gated] [STEM ...]
parity-scripts/needed.txt      hf paths referenced by pocket_tts_mlx/config/*.yaml when it was written; regenerate before pruning

Parity check (run from this folder, sandbox off for MLX):
  R=../Untitled
  upstream-41cbc84-venv/bin/python parity-scripts/gen.py torch german juergen 0 /tmp/de_t.wav "Guten Morgen."
  $R/.venv/bin/python parity-scripts/gen.py mlx german juergen 0 /tmp/de_m.wav "Guten Morgen."
  $R/.venv/bin/python parity-scripts/compare.py /tmp/de_t.wav /tmp/de_m.wav

Rebuild the venv if it breaks:
  /opt/homebrew/bin/python3.12 -m venv upstream-41cbc84-venv
  upstream-41cbc84-venv/bin/python -m pip install soundfile "git+https://github.com/kyutai-labs/pocket-tts@41cbc84af539ea78a804ffca5f9c6edc1a22ce44"


```

## Plan 003 (upstream a228e82)

Run upstream from source through the existing venv instead of a second venv:
`../parity/upstream-a228e82-src/` is a sparse checkout of `pocket_tts/`, `tests/` and `pyproject.toml` at `a228e82`. Put it on `PYTHONPATH` with `upstream-41cbc84-venv/bin/python`, and check `pocket_tts.__file__` first.

- `parity-scripts/fetch_a228e82.py` downloads the no-cloning weights, tokenizers, and `alba` states for the new English configs.
- `parity-scripts/parity_a228e82.sh OUTDIR` runs seven temperature-0 cases (torch vs MLX) and prints `compare.py` results.
- `parity-scripts/bench.py REPO LABEL OUT.json [models...]` times warm generation (one warm-up, median of five) for `english`, 7m and 2m by default. Point `REPO` at a `git archive` copy of another commit for an A/B; interleave runs, since single runs vary by up to 15%.
