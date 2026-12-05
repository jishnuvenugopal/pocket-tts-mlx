"""Fetch the no-voice-cloning files plan 003 needs (upstream a228e82 configs)."""
import re, sys
from pathlib import Path
from huggingface_hub import hf_hub_download
cfg = Path(__file__).parent / "upstream-a228e82-src/pocket_tts/config"
names = ["english", "english_2026-09_2", "english_2026-10", "english_2026-10_wer_rl"] + [
    f"english_{s}{r}_2026-10" for s in ("18m", "7m", "2m") for r in ("", "_refl")]
paths = set()
for n in names:
    for m in re.finditer(r"hf://(kyutai/pocket-tts-without-voice-cloning)/(\S+?)@(\w+)", (cfg / f"{n}.yaml").read_text()):
        paths.add(m.groups())
    paths.add(("kyutai/pocket-tts-without-voice-cloning", f"languages/{n}/embeddings/alba.safetensors",
               "0fc18535ef60b43603130f82832a2b6dbbe6b04b"))
for repo, path, rev in sorted(paths):
    try:
        p = hf_hub_download(repo, path, revision=rev)
        print("ok ", Path(p).stat().st_size // 1_000_000, "MB", path, rev[:7], flush=True)
    except Exception as e:
        print("ERR", path, rev[:7], type(e).__name__, str(e)[:120], flush=True)
