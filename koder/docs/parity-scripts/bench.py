"""Warm generation benchmark for the MLX port.
Usage: bench.py REPO LABEL OUT.json [models...]  (sandbox off; HF_HUB_OFFLINE=1 is fine)
Temperature 0, voice alba, one warm-up run then 5 timed runs per model; median time and RTF."""
import json, statistics, sys, time
sys.path.insert(0, sys.argv[1])
import numpy as np, mlx.core as mx
from pocket_tts_mlx import TTSModel
label, out = sys.argv[2], sys.argv[3]
models = sys.argv[4:] or ["english", "english_7m_2026-10", "english_2m_2026-10"]
TEXT = "The quick brown fox jumps over the lazy dog. It was a calm and quiet morning by the sea."
res = {}
for lang in models:
    m = TTSModel.load_model(language=lang, temp=0)
    st = m.get_state_for_audio_prompt("alba")
    np.array(m.generate_audio(st, TEXT))  # warm-up
    times, dur = [], None
    for _ in range(5):
        t = time.perf_counter(); a = np.array(m.generate_audio(st, TEXT)); times.append(time.perf_counter() - t)
        dur = a.shape[0] / 24000
    med = statistics.median(times)
    res[lang] = {"median_s": med, "audio_s": dur, "rtf": dur / med, "times": times}
    print(f"{label:10s} {lang:22s} median {med*1000:7.1f} ms  audio {dur:.2f}s  {dur/med:5.2f}x real time", flush=True)
json.dump(res, open(out, "w"), indent=1)
