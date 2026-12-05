import sys, numpy as np, torch, soundfile as sf
from pocket_tts import TTSModel
from pocket_tts.models import flow_lm as F
eps = float(sys.argv[4]); n = [0]
orig = F.FlowLMModel.forward
def wrapped(self, *a, **k):
    out = orig(self, *a, **k)
    if eps:
        lat = out[0]
        lat = lat + eps * lat.abs().max() * torch.randn(lat.shape, generator=torch.Generator().manual_seed(1 + n[0]))
        out = (lat,) + tuple(out[1:])
    n[0] += 1
    return out
F.FlowLMModel.forward = wrapped
m = TTSModel.load_model(language=sys.argv[1], temp=0)
st = m.get_state_for_audio_prompt("alba")
a = m.generate_audio(st, sys.argv[2]).reshape(-1).numpy()
sf.write(sys.argv[3], a, 24000)
