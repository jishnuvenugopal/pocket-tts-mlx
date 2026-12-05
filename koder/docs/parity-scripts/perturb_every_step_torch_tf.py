import sys, torch, soundfile as sf
from pocket_tts import TTSModel
from pocket_tts.models import flow_lm as F
lang, text, out, eps, tf = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5] == "1"
n = [0]
orig = F.FlowLMModel.forward
def wrapped(self, *a, **k):
    out_ = orig(self, *a, **k)
    if eps:
        lat = out_[0]
        lat = lat + eps * lat.abs().max() * torch.randn(lat.shape, generator=torch.Generator().manual_seed(1 + n[0]))
        out_ = (lat,) + tuple(out_[1:])
    n[0] += 1
    return out_
F.FlowLMModel.forward = wrapped
m = TTSModel.load_model(language=lang, temp=0)
st = m.get_state_for_audio_prompt("alba")
sf.write(out, m.generate_audio(st, text, teacher_force_previous_chunk=tf).reshape(-1).numpy(), 24000)
