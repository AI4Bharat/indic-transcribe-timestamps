"""Speed of the onnx2torch encoder+CTC decoder with torch.compile (dynamic shapes), per precision."""
import sys, time
import numpy as np, torch
from indic_ts.audio import load_audio
from indic_ts.ctc_model import IndicConformerCTC

dev = torch.device("cuda")

# onnx2torch's Reshape builds torch.Size from a tensor, which dynamo cannot trace; patch at runtime
# (installed package untouched) to go through a Python list, and let dynamo capture scalar values.
import onnx2torch.node_converters.reshape as _r
def _do_reshape(input_tensor, shape):
    s = [int(d) for d in shape.tolist()]
    return torch.reshape(input_tensor, [input_tensor.shape[i] if d == 0 else d for i, d in enumerate(s)])
_r.OnnxReshape._do_reshape = staticmethod(_do_reshape)
import torch._dynamo
torch._dynamo.config.capture_scalar_outputs = True
torch._dynamo.config.capture_dynamic_output_shape_ops = True
ctc = IndicConformerCTC(device="cuda", backend="onnx", warmup=False)
wav = load_audio("data/samples/hi_ivr_long.wav")
rng = np.random.default_rng(7)
lens = rng.uniform(22, 29, 12)
feats = []
for s in list(lens) + [5.0, 12.0, 29.9]:
    w = torch.as_tensor(wav[: int(s * 16000)]).reshape(1, -1).to(dev)
    feats.append(ctc.preprocessor(input_signal=w, length=torch.tensor([w.shape[-1]], device=dev)))

mode = sys.argv[1] if len(sys.argv) > 1 else "fp32"
enc = torch.load("out/torch_encoder/encoder.pt", weights_only=False).to(dev).eval()
dec = torch.load("out/torch_encoder/ctc_decoder.pt", weights_only=False).to(dev).eval()
class M(torch.nn.Module):
    def __init__(s): super().__init__(); s.enc, s.dec = enc, dec
    def forward(s, f, l):
        o, el = s.enc(f, l); return s.dec(o), el
m = M()
ctx = {"fp32": None, "autocast-bf16": torch.bfloat16, "autocast-fp16": torch.float16}[mode]
t0 = time.time()
cm = torch.compile(m, dynamic=True)
def call(f, l):
    with torch.inference_mode(), (torch.autocast("cuda", dtype=ctx) if ctx else torch.autocast("cuda", enabled=False)):
        return cm(f, l)
f, l = feats[-1]; call(f, l); torch.cuda.synchronize()
print(f"[{mode}] first compiled call {time.time()-t0:.1f}s", flush=True)
t0 = time.time(); call(*feats[-2]); call(*feats[-3]); torch.cuda.synchronize()
print(f"[{mode}] two more lengths (5 s, 12 s) {time.time()-t0:.1f}s (recompiles?)", flush=True)
new, rep = [], []
for f, l in feats[:12]:
    torch.cuda.synchronize(); t0 = time.perf_counter(); call(f, l); torch.cuda.synchronize(); new.append(time.perf_counter() - t0)
    torch.cuda.synchronize(); t0 = time.perf_counter(); call(f, l); torch.cuda.synchronize(); rep.append(time.perf_counter() - t0)
print(f"[{mode}] compiled: new length median {np.median(new)*1e3:.1f} ms (max {max(new)*1e3:.0f}), seen {np.median(rep)*1e3:.1f} ms")
# equality vs uncompiled same precision
with torch.inference_mode(), (torch.autocast("cuda", dtype=ctx) if ctx else torch.autocast("cuda", enabled=False)):
    a = m(*feats[0])[0].float(); b = cm(*feats[0])[0].float()
print(f"[{mode}] compiled vs eager max|diff| {float((a-b).abs().max()):.3e}")
