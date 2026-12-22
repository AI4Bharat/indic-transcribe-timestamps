"""Convert IndicConformer's encoder.onnx and ctc_decoder.onnx to torch.fx modules with onnx2torch
(saved to out/torch_encoder/, outside $MODELS_DIR; the model files are not changed) and check
that fp32 outputs match onnxruntime."""
import time
from collections import Counter
from pathlib import Path
import numpy as np, onnx, torch
from onnx2torch import convert
from indic_ts.audio import load_audio
from indic_ts.ctc_model import IndicConformerCTC

OUT = Path("out/torch_encoder"); OUT.mkdir(parents=True, exist_ok=True)
ctc = IndicConformerCTC(device="cuda", backend="onnx")
assets = ctc.model_dir / "assets"
ops = Counter(n.op_type for n in onnx.load(str(assets / "encoder.onnx"), load_external_data=False).graph.node)
print("encoder ONNX ops:", dict(ops))
t0 = time.time()
enc = convert(str(assets / "encoder.onnx")).eval()
dec = convert(str(assets / "ctc_decoder.onnx")).eval()
print(f"converted in {time.time()-t0:.1f}s; encoder params {sum(p.numel() for p in enc.parameters())/1e6:.0f}M "
      f"+ buffers {sum(b.numel() for b in enc.buffers())/1e6:.0f}M")
torch.save(enc, OUT / "encoder.pt"); torch.save(dec, OUT / "ctc_decoder.pt")
enc, dec = enc.cuda(), dec.cuda()

wav = load_audio("data/samples/hi_ivr_long.wav")
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
for s in [4.3, 12.7, 25.6]:
    w = torch.as_tensor(wav[: int(s * 16000)]).reshape(1, -1).cuda()
    f, l = ctc.preprocessor(input_signal=w, length=torch.tensor([w.shape[-1]], device="cuda"))
    o_ort, el = ctc.onnx_encoder.run(["outputs", "encoded_lengths"], {"audio_signal": f.cpu().numpy(), "length": l.cpu().numpy()})
    with torch.inference_mode():
        o_t, el_t = enc(f, l)
        lp_t = dec(o_t)
    lp_o = ctc.onnx_ctc_decoder.run(["logprobs"], {"encoder_output": o_ort})[0]
    print(f"{s:5.1f}s: enc max|diff| {np.abs(o_t.cpu().numpy() - o_ort).max():.2e} (|x| max {np.abs(o_ort).max():.1f}) | "
          f"len {int(el_t[0])} vs {int(el[0])} | logprobs max|diff| {np.abs(lp_t.cpu().numpy() - lp_o).max():.2e}")
