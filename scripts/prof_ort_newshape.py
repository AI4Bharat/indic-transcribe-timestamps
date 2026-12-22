"""Cost of a never-seen input length for the encoder under various onnxruntime session settings."""
import time
import numpy as np, torch, onnxruntime as ort
from indic_ts.audio import load_audio
from indic_ts.ctc_model import IndicConformerCTC

ort.set_default_logger_severity(3)
wav = load_audio("data/samples/hi_ivr_long.wav")
ctc = IndicConformerCTC(device="cuda", backend="onnx")
rng = np.random.default_rng(1)
lens = rng.uniform(22, 29, 12)
feats = []
for s in lens:
    w = torch.as_tensor(wav[: int(s * 16000)]).reshape(1, -1).cuda()
    f, l = ctc.preprocessor(input_signal=w, length=torch.tensor([w.shape[-1]], device="cuda"))
    feats.append((f.cpu().numpy(), l.cpu().numpy()))

def make(mem_pattern=True, cuda_opts=None, graph_opt=None):
    so = ort.SessionOptions(); so.log_severity_level = 3; so.intra_op_num_threads = 8
    so.enable_mem_pattern = mem_pattern
    if graph_opt is not None: so.graph_optimization_level = graph_opt
    return ort.InferenceSession(str(ctc.model_dir / "assets/encoder.onnx"), so, providers=[
        ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC", **(cuda_opts or {})}), "CPUExecutionProvider"])

cfgs = {
    "HEURISTIC (now)": {},
    "+ mem_pattern off": dict(mem_pattern=False),
    "+ arena kSameAsRequested": dict(cuda_opts={"arena_extend_strategy": "kSameAsRequested"}),
    "+ mem_pattern off + max workspace off": dict(mem_pattern=False, cuda_opts={"cudnn_conv_use_max_workspace": "0"}),
    "+ mem_pattern off + nhwc": dict(mem_pattern=False, cuda_opts={"prefer_nhwc": "1"}),
}
ref = None
for name, kw in cfgs.items():
    s = make(**kw)
    s.run(["outputs"], {"audio_signal": feats[0][0], "length": feats[0][1]})  # warm
    new, rep, outs = [], [], []
    for f, l in feats[1:]:
        t0 = time.perf_counter(); o = s.run(["outputs"], {"audio_signal": f, "length": l})[0]; new.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); s.run(["outputs"], {"audio_signal": f, "length": l}); rep.append(time.perf_counter() - t0)
        outs.append(o)
    if ref is None: ref = outs
    diff = max(float(np.abs(a - b).max()) for a, b in zip(outs, ref))
    print(f"{name:40s} new length median {np.median(new)*1e3:6.1f} ms  repeat {np.median(rep)*1e3:5.1f} ms  max|diff| {diff:.1e}")
    del s
