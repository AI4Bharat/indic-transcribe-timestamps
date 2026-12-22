"""Compare onnxruntime CUDA provider options for IndicConformer's encoder: speed and output equality."""
import time, sys
import numpy as np, torch, onnxruntime as ort
from indic_ts.audio import load_audio
from indic_ts.ctc_model import IndicConformerCTC

ort.set_default_logger_severity(3); ort.preload_dlls()
wav = load_audio("data/samples/hi_ivr_long.wav")
ctc = IndicConformerCTC(device="cuda", backend="onnx")
assets = ctc.model_dir / "assets"
lens = [26.4, 25.8, 24.6, 24.9, 23.9]  # distinct lengths, as in real chunks
feats = []
for s in lens:
    w = torch.as_tensor(wav[: int(s * 16000)]).reshape(1, -1).cuda()
    f, l = ctc.preprocessor(input_signal=w, length=torch.tensor([w.shape[-1]], device="cuda"))
    feats.append((f.cpu().numpy(), l.cpu().numpy()))

def make(opts):
    so = ort.SessionOptions(); so.log_severity_level = 3; so.intra_op_num_threads = 8
    return ort.InferenceSession(str(assets / "encoder.onnx"), so,
                                providers=[("CUDAExecutionProvider", {"device_id": 0, **opts}), "CPUExecutionProvider"])

configs = {
    "DEFAULT (current)": {"cudnn_conv_algo_search": "DEFAULT"},
    "HEURISTIC": {"cudnn_conv_algo_search": "HEURISTIC"},
    "EXHAUSTIVE": {"cudnn_conv_algo_search": "EXHAUSTIVE"},
    "DEFAULT+pad_nc1d": {"cudnn_conv_algo_search": "DEFAULT", "cudnn_conv1d_pad_to_nc1d": "1"},
    "HEURISTIC+pad_nc1d": {"cudnn_conv_algo_search": "HEURISTIC", "cudnn_conv1d_pad_to_nc1d": "1"},
    "HEURISTIC+nhwc": {"cudnn_conv_algo_search": "HEURISTIC", "prefer_nhwc": "1"},
    "EXHAUSTIVE+pad_nc1d": {"cudnn_conv_algo_search": "EXHAUSTIVE", "cudnn_conv1d_pad_to_nc1d": "1"},
}
ref = None
for name, opts in configs.items():
    try:
        s = make(opts)
    except Exception as e:
        print(f"{name}: failed: {e}"); continue
    first, again, outs = [], [], []
    for f, l in feats:
        t0 = time.perf_counter(); o = s.run(["outputs"], {"audio_signal": f, "length": l})[0]; first.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); s.run(["outputs"], {"audio_signal": f, "length": l}); again.append(time.perf_counter() - t0)
        outs.append(o)
    if ref is None: ref = outs
    diff = max(float(np.abs(a - b).max()) for a, b in zip(outs, ref))
    print(f"{name:22s} new length: {np.mean(first[1:])*1e3:7.1f} ms   repeat: {np.mean(again)*1e3:6.1f} ms   max|diff| vs current: {diff:.2e}")
    del s
