"""(1) Does zero-padding the waveform (passing the true length) leave valid encoder frames unchanged?
(2) Does disabling the TorchScript profiling executor remove preprocessor spikes?"""
import time
import numpy as np, torch, onnxruntime as ort
from indic_ts.audio import load_audio
from indic_ts.ctc_model import IndicConformerCTC

wav = load_audio("data/samples/hi_ivr_long.wav")
ctc = IndicConformerCTC(device="cuda", backend="onnx")
so = ort.SessionOptions(); so.log_severity_level = 3
enc = ort.InferenceSession(str(ctc.model_dir / "assets/encoder.onnx"), so,
        providers=[("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}), "CPUExecutionProvider"])
FIX = int(31.0 * 16000)

def run(x, pad_to=None):
    n = len(x)
    if pad_to: x = np.pad(x, (0, pad_to - n))
    w = torch.as_tensor(x).reshape(1, -1).cuda()
    f, l = ctc.preprocessor(input_signal=w, length=torch.tensor([n], device="cuda"))
    o, el = enc.run(["outputs", "encoded_lengths"], {"audio_signal": f.cpu().numpy(), "length": l.cpu().numpy()})
    T = int(el[0])
    lp = ctc.onnx_ctc_decoder.run(["logprobs"], {"encoder_output": o})[0][0, :T]
    lp = torch.from_numpy(lp[:, ctc.mask_index["hi"]]).log_softmax(-1).numpy()
    return o[0, :, :T], lp

print("-- padding to 31 s vs unpadded --")
for s in [5.3, 12.7, 24.6, 26.4]:
    x = wav[16000: 16000 + int(s * 16000)]
    o1, lp1 = run(x); o2, lp2 = run(x, FIX)
    agree = (lp1.argmax(-1) == lp2.argmax(-1)).mean()
    print(f"{s:5.1f}s: T {o1.shape[1]} vs {o2.shape[1]} | enc max|diff| {np.abs(o1-o2).max():.2e} | "
          f"logprob max|diff| {np.abs(lp1-lp2).max():.3f} | argmax agreement {agree:.4f}")

print("-- padded calls timing (one fixed shape) --")
ts = []
for s in [26.4, 25.8, 24.6, 24.9, 23.9, 17.7, 8.3]:
    x = wav[: int(s * 16000)]; torch.cuda.synchronize(); t0 = time.perf_counter(); run(x, FIX); ts.append((time.perf_counter() - t0) * 1e3)
print("ms per call:", [round(t, 1) for t in ts])

print("-- preprocessor timing, default vs profiling executor off --")
for label in ["default", "profiling off"]:
    if label == "profiling off":
        torch._C._jit_set_profiling_executor(False)
        ctc.preprocessor = torch.jit.load(str(ctc.model_dir / "assets/preprocessor.ts"), map_location="cuda")
    ts = []
    for s in [26.4, 25.8, 24.6, 24.9, 23.9, 26.4, 25.8, 24.6, 17.7, 8.3, 26.4]:
        w = torch.as_tensor(wav[: int(s * 16000)]).reshape(1, -1).cuda(); torch.cuda.synchronize()
        t0 = time.perf_counter(); ctc.preprocessor(input_signal=w, length=torch.tensor([w.shape[-1]], device="cuda")); torch.cuda.synchronize()
        ts.append(round((time.perf_counter() - t0) * 1e3, 1))
    print(label, ts)
