"""Vendored ConformerEncoder (indic_ts.vendor.nemo_conformer) vs NeMo 3.1's own, on real audio.
Run in the NeMo venv: ../venvs/nemo/bin/python scripts/check_vendored_encoder.py"""
import io, tarfile, time
import numpy as np, torch
from omegaconf import OmegaConf
from nemo.collections.asr.modules import ConformerEncoder as NemoEncoder
from indic_ts import models_dir
from indic_ts.audio import load_audio
from indic_ts.ctc_model import IndicConformerCTC
from indic_ts.vendor.nemo_conformer import load_from_nemo

path = models_dir() / "indic-conformer-600m-nemo/indicconformer_stt_multi_hybrid_rnnt_600m.nemo"
dev = torch.device("cuda")
t0 = time.time(); v_enc, v_head, cfg = load_from_nemo(path, dev); print(f"vendored load {time.time()-t0:.1f}s")
tar = tarfile.open(path)
sd = torch.load(io.BytesIO(tar.extractfile("./model_weights.ckpt").read()), map_location="cpu", weights_only=True)
ecfg = {k: v for k, v in cfg["encoder"].items() if k != "_target_"}
nemo = {}
for triton in (False, True):
    e = NemoEncoder(**ecfg, use_triton=triton)
    e.load_state_dict({k[8:]: v for k, v in sd.items() if k.startswith("encoder.")}, strict=True)
    nemo[triton] = e.to(dev).eval()

ctc = IndicConformerCTC(device="cuda", backend="onnx", warmup=False)
wav = load_audio("data/samples/hi_ivr_long.wav")
for dt in (torch.float32, torch.float16):
    for m in (v_enc, v_head, *nemo.values()):
        m.to(dt)
    for s in (4.3, 12.7, 25.6, 29.4):
        w = torch.as_tensor(wav[16000: 16000 + int(s * 16000)]).reshape(1, -1).to(dev)
        with torch.inference_mode():
            f, l = ctc.preprocessor(input_signal=w, length=torch.tensor([w.shape[-1]], device=dev))
            f = f.to(dt)
            ov, lv = v_enc(f, l)
            res = []
            for triton, e in nemo.items():
                on, ln = e(audio_signal=f, length=l)
                assert torch.equal(lv, ln), (lv, ln)
                d = (ov.float() - on.float()).abs().max().item()
                hv, hn = v_head(ov).float(), v_head(on).float()
                agree = (hv.argmax(1) == hn.argmax(1)).float().mean().item()
                res.append(f"vs NeMo triton={triton}: enc max|diff| {d:.2e}, ctc argmax agree {agree*100:.2f}%")
        print(f"{str(dt)[6:]:8s} {s:5.1f}s T={int(lv[0])}: " + " | ".join(res))
