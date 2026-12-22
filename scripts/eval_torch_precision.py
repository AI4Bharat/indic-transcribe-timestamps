"""IndicConformer aligner in PyTorch (onnx2torch conversion, out/torch_encoder/) at several
precisions vs the current onnxruntime fp32 path: encoder speed, and word-time / greedy-text accuracy.

Reference = onnxruntime fp32 (HEURISTIC), the path all validation so far used. No hand labels exist,
so 'accuracy' means agreement with the reference, plus greedy CTC CER against IndicVoices-R text.
Pieces: the 110 M4 clips (22 languages) and the 13 chunks of the 5-min Hindi file, ITC text from out/.
Usage: scripts/eval_torch_precision.py [variant ...]   (default: all)
"""
import glob, json, re, sys, time, unicodedata
from contextlib import nullcontext
from pathlib import Path
import numpy as np, torch
from indic_ts.audio import load_audio
from indic_ts.ctc_model import CTCOutput, IndicConformerCTC
from indic_ts.pipeline import align_chunk

SR = 16000
dev = torch.device("cuda")


class TorchCTC(IndicConformerCTC):
    """Same as IndicConformerCTC, but encoder + CTC decoder run as torch modules."""
    def __init__(self, mode: str):
        super().__init__(device="cuda", backend="onnx", warmup=False)
        self.mode = mode  # fp32 | autocast-bf16 | bf16 | autocast-fp16
        self.t_enc = torch.load("out/torch_encoder/encoder.pt", weights_only=False).to(dev).eval()
        self.t_dec = torch.load("out/torch_encoder/ctc_decoder.pt", weights_only=False).to(dev).eval()
        if mode == "bf16":
            self.t_enc, self.t_dec = self.t_enc.to(torch.bfloat16), self.t_dec.to(torch.bfloat16)
        self.warmup()

    def _ctx(self):
        if self.mode.startswith("autocast"):
            return torch.autocast("cuda", dtype=torch.bfloat16 if "bf16" in self.mode else torch.float16)
        return nullcontext()

    @torch.inference_mode()
    def _run(self, wav):
        w = torch.as_tensor(wav, dtype=torch.float32).reshape(1, -1).to(dev)
        f, l = self.preprocessor(input_signal=w, length=torch.tensor([w.shape[-1]], device=dev))
        if self.mode == "bf16":
            f = f.to(torch.bfloat16)
        with self._ctx():
            o, el = self.t_enc(f, l)
            lp = self.t_dec(o)
        T = int(el[0])
        return lp[0, :T].float(), T

    def encode(self, wav):  # used by warmup()
        lp, T = self._run(wav)
        return lp, T

    def warmup(self, n=4):
        rng = np.random.default_rng(0)
        for k in range(n):
            self._run((rng.standard_normal(16000 * (3 + 7 * k)) * 0.01).astype(np.float32))
        torch.cuda.synchronize()

    def log_probs(self, wav, lang, dither=None):
        full, T = self._run(wav)
        idx = torch.as_tensor(self.mask_index[lang], device=dev)
        lp = full[:, idx].log_softmax(-1).cpu().numpy()
        return CTCOutput(lp.astype(np.float32), 0.08, self.blank, lang)


NEMO_CKPT = "indic-conformer-600m-nemo/indicconformer_stt_multi_hybrid_rnnt_600m.nemo"


class NemoCTC(IndicConformerCTC):
    """AI4Bharat's .nemo checkpoint of the same model: stock NeMo ConformerEncoder + the CTC head
    (a 1x1 Conv1d to 5633 classes), in native PyTorch. Same TorchScript preprocessor, vocab and
    language masks as the ONNX path, so only the encoder/decoder implementation differs.
    ``dtype``: fp32 | bf16 | fp16 (whole model cast) ; ``compile``: torch.compile(dynamic=True)."""
    def __init__(self, dtype="fp32", compile=False):
        import io, tarfile
        from omegaconf import OmegaConf
        from nemo.collections.asr.modules import ConformerEncoder
        from indic_ts import models_dir
        super().__init__(device="cuda", backend="onnx", warmup=False)
        tar = tarfile.open(models_dir() / NEMO_CKPT)
        cfg = OmegaConf.create(tar.extractfile("./model_config.yaml").read().decode())
        sd = torch.load(io.BytesIO(tar.extractfile("./model_weights.ckpt").read()), map_location="cpu", weights_only=True)
        ecfg = OmegaConf.to_container(cfg.encoder); ecfg.pop("_target_")
        enc = ConformerEncoder(**ecfg)
        enc.load_state_dict({k[8:]: v for k, v in sd.items() if k.startswith("encoder.")}, strict=True)
        dec = torch.nn.Conv1d(1024, 5633, 1)
        dec.load_state_dict({k.split("decoder_layers.0.")[1]: v for k, v in sd.items() if k.startswith("ctc_decoder.")})
        self.dt = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[dtype]
        self.n_enc, self.n_dec = enc.to(dev, self.dt).eval(), dec.to(dev, self.dt).eval()
        self.fwd = torch.compile(self._fwd, dynamic=True) if compile else self._fwd
        self.warmup()

    def _fwd(self, f, l):
        o, el = self.n_enc(audio_signal=f, length=l)
        return self.n_dec(o).transpose(1, 2), el

    @torch.inference_mode()
    def _run(self, wav):
        w = torch.as_tensor(wav, dtype=torch.float32).reshape(1, -1).to(dev)
        f, l = self.preprocessor(input_signal=w, length=torch.tensor([w.shape[-1]], device=dev))
        lp, el = self.fwd(f.to(self.dt), l)
        T = int(el[0])
        return lp[0, :T].float(), T

    encode = TorchCTC.encode
    warmup = TorchCTC.warmup
    log_probs = TorchCTC.log_probs


def make(variant):
    if variant == "ort-fp32":
        return IndicConformerCTC(device="cuda", backend="onnx")
    if variant.startswith("indicts-"):  # the library's own backend: vendored NeMo encoder
        return IndicConformerCTC(device="cuda", backend="nemo", dtype=variant.split("-")[1])
    if variant.startswith("nemo-"):
        parts = variant.split("-")[1:]  # nemo-fp16[-compile]
        return NemoCTC(parts[0], compile="compile" in parts)
    return TorchCTC(variant.removeprefix("torch-"))


def jobs():
    out = []
    for f in sorted(glob.glob("out/m4/*.json")):
        for c in json.load(open(f)):
            if c.get("aligner_lang") and c.get("asr"):
                stem = Path(c["clip"]).stem
                out.append((stem, load_audio(f"data/samples/{stem}.wav"), c["asr"], c["aligner_lang"], 0.0, None,
                            c.get("reference") or ""))
    long = load_audio("data/samples/hi_ivr_long.wav")
    d = json.load(open("out/m3/hi_ivr_long.json"))
    ws = [w for s in d["segments"] for w in s["words"]]
    for k, c in enumerate(d["chunks"]):
        a, b = int(c["start"] * SR), int(c["end"] * SR)
        pa, pb = max(0, a - 3200), min(len(long), b + 3200)
        text = " ".join(w["word"] for w in ws if c["start"] <= (w["start"] + w["end"]) / 2 <= c["end"])
        out.append((f"hi_long_chunk{k:02d}", long[pa:pb], text, "hi", pa / SR, (a / SR, b / SR), None))
    return out


def cer(hyp, ref):
    norm = lambda s: re.sub(r"\s+", "", "".join(ch for ch in unicodedata.normalize("NFC", s)
                                                 if unicodedata.category(ch)[0] in "LM" or ch.isspace()))
    h, r = norm(hyp), norm(ref)
    prev = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, hc in enumerate(h, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc))
        prev = cur
    return prev[-1], len(r)


def speed(ctc, wav):
    """Encoder+decoder (log_probs) time on 12 never-seen lengths of 22-29 s, then the same again."""
    rng = np.random.default_rng(7)
    lens = rng.uniform(22, 29, 12)
    new, rep = [], []
    for s in lens:
        x = wav[: int(s * SR)]
        torch.cuda.synchronize(); t0 = time.perf_counter(); ctc.log_probs(x, "hi"); torch.cuda.synchronize()
        new.append(time.perf_counter() - t0)
        torch.cuda.synchronize(); t0 = time.perf_counter(); ctc.log_probs(x, "hi"); torch.cuda.synchronize()
        rep.append(time.perf_counter() - t0)
    return np.median(new) * 1e3, np.median(rep) * 1e3


def main():
    variants = sys.argv[1:] or ["ort-fp32", "torch-fp32", "torch-autocast-bf16", "torch-bf16", "torch-autocast-fp16"]
    if variants[0] != "ort-fp32":
        variants = ["ort-fp32"] + variants
    J = jobs()
    long = load_audio("data/samples/hi_ivr_long.wav")
    results = {}
    for v in variants:
        try:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            ctc = make(v)
            words, greedy, argmax, t_align = [], [], [], 0.0
            for name, wav, text, lang, off, bnd, ref in J:
                t0 = time.perf_counter()
                ws = align_chunk(ctc, wav, text, lang, offset=off, bounds=bnd)
                t_align += time.perf_counter() - t0
                words.append([(w.word, w.start, w.end, w.score) for w in ws])
                o = ctc.log_probs(wav, lang)
                argmax.append(o.log_probs.argmax(-1))
                greedy.append((ctc.greedy_decode(o), ref))
            sp = speed(ctc, long)
            mem = torch.cuda.max_memory_allocated() / 2**30
            results[v] = dict(words=words, greedy=greedy, argmax=argmax, t_align=t_align, speed=sp, mem=mem)
            print(f"[{v}] done: align over {len(J)} pieces {t_align:.1f}s", flush=True)
            del ctc
        except Exception as e:
            print(f"[{v}] FAILED: {type(e).__name__}: {str(e)[:300]}", flush=True)

    ref = results["ort-fp32"]
    print(f"\n{len(J)} pieces (110 clips x 22 languages + 13 long-file chunks), reference = ort-fp32\n")
    print(f"{'variant':22s} {'new len ms':>10s} {'seen ms':>8s} {'torch mem GiB':>13s} | {'words':>5s} {'same':>6s} "
          f"{'<=40ms':>7s} {'<=80ms':>7s} {'p95 ms':>7s} {'max ms':>7s} | {'conf |d| med/max':>16s} {'p<0.5':>6s} | "
          f"{'frame argmax agree':>18s} | {'greedy CER %':>12s}")
    for v, r in results.items():
        d, dc, low = [], [], 0
        for wa, wb in zip(ref["words"], r["words"]):
            assert [x[0] for x in wa] == [x[0] for x in wb]
            for x, y in zip(wa, wb):
                d.append(max(abs(x[1] - y[1]), abs(x[2] - y[2])) * 1e3)
                if x[3] is not None and y[3] is not None:
                    dc.append(abs(np.exp(x[3]) - np.exp(y[3])))
                low += y[3] is not None and np.exp(y[3]) < 0.5
        d = np.array(d)
        agree = np.mean(np.concatenate([a == b for a, b in zip(ref["argmax"], r["argmax"])]))
        e = n = 0
        for (h, rf) in r["greedy"]:
            if rf:
                x, y = cer(h, rf); e += x; n += y
        print(f"{v:22s} {r['speed'][0]:10.1f} {r['speed'][1]:8.1f} {r['mem']:13.1f} | {len(d):5d} {np.mean(d < 1e-6)*100:5.1f}% "
              f"{np.mean(d <= 40)*100:6.1f}% {np.mean(d <= 80)*100:6.1f}% {np.percentile(d, 95):7.1f} {d.max():7.1f} | "
              f"{np.median(dc):7.4f}/{np.max(dc):7.4f} {low:6d} | {agree*100:17.3f}% | {e/n*100:12.2f}")
    # worst words for the bf16 variants
    for v in [x for x in results if x != "ort-fp32" and x != "torch-fp32"]:
        worst = []
        for (name, *_), wa, wb in zip(J, ref["words"], results[v]["words"]):
            for x, y in zip(wa, wb):
                worst.append((round(max(abs(x[1] - y[1]), abs(x[2] - y[2])) * 1e3), name, x[0], round(x[1], 2), round(y[1], 2),
                              round(x[2], 2), round(y[2], 2), round(float(np.exp(x[3])), 2) if x[3] is not None else None))
        print(f"\nworst 8 words, {v} (ms, piece, word, start ref/var, end ref/var, ref conf):")
        for w in sorted(worst, reverse=True)[:8]:
            print("  ", w)


if __name__ == "__main__":
    main()
