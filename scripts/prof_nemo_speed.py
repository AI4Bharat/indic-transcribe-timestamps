"""One variant per process: speed (12 unseen lengths of 22-29 s, then repeats) and peak GPU memory
of the NeMo encoder + CTC head, via eval_torch_precision.NemoCTC.
Usage: prof_nemo_speed.py fp32|bf16|fp16 [compile]"""
import sys, time
sys.path.insert(0, "scripts")
import numpy as np, torch
torch.cuda.reset_peak_memory_stats()
from eval_torch_precision import NemoCTC, speed
from indic_ts.audio import load_audio

dt, comp = sys.argv[1], "compile" in sys.argv[2:]
t0 = time.time()
ctc = NemoCTC(dt, compile=comp)
load_s = time.time() - t0
wav = load_audio("data/samples/hi_ivr_long.wav")
if comp:  # extra lengths so compilation of dynamic shapes is done before timing
    for s in (5.0, 12.0, 29.9):
        ctc.log_probs(wav[: int(s * 16000)], "hi")
new, rep = speed(ctc, wav)
print(f"nemo-{dt}{'-compile' if comp else ''}: load+warmup {load_s:.1f}s | new length {new:.1f} ms | seen {rep:.1f} ms | "
      f"peak torch mem {torch.cuda.max_memory_allocated()/2**30:.2f} GiB (weights {sum(p.numel()*p.element_size() for p in ctc.n_enc.parameters())/2**30:.2f} GiB)")
