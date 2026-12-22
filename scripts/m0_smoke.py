"""M0: load both models, transcribe sample clips with each, report versions/memory/time.

Usage: CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/m0_smoke.py data/samples/hi_ivr_0*.wav
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import soundfile as sf
import torch

from indic_ts import models_dir

MODELS_DIR = models_dir()
ITC_DIR = MODELS_DIR / "indic-transcribe-core"
ICONF_DIR = MODELS_DIR / "indic-conformer-600m-multilingual"


def gpu_mem_mib() -> int:
    """GPU memory used by this process (torch + onnxruntime), from nvidia-smi."""
    out = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        capture_output=True, text=True).stdout
    return sum(int(m) for p, m in (l.split(", ") for l in out.strip().splitlines() if l)
               if int(p) == os.getpid())


def main(paths: list[str]) -> None:
    import onnxruntime, transformers, torchaudio
    print(f"torch {torch.__version__} | torchaudio {torchaudio.__version__} | "
          f"transformers {transformers.__version__} | onnxruntime {onnxruntime.__version__}")
    print("device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")

    # --- Indic-Transcribe-Core ---
    sys.path.insert(0, str(ITC_DIR))
    from indic_transcribe import IndicTranscribe
    t0 = time.time()
    asr = IndicTranscribe.from_pretrained(str(ITC_DIR))
    print(f"\nITC loaded in {time.time() - t0:.1f}s; GPU mem {gpu_mem_mib()} MiB")

    # --- IndicConformer (construct directly: its from_pretrained wants a Hub id) ---
    sys.path.insert(0, str(ICONF_DIR))
    import onnxruntime as ort
    ort.preload_dlls()  # make pip-installed CUDA/cuDNN libs visible to onnxruntime
    from model_onnx import IndicASRConfig, IndicASRModel
    t0 = time.time()
    iconf = IndicASRModel(IndicASRConfig(ts_folder=str(ICONF_DIR), FRAME_DURATION_MS=0.08))
    print(f"IndicConformer loaded in {time.time() - t0:.1f}s; GPU mem (both) {gpu_mem_mib()} MiB")

    for p in paths:
        ref = json.loads(Path(p).with_suffix(".json").read_text())
        lang = ref["lang"]
        wav, sr = sf.read(p, dtype="float32")
        assert sr == 16000
        dur = len(wav) / sr
        asr.transcribe(wav, lang=lang)  # warm-up on first clip is fine either way
        torch.cuda.synchronize(); t0 = time.time()
        itc = asr.transcribe(wav, lang=lang)
        torch.cuda.synchronize(); t_itc = time.time() - t0
        t0 = time.time()
        ic = iconf(torch.from_numpy(wav)[None], lang, "ctc")
        t_ic = time.time() - t0
        print(f"\n== {Path(p).name} ({dur:.1f}s, {lang})")
        print(f"  REF : {ref['text']}")
        print(f"  ITC : {itc}   [{t_itc:.2f}s]")
        print(f"  ICTC: {ic}   [{t_ic:.2f}s]")
    print(f"\npeak torch alloc {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB; "
          f"process GPU mem {gpu_mem_mib()} MiB")


if __name__ == "__main__":
    main(sys.argv[1:])
