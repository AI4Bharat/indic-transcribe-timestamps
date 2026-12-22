"""Total GPU memory of one process running the pipeline (ITC + aligner) on a file, as nvidia-smi sees it
(includes onnxruntime's arena and the CUDA context). Usage: prof_process_memory.py nemo|onnx audio lang"""
import os, subprocess, sys
import torch
from indic_ts.pipeline import Pipeline

backend, path, lang = sys.argv[1:4]
pipe = Pipeline(aligner_backend=backend)
pipe.run(path, lang); pipe.run(path, lang)
torch.cuda.synchronize()
out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                     capture_output=True, text=True).stdout
mine = [l for l in out.splitlines() if l.split(",")[0].strip() == str(os.getpid())]
print(f"{backend}: process GPU memory {int(mine[0].split(',')[1]) / 1024:.1f} GiB "
      f"(torch peak allocated {torch.cuda.max_memory_allocated() / 2**30:.1f}, reserved {torch.cuda.memory_reserved() / 2**30:.1f})")
