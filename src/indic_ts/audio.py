"""Audio loading: any of wav/flac/mp3/... -> 16 kHz mono float32 numpy."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import torch

SR = 16000


def load_audio(path: str | Path, sr: int = SR) -> np.ndarray:
    """Decode, downmix to mono and resample with torchaudio (the same resampler
    Indic-Transcribe-Core uses). Falls back to ffmpeg for formats libsndfile can't read."""
    import soundfile as sf

    try:
        data, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
        wav = data.mean(axis=1)
    except (sf.LibsndfileError, RuntimeError):
        return _ffmpeg_decode(path, sr)
    if file_sr != sr:
        import torchaudio

        wav = torchaudio.functional.resample(torch.from_numpy(wav), file_sr, sr).numpy()
    return np.ascontiguousarray(wav, dtype=np.float32)


class AudioDecodeError(RuntimeError):
    pass


def _ffmpeg_decode(path: str | Path, sr: int) -> np.ndarray:
    try:
        res = subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path),
             "-f", "f32le", "-ac", "1", "-ar", str(sr), "-"],
            capture_output=True)
    except FileNotFoundError:
        raise AudioDecodeError(f"cannot decode {path}: libsndfile can't read it and ffmpeg is not installed") from None
    if res.returncode != 0:
        msg = res.stderr.decode(errors="replace").strip().splitlines()
        raise AudioDecodeError(f"cannot decode {path}: {msg[-1] if msg else f'ffmpeg exit {res.returncode}'}")
    return np.frombuffer(res.stdout, dtype=np.float32).copy()
