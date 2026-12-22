"""Extract sample clips from IndicVoices-R test parquet shards into data/samples/.

Writes 16 kHz mono wav files plus a JSON sidecar with the reference transcript.
Also builds one long single-speaker Hindi file (utterances joined by silence) with a
manifest of where each utterance starts — useful for M3 and the splice test.

Usage: .venv/bin/python scripts/extract_ivr_samples.py [lang code ...]
(default: every language whose test shard is in data/raw/indicvoices_r/; languages
that already have clips in data/samples/ are skipped unless named explicitly)
"""

from __future__ import annotations

import glob
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

RAW = Path("data/raw/indicvoices_r")
OUT = Path("data/samples")
SR = 16000
LANGS = {
    "Assamese": "as", "Bengali": "bn", "Bodo": "brx", "Dogri": "doi", "Gujarati": "gu",
    "Hindi": "hi", "Kannada": "kn", "Kashmiri": "ks", "Konkani": "kok", "Maithili": "mai",
    "Malayalam": "ml", "Manipuri": "mni", "Marathi": "mr", "Nepali": "ne", "Odia": "or",
    "Punjabi": "pa", "Sanskrit": "sa", "Santali": "sat", "Sindhi": "sd", "Tamil": "ta",
    "Telugu": "te", "Urdu": "ur",
}
N_SHORT = 5  # clips per language
MAX_SHORT_DUR = 15.0
LONG_GAP_S = 0.8
META_COLS = ["text", "verbatim", "normalized", "speaker_id", "duration", "snr", "task_name", "gender"]


def load_rows(lang_dir: str, with_audio: bool) -> list[dict]:
    cols = META_COLS + (["audio"] if with_audio else [])
    rows = []
    for f in sorted(glob.glob(str(RAW / lang_dir / "test-*.parquet"))):
        rows += pq.read_table(f, columns=cols).to_pylist()
    return rows


def decode(audio: dict) -> np.ndarray:
    wav, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr != SR:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
    return wav.astype(np.float32)


def meta(r: dict) -> dict:
    return {k: r[k] for k in META_COLS}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    wanted = set(sys.argv[1:])
    for lang_dir, code in LANGS.items():
        if wanted and code not in wanted:
            continue
        if not glob.glob(str(RAW / lang_dir / "test-*.parquet")):
            print(f"{code}: no test shard in {RAW / lang_dir}, skipped")
            continue
        if not wanted and (OUT / f"{code}_ivr_00.wav").exists():
            print(f"{code}: already extracted, skipped")
            continue
        rows = load_rows(lang_dir, with_audio=True)
        # clean, short, distinct speakers, highest SNR first
        cand = sorted(
            (r for r in rows if 4.0 <= r["duration"] <= MAX_SHORT_DUR),
            key=lambda r: -(r["snr"] or 0),
        )
        seen, picked = set(), []
        for r in cand:
            if r["speaker_id"] in seen:
                continue
            seen.add(r["speaker_id"])
            picked.append(r)
            if len(picked) == N_SHORT:
                break
        for i, r in enumerate(picked):
            stem = OUT / f"{code}_ivr_{i:02d}"
            sf.write(f"{stem}.wav", decode(r["audio"]), SR)
            Path(f"{stem}.json").write_text(
                json.dumps({"lang": code, "source": "ai4bharat/indicvoices_r test", **meta(r)},
                           ensure_ascii=False, indent=2))
        print(f"{code}: wrote {len(picked)} short clips")

        if code == "hi":
            by_spk = defaultdict(list)
            for r in rows:
                by_spk[r["speaker_id"]].append(r)
            spk, utts = max(by_spk.items(), key=lambda kv: sum(r["duration"] for r in kv[1]))
            gap = np.zeros(int(LONG_GAP_S * SR), dtype=np.float32)
            pieces, manifest, t = [], [], 0.0
            for j, r in enumerate(utts):
                if j:
                    pieces.append(gap)
                    t += LONG_GAP_S
                w = decode(r["audio"])
                manifest.append({"start": round(t, 4), "end": round(t + len(w) / SR, 4), **meta(r)})
                pieces.append(w)
                t += len(w) / SR
            sf.write(OUT / "hi_ivr_long.wav", np.concatenate(pieces), SR)
            (OUT / "hi_ivr_long.json").write_text(json.dumps(
                {"lang": "hi", "speaker_id": spk, "gap_s": LONG_GAP_S, "duration": round(t, 3),
                 "utterances": manifest}, ensure_ascii=False, indent=2))
            print(f"hi: long file {t / 60:.2f} min, {len(utts)} utterances, speaker {spk}")


if __name__ == "__main__":
    main()
