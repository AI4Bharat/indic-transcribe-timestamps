# indic-ts: word timestamps for Indic-Transcribe-Core

Adds word-level and segment-level timestamps to transcripts from
[`bodhan-ai/indic-transcribe-core`](https://huggingface.co/bodhan-ai/indic-transcribe-core),
without training or fine-tuning any model.

1. Indic-Transcribe-Core produces the text.
2. [`ai4bharat/indic-conformer-600m-multilingual`](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual)
   (its CTC head) produces frame-level log-probabilities for the same audio.
3. CTC Viterbi forced alignment of (1) against (2) gives each word's start and end time.

The output text is always exactly what Indic-Transcribe-Core produced. The aligner only
attaches times to it.

## Setup

Both model repos must be downloaded first. IndicConformer is gated: accept its terms on
Hugging Face before downloading. The aligner also uses AI4Bharat's NeMo checkpoint of the same
IndicConformer model (listed in [IndicConformerASR](https://github.com/AI4Bharat/IndicConformerASR)),
run in plain PyTorch; NeMo itself is not needed.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[dev]'

export MODELS_DIR=/path/to/models
# $MODELS_DIR/indic-transcribe-core/                     (Hugging Face: bodhan-ai/indic-transcribe-core)
# $MODELS_DIR/indic-conformer-600m-multilingual/         (Hugging Face: ai4bharat/indic-conformer-600m-multilingual)
mkdir -p $MODELS_DIR/indic-conformer-600m-nemo
curl -L -o $MODELS_DIR/indic-conformer-600m-nemo/indicconformer_stt_multi_hybrid_rnnt_600m.nemo \
  https://objectstore.e2enetworks.net/indicconformer/models/indicconformer_stt_multi_hybrid_rnnt_600m.nemo
```

Dependency versions are pinned in `pyproject.toml`. Three pins matter:
`torch==2.15.0` (2.16 removed `torch.jit.load`, which IndicConformer's preprocessor needs),
`transformers==5.5.3` (newer versions break Indic-Transcribe-Core's decoding), and
`nvidia-curand` (needed by onnxruntime's CUDA provider).

## Usage

```bash
indic-ts audio.wav --lang hi --out out/ --formats json,srt,vtt
indic-ts recordings/ --lang ta --out out/ --recursive
```

Always pass `--lang`; there is no language auto-detection. The aligner runs in fp16 by default
(`--aligner-dtype fp32` for full precision; `--aligner-backend onnx` uses the Hugging Face repo's
ONNX graphs instead of the NeMo checkpoint). Formats: `json`, `srt`, `vtt`
and `labels` (an Audacity label track, one label per word). `indic-ts --help` lists the
segment options.

### Output JSON

```json
{
  "audio": "audio.wav",
  "duration": 123.45,
  "lang": "hi",
  "asr_model": "bodhan-ai/indic-transcribe-core",
  "aligner_model": "ai4bharat/indic-conformer-600m-multilingual",
  "aligner_lang": "hi",
  "approximate": false,
  "text": "full transcript exactly as produced by the ASR",
  "segments": [
    {"start": 0.42, "end": 4.10, "text": "...",
     "words": [
       {"word": "नमस्ते", "start": 0.42, "end": 0.91, "score": -0.31, "interpolated": false}
     ]}
  ]
}
```

- `score`: mean frame log-probability over the word's span (higher means more confident).
- `interpolated: true`: the word could not be aligned (for example, only digits) and its
  times were interpolated between its neighbours.
- `approximate: true`: the language has no IndicConformer head of its own and was aligned
  with a related one (for example Bhojpuri with the Hindi head).

## Languages

All 22 IndicConformer languages align with their own head: as, bn, brx, doi, gu, hi, kn,
kok, ks, mai, ml, mni, mr, ne, or, pa, sa, sat, sd, ta, te, ur.

| Language | Behaviour |
|---|---|
| Bhojpuri (`bho`) | Hindi head, marked approximate |
| Bhili (`bhb`) | Head chosen from the transcript's script (Devanagari or Gujarati), approximate |
| English (`en`) | No word timestamps; one segment per audio chunk |

## How it works

- **Chunking.** Long audio is split at pauses into chunks of at most 30 s with
  Indic-Transcribe-Core's own splitter, so the text matches its `transcribe_long`.
- **Pause anticipation.** IndicConformer fires the first word after a pause early (by
  about 30% of the pause length). The aligner therefore runs twice: once on the original
  audio, to assign words to speech islands, and once with long pauses shortened, then maps
  the times back.
- **Peaky CTC.** CTC token spans end early. Word ends are extended into adjacent voiced
  audio, never into silence.
- **Speed.** Each chunk is aligned in a background thread while the next chunk is being
  transcribed. IndicConformer's encoder runs as native PyTorch in fp16 (an inference-only copy
  of NeMo's Conformer encoder, Apache-2.0, in `src/indic_ts/vendor/`). Against the fp32 ONNX
  model it gives identical word times in fp32; in fp16, 0.1-0.2% of words move by one 80 ms frame.

## Tests

```bash
.venv/bin/python -m pytest -q tests                      # unit tests, no GPU needed
RUN_MODEL_TESTS=1 .venv/bin/python -m pytest -q tests    # plus real-audio tests (GPU, ~70 s)
```

The real-audio tests use IndicVoices-R test clips, created with
`scripts/extract_ivr_samples.py` into `data/samples/`.

## Licence

MIT, see [LICENSE](LICENSE). `src/indic_ts/vendor/nemo_conformer.py` is adapted from
[NVIDIA NeMo](https://github.com/NVIDIA/NeMo) and stays under the Apache License 2.0 (header in the file). The models are separate: IndicConformer is MIT-licensed;
check Indic-Transcribe-Core's model card for its terms.
