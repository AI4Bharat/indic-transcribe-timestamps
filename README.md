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

See [Architecture](#architecture) for how it works, with diagrams.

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
  "word_timestamps": true,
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

## Architecture

Two models see the same audio and do different jobs. Indic-Transcribe-Core decides **what** was
said; IndicConformer is only used to find **when** each of those words was said. IndicConformer's
own transcription is never used.

```mermaid
flowchart TD
    IN["Audio file<br/>wav, flac, mp3, ..."] --> LOAD["Load<br/>16 kHz mono float32"]
    LOAD --> SPLIT["Split at pauses<br/>chunks of at most 30 s"]
    SPLIT -->|"chunk"| ASR["<b>Indic-Transcribe-Core</b><br/>speech to text"]
    SPLIT -->|"same chunk<br/>+ 0.2 s padding"| CTC["<b>IndicConformer</b><br/>encoder + CTC head"]
    ASR -->|"text"| NORM["Normalise and tokenise<br/>copy of the text, for alignment only"]
    CTC -->|"log-probabilities<br/>one row per 80 ms"| ALIGN["<b>Forced alignment</b><br/>CTC Viterbi"]
    NORM -->|"token ids per word"| ALIGN
    ALIGN -->|"rough word times"| REFINE["Refine boundaries<br/>and fill in unaligned words"]
    ASR -->|"original words, unchanged"| SEG
    REFINE -->|"word times"| SEG["Group words into segments"]
    SEG --> OUT["JSON, SRT, VTT,<br/>Audacity labels"]

    classDef model fill:#dbeafe,stroke:#2563eb,color:#1f2937
    classDef align fill:#d1fae5,stroke:#059669,color:#1f2937
    class ASR,CTC model
    class NORM,ALIGN,REFINE align
```

### 1. Load and split

Audio is decoded to 16 kHz mono and split at pauses into chunks of at most 30 s, using
Indic-Transcribe-Core's own splitter so that the text matches its `transcribe_long`. The ASR gets
the chunk as it is. The aligner gets 0.2 s of extra audio on each side, and word times are clipped
back to the chunk, so neighbouring chunks never overlap.

### 2. Transcribe

Indic-Transcribe-Core decodes each chunk with the language given by `--lang`. The words it returns
go to the output unchanged.

### 3. Prepare the text for alignment

IndicConformer has a separate vocabulary of 256 subword tokens plus a blank for each language, so a
copy of the text is adapted to it: Unicode NFC, punctuation removed, and characters missing from the
vocabulary (digits, Latin letters) dropped. Each word is then split into tokens the way the model's
SentencePiece BPE tokenizer does it. Every normalised word keeps the index of its original word, so
times can be attached to the original text. A word with nothing left, such as `2024`, is skipped
here and gets its time by interpolation in step 6.

### 4. Forced alignment

IndicConformer outputs, for every 80 ms frame, the log-probability of each token. The text is already
known, so the aligner only has to find the most likely way to place its tokens, in order, along the
frames. Each token can be surrounded by blanks (frames that emit nothing):

![Trellis with frames across and tokens down; the best path passes through every token in order and gives the start and end of words A and B](docs/images/ctc-viterbi.svg)

A word's `score` is the mean log-probability of its tokens over the frames they occupy.

### 5. Correct for pauses

IndicConformer sees the whole chunk at once and anticipates speech around a pause: the first word
after it fires early and the last word before it fires late, each by about 30% of the pause length.
Shortening the pause removes most of the error, so a chunk with a pause over 0.15 s inside it is aligned
twice:

![Pass 1 on the original audio places words around a 1 s pause about 0.3 s off; pass 2 on audio with the pause cut to 0.1 s places them correctly, and the times are mapped back](docs/images/pause-compaction.svg)

```mermaid
flowchart TD
    W["Padded chunk"] --> C{"Pauses longer<br/>than 0.15 s?"}
    C -->|"yes"| P1["<b>Pass 1</b>: align on the original audio"]
    C -->|"yes"| CUT["Cut each pause to 0.1 s"]
    P1 -->|"speech island of each word"| P2["<b>Pass 2</b>: align on the shortened audio"]
    CUT --> P2
    P2 --> MAP["Map times back<br/>to the original audio"]
    C -->|"no"| ONE["Single alignment pass"]
    MAP --> R["Refine, clip to the chunk, interpolate"]
    ONE --> R
    P1 -->|"score of each word"| O["Words with start, end and score"]
    R --> O
```

A *speech island* is the audio between two long pauses. In pass 2, placing a token outside its
word's island costs 30 log-probability units per frame, so a word leaves its island only when it has
to. Tokens on silent frames are also penalised, by 10 units.

### 6. Refine boundaries and fill gaps

CTC tokens fire in short bursts, so raw spans end too early. Each gap between two words is divided
using the signal's energy, measured every 10 ms. Spans only grow, and never into silence:

![Raw word spans end early; refined spans extend through voiced audio to the next word or to the start of silence](docs/images/boundary-refinement.svg)

Words that were skipped in step 3 share the time between their neighbours in proportion to their
length, and are marked `interpolated: true`.

### 7. Segments and output

Words are grouped into segments, which are also the subtitle cues. A segment ends after sentence
punctuation (`।` `?` `!` `.` and similar), at a pause of 0.5 s or more, and at the end of a chunk.
Segments longer than 7 s or 84 visible characters are split at the best internal gap.

### Choosing the aligner head

IndicConformer has one CTC head per language, and a head can only align text in its own script. The
head is chosen from `--lang` and the script of the transcript:

```mermaid
flowchart TD
    L["--lang and transcript"] --> EN{"English?"}
    EN -->|"yes"| NONE["No head<br/>segment times only"]
    EN -->|"no"| OWN{"Language has<br/>its own head?"}
    OWN -->|"yes"| SCR{"Transcript in the<br/>head's script?"}
    OWN -->|"no"| REL["Related head<br/>approximate: true"]
    SCR -->|"yes"| USE["Own head"]
    SCR -->|"no"| ALT["Head for the transcript's script<br/>approximate: true"]
```

`--aligner-lang` overrides this choice.

### Speed

Alignment runs in a background thread: while one chunk is being aligned, the ASR is already
transcribing the next.

```mermaid
sequenceDiagram
    participant M as Main thread (ASR)
    participant A as Aligner thread
    M->>M: transcribe chunk 1
    M->>A: text of chunk 1
    par
        M->>M: transcribe chunk 2
    and
        A->>A: align chunk 1
    end
    M->>A: text of chunk 2
    A->>A: align chunk 2
    A-->>M: segments of all chunks, in order
```

The head is first chosen from the first chunk's text and checked against the full transcript at the
end. If the choice changes, all chunks are aligned again, so the output is the same as without the
background thread.

IndicConformer's encoder runs as native PyTorch in fp16 (an inference-only copy of NeMo's Conformer
encoder, Apache-2.0). Against the fp32 ONNX model it gives identical word times in fp32; in fp16,
0.1-0.2% of words move by one 80 ms frame.

#### Latency

Time to process a 5.12-minute Hindi file on one NVIDIA H100, one request at a time, with the models
already loaded (median of 5 runs after a warm-up):

| Configuration | Time | Added by timestamps | Speed |
|---|---|---|---|
| Transcription only (`transcribe_long`) | 9.53 s | - | 32x real time |
| **With timestamps (default: fp16, background alignment)** | **10.11 s** | **+0.58 s (+6%)** | **30x real time** |
| With timestamps, fp16, no background thread | 10.29 s | +0.76 s (+8%) | 30x real time |
| With timestamps, ONNX aligner, background alignment | 10.21 s | +0.68 s (+7%) | 30x real time |
| With timestamps, ONNX aligner, no background thread | 12.23 s | +2.70 s (+28%) | 25x real time |

Other languages, longer files and concurrent requests have not been benchmarked. To measure on your
own audio, run `python scripts/bench_latency.py audio.wav hi 5`.

### Code map

| File in `src/indic_ts/` | Role |
|---|---|
| `cli.py` | Command line and batch mode |
| `pipeline.py` | Runs the steps end to end; interpolation and segments |
| `audio.py` | Decoding and resampling |
| `asr.py` | Indic-Transcribe-Core wrapper: splitting and transcription |
| `langs.py` | Choice of aligner head |
| `normalize.py` | Text normalisation with the word index map |
| `ctc_model.py` | IndicConformer wrapper: log-probabilities and tokeniser |
| `align.py` | CTC Viterbi forced alignment (NumPy) |
| `compact.py` | Pause shortening and the map back to original times |
| `refine.py` | Voice activity, boundary refinement, silence penalty |
| `writers.py` | JSON, SRT, VTT and Audacity label output |
| `vendor/nemo_conformer.py` | Inference-only Conformer encoder from NeMo |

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
