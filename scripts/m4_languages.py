"""M4: per-language checks on the IndicVoices-R sample clips (<lang>_ivr_NN.wav).

For every clip: ITC transcript (explicit lang) -> head chosen by langs.resolve_aligner
-> Pipeline.run. Reports per language:
  script      dominant script of the ITC text / of the reference text / of the head
  head        IndicConformer head used (* = approximate)
  cov         share of the transcript's letters the head's vocab contains
  dropped     characters normalize.py had to drop (not in the vocab), with counts
  unal        words with nothing left to align (interpolated)
  tok         SentencePiece-BPE emulation vs the model's own segmentation: the greedy
              CTC output is re-tokenised word by word and compared with the token ids
              the model actually emitted (words matching / words compared)
  cer         character error rate between the head's greedy CTC text and the ITC text
              (both normalised): how well the head "hears" what ITC wrote
  p_med/p<.5  median exp(score), share of aligned words with exp(score) < 0.5
  on/off      |first word start - speech onset|, |last word end - speech offset| in ms
              (energy-based, median over clips): a crude check that times are sane
  inv         invariants ok (order, non-overlap, inside [0, duration], text unchanged)

Usage: CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/m4_languages.py [lang ...]
Writes out/m4/<lang>.json (per clip: texts, choice, words) and out/m4/summary.md.
"""

from __future__ import annotations

import json
import math
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

from indic_ts.ctc_model import WORD_START
from indic_ts.langs import HEAD_SCRIPT, coverage, dominant_script
from indic_ts.normalize import normalize_word
from indic_ts.pipeline import Pipeline
from indic_ts.refine import HOP_S, voiced_mask

SAMPLES = Path("data/samples")
OUT = Path("out/m4")


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def tokenizer_check(ctc, out) -> tuple[int, int]:
    """Re-tokenise each word of the greedy CTC output; compare with emitted ids."""
    ids = ctc.greedy_tokens(out)
    vocab = ctc.vocab[out.lang]
    words, cur = [], []
    for t in ids:
        if vocab[t].startswith(WORD_START) and cur:
            words.append(cur); cur = []
        cur.append(t)
    if cur:
        words.append(cur)
    ok = n = 0
    for w in words:
        s = "".join(vocab[t] for t in w)
        if not s.startswith(WORD_START) or len(s) < 2:
            continue
        n += 1
        ok += ctc.tokenize_word(s[1:], out.lang) == w
    return ok, n


def speech_bounds(wav) -> tuple[float, float]:
    v = np.flatnonzero(voiced_mask(wav))
    return (v[0] * HOP_S, (v[-1] + 1) * HOP_S) if v.size else (0.0, len(wav) / 16000)


def invariants_ok(tr) -> bool:
    ws = tr.words
    if tr.word_timestamps and [w.word for w in ws] != tr.text.split():
        return False
    if any(not (0 <= w.start <= w.end <= tr.duration + 1e-6) for w in ws):
        return False
    return all(a.end <= b.start + 1e-6 for a, b in zip(ws, ws[1:]))


def main(langs: list[str]) -> None:
    pipe = Pipeline()
    ctc = pipe.ctc
    all_langs = sorted({p.name.split("_ivr_")[0] for p in SAMPLES.glob("*_ivr_0*.wav")})
    langs = langs or all_langs
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for lang in langs:
        clips = sorted(SAMPLES.glob(f"{lang}_ivr_0*.wav"))
        recs, dropped = [], Counter()
        n_words = n_unal = tok_ok = tok_n = 0
        cer_e = cer_n = 0
        probs, on_err, off_err, inv = [], [], [], True
        scripts, ref_scripts, heads, covs = Counter(), Counter(), Counter(), []
        for p in clips:
            meta = json.loads(p.with_suffix(".json").read_text())
            wav, sr = sf.read(p, dtype="float32")
            tr = pipe.run(wav, lang, audio_name=str(p))
            inv &= invariants_ok(tr) and tr.text == " ".join(tr.text.split())
            scripts[dominant_script(tr.text)] += 1
            ref_scripts[dominant_script(meta["text"])] += 1
            head = tr.aligner_lang
            heads[f"{head}{'*' if tr.approximate else ''}"] += 1
            rec = {"clip": p.name, "reference": meta["text"], "asr": tr.text,
                   "aligner_lang": head, "approximate": tr.approximate,
                   "reason": tr.aligner_reason}
            if head is not None:
                chars = ctc.vocab_chars(head)
                covs.append(coverage(tr.text, chars))
                for ch in unicodedata.normalize("NFC", tr.text):
                    if unicodedata.category(ch)[0] in "LM" and ch not in chars:
                        dropped[ch] += 1
                out = ctc.log_probs(wav, head)
                a, b = tokenizer_check(ctc, out)
                tok_ok += a; tok_n += b
                greedy = ctc.greedy_decode(out)
                norm = lambda t: " ".join(filter(None, (normalize_word(w, chars) for w in t.split())))
                g, h = norm(greedy), norm(tr.text)
                cer_e += edit_distance(g, h); cer_n += max(1, len(h))
                rec["head_greedy"] = greedy
                ws = tr.words
                n_words += len(ws)
                n_unal += sum(w.interpolated for w in ws)
                probs += [math.exp(w.score) for w in ws if w.score is not None]
                s0, s1 = speech_bounds(wav)
                if ws:
                    on_err.append(abs(ws[0].start - s0) * 1000)
                    off_err.append(abs(ws[-1].end - s1) * 1000)
                rec["words"] = [w.to_dict() for w in ws]
            else:
                rec["segments"] = [s.to_dict() for s in tr.segments]
            recs.append(rec)
        (OUT / f"{lang}.json").write_text(json.dumps(recs, ensure_ascii=False, indent=2))
        pr = np.array(probs) if probs else np.array([np.nan])
        row = {
            "lang": lang,
            "script": f"{'/'.join(str(s) for s in scripts)} | ref {'/'.join(str(s) for s in ref_scripts)}",
            "head": ",".join(f"{h}" for h in heads) + (f" ({HEAD_SCRIPT.get(next(iter(heads)).rstrip('*'), '-')})" if heads else ""),
            "cov": f"{np.mean(covs):.3f}" if covs else "-",
            "dropped": " ".join(f"{c}(U+{ord(c):04X})x{k}" for c, k in dropped.most_common(6)) or "-",
            "unal": f"{n_unal}/{n_words}",
            "tok": f"{tok_ok}/{tok_n}",
            "cer": f"{cer_e / cer_n:.2f}" if cer_n else "-",
            "p_med": f"{np.nanmedian(pr):.2f}",
            "p<.5": f"{np.mean(pr < 0.5):.0%}" if probs else "-",
            "on": f"{np.median(on_err):.0f}" if on_err else "-",
            "off": f"{np.median(off_err):.0f}" if off_err else "-",
            "inv": "ok" if inv else "FAIL",
        }
        rows.append(row)
        print(" | ".join(f"{k}={v}" for k, v in row.items()), flush=True)

    cols = list(rows[0])
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    (OUT / "summary.md").write_text("\n".join(md) + "\n")
    print("\n" + "\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1:])
