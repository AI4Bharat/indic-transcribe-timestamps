"""Pipeline.run with overlap (alignment in a worker thread while the ASR decodes the
next chunk) must give exactly the same output as the serial path. No models needed:
the ASR is a stub and align_chunk is replaced by a deterministic fake."""

import threading

import numpy as np
import pytest

from indic_ts import pipeline as P

SR = 16000


class StubASR:
    def __init__(self, texts):
        self.texts = texts
        self.n = len(texts)

    def check_lang(self, lang):
        pass

    def split_on_silence(self, wav):
        return [(i * SR, (i + 1) * SR) for i in range(self.n)]

    def transcribe_chunk(self, wav, lang):
        return self.texts.pop(0)


class StubCTC:
    device = None

    def vocab_chars(self, head):
        return frozenset()


@pytest.fixture
def fake_align(monkeypatch):
    calls = []

    def fake(ctc, wav, text, head, offset=0.0, bounds=None, **kw):
        calls.append((head, text, threading.current_thread().name))
        lo, hi = bounds
        ws = text.split()
        step = (hi - lo) / len(ws)
        return [P.WordTiming(w, lo + k * step, lo + (k + 1) * step, -0.1 if head == "hi" else -0.5, False)
                for k, w in enumerate(ws)]

    monkeypatch.setattr(P, "align_chunk", fake)
    return calls


def run(texts, lang, overlap):
    pipe = P.Pipeline(asr=StubASR(list(texts)), ctc=StubCTC(), overlap=overlap)
    return pipe.run(np.zeros(len(texts) * SR, dtype=np.float32), lang).to_dict()


def strip_timing(d):
    for c in d.get("chunks", []):
        c.pop("asr_s", None), c.pop("align_s", None)
    return d


def test_overlap_same_output(fake_align):
    texts = ["नमस्ते दुनिया", "", "यह एक परीक्षा है", "ठीक है"]
    serial = strip_timing(run(texts, "hi", overlap=False))
    assert all(t == "MainThread" for *_, t in fake_align)
    fake_align.clear()
    overlapped = strip_timing(run(texts, "hi", overlap=True))
    assert overlapped == serial
    # aligned in the worker thread, once per non-empty chunk
    assert len(fake_align) == 3
    assert all(t.startswith("indic-ts-align") for *_, t in fake_align)


def test_head_change_realigns(fake_align):
    # Sindhi: first chunk Devanagari (provisional head sd), the rest Perso-Arabic,
    # so the full transcript is Perso-Arabic and the final head is ur.
    texts = ["सिंधी", "سنڌي ٻولي", "سنڌي ٻولي ڳالهائي"]
    serial = strip_timing(run(texts, "sd", overlap=False))
    assert serial["aligner_lang"] == "ur"
    fake_align.clear()
    overlapped = strip_timing(run(texts, "sd", overlap=True))
    assert overlapped == serial
    heads = [h for h, *_ in fake_align]
    assert "sd" in heads  # the provisional work happened...
    final_calls = [c for c in fake_align if c[0] == "ur"]
    assert len(final_calls) == 3  # ...and every chunk was aligned again with ur


def test_worker_error_propagates(monkeypatch):
    def boom(*a, **kw):
        raise RuntimeError("aligner failed")

    monkeypatch.setattr(P, "align_chunk", boom)
    with pytest.raises(RuntimeError, match="aligner failed"):
        run(["एक", "दो"], "hi", overlap=True)
