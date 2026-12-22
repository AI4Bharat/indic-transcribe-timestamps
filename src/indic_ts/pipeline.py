"""End-to-end: audio -> chunks -> ASR text -> CTC log-probs -> forced alignment -> words."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .align import AlignmentError, align_words, min_frames_needed
from .compact import TimeMap, compact_pauses
from .ctc_model import CTCOutput, IndicConformerCTC
from .normalize import NormWord, split_words, strip_optional_marks
from .refine import refine_spans, silence_penalty

SR = 16000
ASR_MODEL = "bodhan-ai/indic-transcribe-core"
ALIGNER_MODEL = "ai4bharat/indic-conformer-600m-multilingual"
ISLAND_PENALTY = -30.0  # log-prob per frame for a token outside its assigned island
SENTENCE_END = ("।", "॥", "?", "!", ".", "؟", "۔")


@dataclass
class WordTiming:
    word: str
    start: float
    end: float
    score: float | None  # mean frame log-prob over the word's token frames; None if interpolated
    interpolated: bool

    def to_dict(self) -> dict:
        d = asdict(self)
        d["start"], d["end"] = round(self.start, 3), round(self.end, 3)
        if self.score is not None:
            d["score"] = round(self.score, 3)
        return d


@dataclass
class Segment:
    start: float
    end: float
    text: str
    words: list[WordTiming]

    def to_dict(self) -> dict:
        return {"start": round(self.start, 3), "end": round(self.end, 3), "text": self.text,
                "words": [w.to_dict() for w in self.words]}


@dataclass
class Transcript:
    audio: str
    duration: float
    lang: str
    aligner_lang: str | None  # None: no head for this language/script (segment times only)
    approximate: bool
    text: str
    segments: list[Segment]
    chunks: list[dict] = field(default_factory=list)  # debug: per-chunk bounds/timing
    aligner_reason: str = ""  # why this head was chosen (langs.resolve_aligner)

    @property
    def word_timestamps(self) -> bool:
        return self.aligner_lang is not None

    @property
    def words(self) -> list[WordTiming]:
        return [w for s in self.segments for w in s.words]

    def to_dict(self, include_chunks: bool = False) -> dict:
        d = {"audio": self.audio, "duration": round(self.duration, 3), "lang": self.lang,
             "asr_model": ASR_MODEL, "aligner_model": ALIGNER_MODEL,
             "aligner_lang": self.aligner_lang, "approximate": self.approximate,
             "word_timestamps": self.word_timestamps,
             "text": self.text, "segments": [s.to_dict() for s in self.segments]}
        if include_chunks:
            d["chunks"] = self.chunks
            d["aligner_reason"] = self.aligner_reason
        return d


# ---------------------------------------------------------------------------
# one chunk
# ---------------------------------------------------------------------------

def align_text(
    ctc: IndicConformerCTC,
    out: CTCOutput,
    text: str,
    offset: float = 0.0,
    chunk_duration: float | None = None,
    wav=None,
    refine: bool = True,
    bounds: tuple[float, float] | None = None,
    vad_constraint: bool = True,
    time_map: TimeMap | None = None,
    analysed_wav=None,
    word_frame_ranges: dict[int, tuple[int, int]] | None = None,
    word_pieces: dict[int, int] | None = None,
    piece_frame_ranges: list[tuple[int, int]] | None = None,
    score_override: dict[int, float] | None = None,
) -> list[WordTiming]:
    """Attach times to every word of ``text`` (whitespace-split, unchanged).

    ``offset``: absolute time of the first sample of the audio ``out`` was computed on.
    ``wav``: that audio (16 kHz); enables energy-based boundary refinement (refine.py).
    ``bounds``: absolute (lo, hi) the words must lie in (the unpadded chunk); defaults
    to the whole analysed audio. Used for clipping and for interpolation at the edges.
    ``vad_constraint``: penalise token emissions on silent frames
    (refine.silence_penalty) so words are not placed in pauses.
    ``time_map`` / ``analysed_wav``: when ``out`` was computed on pause-compacted audio
    (compact.py), the compacted audio and the map back to ``wav``'s time axis.
    ``word_frame_ranges``: {word index: [f0, f1)} frames of ``out`` the word must lie in.
    ``word_pieces`` / ``piece_frame_ranges``: alternatively, {word index: island} and
    each island's frame range (soft constraint, ISLAND_PENALTY per frame outside).
    ``score_override``: {word index: score} to report instead of this pass's score.
    """
    words = split_words(text, ctc.vocab_chars(out.lang))
    if not words:
        return []
    fd = out.frame_duration
    T = out.log_probs.shape[0]
    if bounds is None:
        if chunk_duration is None:
            chunk_duration = len(wav) / SR if wav is not None else T * fd
        bounds = (offset, offset + chunk_duration)
    analysed_wav = analysed_wav if analysed_wav is not None else (wav if time_map is None else None)
    map_span = (lambda a, b, piece=None: (a, b)) if time_map is None else time_map.map_span
    lo, hi = bounds

    token_ids = _tokenize(ctc, words, out.lang)
    if min_frames_needed([t for i in sorted(token_ids) for t in token_ids[i]]) > T:
        # more tokens than frames (fast speech written with many diacritics, e.g.
        # Kashmiri): retry without optional marks before giving up on the chunk
        stripped = _tokenize(ctc, words, out.lang, strip_optional_marks)
        if sum(map(len, stripped.values())) < sum(map(len, token_ids.values())):
            token_ids = stripped
    aligned_idx = sorted(token_ids)

    times: dict[int, tuple[float, float, float]] = {}
    if aligned_idx:
        path_lp = (silence_penalty(out.log_probs, analysed_wav, out.blank, out.frame_duration)
                   if vad_constraint and analysed_wav is not None else None)
        ids_list = [token_ids[i] for i in aligned_idx]
        ranges = None
        if word_frame_ranges:
            ranges = [word_frame_ranges.get(i) for i in aligned_idx]
        elif word_pieces and piece_frame_ranges:
            ranges = [piece_frame_ranges[word_pieces[i]] if i in word_pieces else None
                      for i in aligned_idx]
        try:
            # soft island constraint: never infeasible; a word leaves its island only
            # when it must (e.g. more tokens than the island has frames)
            spans = align_words(out.log_probs, ids_list, out.blank, path_log_probs=path_lp,
                                word_frame_ranges=ranges, range_penalty=ISLAND_PENALTY)
        except AlignmentError:
            spans = []  # more tokens than frames overall: everything gets interpolated
        for i, s in zip(aligned_idx, spans):
            piece = None
            if word_pieces and time_map is not None and i in word_pieces:
                k = word_pieces[i]
                c0, c1 = time_map.comp_starts[k], time_map.comp_starts[k] + time_map.lengths[k]
                if s.start * fd < c1 and s.end * fd > c0:  # still overlaps its island
                    piece = k
            st, en = map_span(s.start * fd, s.end * fd, piece=piece)
            sc = score_override.get(i, s.score) if score_override else s.score
            times[i] = (offset + st, offset + en, sc)
        if refine and wav is not None and times:
            _refine(times, len(words), wav, offset)
        for i, (st, en, sc) in times.items():  # clip into the chunk (monotone: keeps order)
            times[i] = (min(max(st, lo), hi), min(max(en, lo), hi), sc)

    result: list[WordTiming] = []
    for w in words:
        if w.index in times:
            st, en, sc = times[w.index]
            result.append(WordTiming(w.original, st, en, sc, False))
        else:
            result.append(WordTiming(w.original, float("nan"), float("nan"), None, True))
    _interpolate(result, lo, hi)
    return result


def align_chunk(
    ctc: IndicConformerCTC,
    wav: np.ndarray,
    text: str,
    lang: str,
    offset: float = 0.0,
    bounds: tuple[float, float] | None = None,
    compact: bool = True,
    refine: bool = True,
    vad_constraint: bool = True,
) -> list[WordTiming]:
    """Log-probs + alignment for one piece of audio (``wav`` starts at ``offset``).

    With ``compact`` (default), two passes:
      1. align on the original audio: decides which speech island (kept piece
         between removed pauses) each word belongs to, and gives the reported score.
         Its times are biased towards pauses, but words stay on the right side.
      2. align on the pause-compacted audio with each word softly confined to its
         island's frames. Times come from this pass (its scores are depressed at
         island edges by the constraint, so they are not reported).
    """
    if compact:
        cwav, tmap = compact_pauses(wav)
        out = ctc.log_probs(cwav, lang)
        if len(tmap.comp_starts) > 1:
            first = align_text(ctc, ctc.log_probs(wav, lang), text, wav=wav, refine=False,
                               vad_constraint=False)
            fd = out.frame_duration
            pieces = {idx: tmap.piece_of_original((w.start + w.end) / 2)
                      for idx, w in enumerate(first) if not w.interpolated}
            # lenient frame ranges (frames touching the island); mapping back then
            # clamps each word into its own island
            pfr = [(int(np.floor(c / fd)), int(np.ceil((c + l) / fd)))
                   for c, l in zip(tmap.comp_starts, tmap.lengths)]
            return align_text(ctc, out, text, offset=offset, wav=wav, refine=refine,
                              bounds=bounds, vad_constraint=vad_constraint, time_map=tmap,
                              analysed_wav=cwav, word_pieces=pieces, piece_frame_ranges=pfr,
                              score_override={i: w.score for i, w in enumerate(first)
                                              if w.score is not None})
        return align_text(ctc, out, text, offset=offset, wav=wav, refine=refine, bounds=bounds,
                          vad_constraint=vad_constraint, time_map=tmap, analysed_wav=cwav)
    out = ctc.log_probs(wav, lang)
    return align_text(ctc, out, text, offset=offset, wav=wav, refine=refine, bounds=bounds,
                      vad_constraint=vad_constraint)


def _tokenize(ctc: IndicConformerCTC, words: list[NormWord], lang: str,
              transform=None) -> dict[int, list[int]]:
    """{word index: token ids} for the words that have something to align."""
    token_ids: dict[int, list[int]] = {}
    for w in words:
        norm = transform(w.norm) if transform else w.norm
        if norm:
            ids = ctc.tokenize_word(norm, lang)
            if ids:
                token_ids[w.index] = ids
    return token_ids


def _refine(times: dict[int, tuple[float, float, float]], n_words: int, wav, offset: float) -> None:
    """Refine runs of consecutive aligned words. Gaps next to an unaligned word are
    left alone: the speech there belongs to that word (filled by interpolation)."""
    idx = sorted(times)
    runs, cur = [], [idx[0]]
    for i in idx[1:]:
        if i == cur[-1] + 1:
            cur.append(i)
        else:
            runs.append(cur); cur = [i]
    runs.append(cur)
    for run in runs:
        new = refine_spans([times[i][:2] for i in run], wav, offset=offset,
                           extend_first=run[0] == 0, extend_last=run[-1] == n_words - 1)
        for i, (st, en) in zip(run, new):
            times[i] = (st, en, times[i][2])


def _interpolate(words: list[WordTiming], lo: float, hi: float) -> None:
    """Fill runs of interpolated words between the neighbouring aligned words,
    sharing the gap in proportion to character length."""
    i, n = 0, len(words)
    while i < n:
        if not words[i].interpolated:
            i += 1
            continue
        j = i
        while j < n and words[j].interpolated:
            j += 1
        left = words[i - 1].end if i > 0 else lo
        right = words[j].start if j < n else hi
        right = max(right, left)
        weights = [max(1, len(w.word)) for w in words[i:j]]
        total, acc = sum(weights), 0
        for w, wt in zip(words[i:j], weights):
            w.start = left + (right - left) * acc / total
            acc += wt
            w.end = left + (right - left) * acc / total
        i = j


@dataclass(frozen=True)
class SegmentOptions:
    """How a chunk's words are grouped into segments (JSON segments and subtitle cues).

    A segment always ends after sentence-final punctuation and at a pause of at least
    ``pause_s``. A longer one is split at its best internal point until it lasts at
    most ``max_duration`` seconds and has at most ``max_chars`` visible characters
    (84 = two 42-character subtitle lines). Segments never cross chunk boundaries.
    """
    max_duration: float = 7.0
    max_chars: int = 84
    pause_s: float = 0.5


CLAUSE_END = (",", "،", ";", "؛", ":")


def display_len(text: str) -> int:
    """Approximate on-screen width: code points minus non-spacing combining marks
    (virama, nukta, most vowel signs above/below) and format characters."""
    import unicodedata
    return sum(unicodedata.category(c) not in ("Mn", "Me", "Cf") for c in text)


def _seg_len(words: list[WordTiming]) -> int:
    return display_len(" ".join(w.word for w in words))


def split_segments(words: list[WordTiming], opts: SegmentOptions | None = None) -> list[list[WordTiming]]:
    """Group a chunk's words into segments (see SegmentOptions)."""
    opts = opts or SegmentOptions()
    groups, cur = [], []
    for w in words:
        if cur and (cur[-1].word.endswith(SENTENCE_END) or w.start - cur[-1].end >= opts.pause_s):
            groups.append(cur); cur = []
        cur.append(w)
    if cur:
        groups.append(cur)
    out: list[list[WordTiming]] = []
    for g in groups:
        out += _split_long(g, opts)
    return out


def _split_long(words: list[WordTiming], opts: SegmentOptions) -> list[list[WordTiming]]:
    if len(words) < 2 or (words[-1].end - words[0].start <= opts.max_duration
                          and _seg_len(words) <= opts.max_chars):
        return [words]
    total = _seg_len(words)
    best_k, best = 1, -np.inf
    for k in range(1, len(words)):
        gap = max(0.0, words[k].start - words[k - 1].end)
        balance = 1 - abs(_seg_len(words[:k]) - _seg_len(words[k:])) / total
        # prefer real pauses (2 points per second of gap, capped) and clause punctuation,
        # then balanced halves
        score = 2 * min(gap, opts.pause_s) + balance + (0.5 if words[k - 1].word.endswith(CLAUSE_END) else 0)
        if score > best:
            best_k, best = k, score
    return _split_long(words[:best_k], opts) + _split_long(words[best_k:], opts)


# ---------------------------------------------------------------------------
# whole file
# ---------------------------------------------------------------------------

class Pipeline:
    def __init__(self, asr=None, ctc: IndicConformerCTC | None = None, pad_s: float = 0.2,
                 refine: bool = True, vad_constraint: bool = True, compact: bool = True,
                 device: str | None = None, segment_options: SegmentOptions | None = None,
                 overlap: bool = True, aligner_backend: str = "nemo", aligner_dtype: str = "fp16"):
        """``overlap``: align each chunk in a background thread while the ASR decodes
        the next one (see ``run``). Output is identical either way.
        ``aligner_backend`` / ``aligner_dtype``: see IndicConformerCTC (used when ``ctc``
        is not given)."""
        from .asr import IndicTranscribeASR

        self.asr = asr or IndicTranscribeASR(device=device)
        self.ctc = ctc or IndicConformerCTC(device=device, backend=aligner_backend, dtype=aligner_dtype)
        self.pad_s, self.refine, self.vad_constraint = pad_s, refine, vad_constraint
        self.compact = compact
        self.overlap = overlap
        self.segment_options = segment_options or SegmentOptions()
        self._align_stream = None  # CUDA stream for the aligner thread's torch work

    def run(self, audio, lang: str, aligner_lang: str | None = None,
            audio_name: str | None = None) -> Transcript:
        """``audio``: path or 16 kHz mono float32 array. ``lang``: the ASR language
        (one of langs.ITC_LANGS). ``aligner_lang``: force an IndicConformer head;
        by default langs.resolve_aligner picks it from ``lang`` and the transcript.

        The head is chosen from the whole transcript, since it can depend on the
        transcript's script (Bhili, or a transcript in another script than the
        language's head). With ``overlap``, alignment does not wait for that: a
        provisional head is chosen from the first non-empty chunk and each chunk is
        aligned in a worker thread as soon as its text is ready, while the ASR moves on
        to the next chunk. If the final head (from the full transcript) differs, the
        early results are discarded and every chunk is aligned again with it, so the
        output is always the same as without overlap.
        """
        from concurrent.futures import ThreadPoolExecutor

        from .audio import load_audio
        from .langs import resolve_aligner

        check = getattr(self.asr, "check_lang", None)
        if check is not None:
            check(lang)  # fail before loading audio or doing any work
        if isinstance(audio, (str, Path)):
            audio_name = audio_name or str(audio)
            wav = load_audio(audio)
        else:
            wav = np.asarray(audio, dtype=np.float32).reshape(-1)
        n = len(wav)

        def choose(text: str):
            return resolve_aligner(lang, text, vocab_chars=self.ctc.vocab_chars,
                                   override=aligner_lang)

        # 1. ASR on every chunk; with overlap, each chunk's alignment starts right away
        chunks: list[dict] = []
        pending: dict[int, object] = {}  # chunk index -> Future of _align_piece
        provisional = None
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="indic-ts-align") \
            if self.overlap else None
        try:
            for a, b in self.asr.split_on_silence(wav):
                if b - a < 1600:  # same rule as long_form.transcribe_long: skip < 0.1 s
                    continue
                t0 = time.time()
                text = self.asr.transcribe_chunk(wav[a:b], lang)
                chunks.append({"start": round(a / SR, 3), "end": round(b / SR, 3), "a": a,
                               "b": b, "text": text, "asr_s": round(time.time() - t0, 3)})
                if pool is not None and text:
                    if provisional is None:
                        provisional = choose(text)
                    pending[len(chunks) - 1] = pool.submit(
                        self._align_piece, wav, a, b, text, provisional.aligner_lang)
            full_text = " ".join(c["text"] for c in chunks if c["text"])

            # 2. choose the aligner head from the full transcript
            choice = choose(full_text)
            if provisional is not None and provisional.aligner_lang != choice.aligner_lang:
                for f in pending.values():
                    f.cancel()
                pending = {}  # head changed: align everything again below

            # 3. collect (or compute) each chunk's segments
            segments: list[Segment] = []
            for i, c in enumerate(chunks):
                a, b, text = c.pop("a"), c.pop("b"), c.pop("text")
                if i in pending:
                    segs, n_words, align_s = pending.pop(i).result()
                else:
                    segs, n_words, align_s = self._align_piece(wav, a, b, text, choice.aligner_lang)
                segments.extend(segs)
                c.update(n_words=n_words, align_s=align_s)
        finally:
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)

        return Transcript(audio=audio_name or "<array>", duration=n / SR, lang=lang,
                          aligner_lang=choice.aligner_lang, approximate=choice.approximate,
                          text=full_text, segments=segments, chunks=chunks,
                          aligner_reason=choice.reason)

    def _align_piece(self, wav: np.ndarray, a: int, b: int, text: str,
                     head: str | None) -> tuple[list[Segment], int, float]:
        """One chunk (samples [a, b) of ``wav``) -> (segments, word count, seconds).
        Without a head (or without text): one segment spanning the voiced audio."""
        t0 = time.time()
        segments: list[Segment] = []
        words: list[WordTiming] = []
        if text and head is not None:
            pad, n = int(self.pad_s * SR), len(wav)
            pa, pb = max(0, a - pad), min(n, b + pad)
            with self._torch_stream():
                words = align_chunk(self.ctc, wav[pa:pb], text, head,
                                    offset=pa / SR, bounds=(a / SR, b / SR),
                                    compact=self.compact, refine=self.refine,
                                    vad_constraint=self.vad_constraint)
            for seg_words in split_segments(words, self.segment_options):
                segments.append(Segment(seg_words[0].start, seg_words[-1].end,
                                        " ".join(w.word for w in seg_words), seg_words))
        elif text:
            st, en = speech_extent(wav[a:b], a / SR)
            segments.append(Segment(st, en, text, []))
        n_words = len(words) if words else len(text.split())
        return segments, n_words, round(time.time() - t0, 3)

    def _torch_stream(self):
        """Run the aligner's torch work (the preprocessor) on its own CUDA stream, so
        it doesn't queue behind the ASR's kernels on the default stream."""
        import contextlib

        import torch

        dev = getattr(self.ctc, "device", None)
        if dev is None or getattr(dev, "type", None) != "cuda":
            return contextlib.nullcontext()
        if self._align_stream is None:
            self._align_stream = torch.cuda.Stream(device=dev)
        return torch.cuda.stream(self._align_stream)


def speech_extent(wav: np.ndarray, offset: float) -> tuple[float, float]:
    """First and last voiced instant of ``wav`` (absolute times); the whole piece if
    nothing is voiced. Used for segment times when there are no word times."""
    from .refine import HOP_S, voiced_mask

    v = np.flatnonzero(voiced_mask(wav))
    if v.size == 0:
        return offset, offset + len(wav) / SR
    return (float(offset + v[0] * HOP_S),
            float(min(offset + (v[-1] + 1) * HOP_S, offset + len(wav) / SR)))
