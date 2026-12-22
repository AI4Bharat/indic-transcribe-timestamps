"""Shorten long pauses in the aligner's input, and map times back.

Why (M3): IndicConformer is a full-context CTC model and *anticipates* speech after a
pause: the first word after silence fires early, the last word before silence fires
late, by roughly 30% of the pause length (measured on spliced clips: 1.0 s pause ->
first word ~300 ms early; 0.1 s pause -> ~0 bias). So pauses longer than
``max_pause_s`` are cut down to ``keep_s`` before computing log-probs; the alignment
is done on the compacted audio and its times are mapped back to the original.
The ASR always sees the original audio.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .refine import HOP_S, voiced_mask


@dataclass(frozen=True)
class TimeMap:
    """Piecewise-identity map from compacted time to original time (seconds)."""
    comp_starts: np.ndarray  # start of each kept piece in compacted time
    orig_starts: np.ndarray  # start of the same piece in original time
    lengths: np.ndarray

    def to_original(self, t: float, side: str = "left") -> float:
        """``side='right'`` maps a junction to the start of the later piece (use for
        word starts); ``'left'`` to the end of the earlier piece (use for word ends)."""
        cs = self.comp_starts
        k = int(np.searchsorted(cs, t, side="right")) - 1
        k = max(0, min(k, len(cs) - 1))
        if side == "left" and k > 0 and np.isclose(t, cs[k]):
            k -= 1  # exactly at a junction: end of the previous piece
        return float(self.orig_starts[k] + min(max(t - cs[k], 0.0), self.lengths[k]))

    def piece_of_original(self, t: float) -> int:
        """Index of the kept piece containing original time ``t``; a time inside a
        removed pause goes to the nearer side (pause midpoint rule)."""
        os_, ln = self.orig_starts, self.lengths
        k = int(np.searchsorted(os_, t, side="right")) - 1
        if k < 0:
            return 0
        if t < os_[k] + ln[k] or k == len(os_) - 1:
            return k
        gap_mid = (os_[k] + ln[k] + os_[k + 1]) / 2
        return k if t < gap_mid else k + 1

    def map_span(self, t0: float, t1: float, piece: int | None = None) -> tuple[float, float]:
        """Map a compacted (start, end) span to original time. A span crossing a
        junction would straddle removed silence, so it is clamped to ``piece`` if
        given (the word's assigned piece), else to the kept piece holding most of it."""
        cs, ln = self.comp_starts, self.lengths
        k0 = max(0, int(np.searchsorted(cs, t0, side="right")) - 1)
        k1 = max(0, int(np.searchsorted(cs, t1, side="left")) - 1)  # end at junction -> earlier piece
        k1 = max(k0, min(k1, len(cs) - 1))
        if piece is not None and k0 <= piece <= k1:
            k = piece
            t0, t1 = max(t0, cs[k]), min(t1, cs[k] + ln[k])
        elif k0 != k1:
            ov = [min(t1, cs[k] + ln[k]) - max(t0, cs[k]) for k in range(k0, k1 + 1)]
            k = k0 + int(np.argmax(ov))
            t0, t1 = max(t0, cs[k]), min(t1, cs[k] + ln[k])
        else:
            k = k0
        o = self.orig_starts[k] - cs[k]
        return float(t0 + o), float(t1 + o)


def compact_pauses(wav: np.ndarray, sr: int = 16000, max_pause_s: float = 0.15,
                   keep_s: float = 0.1) -> tuple[np.ndarray, TimeMap]:
    """Return (compacted audio, TimeMap). Pauses = runs of non-voiced 10 ms frames
    (refine.voiced_mask). Each pause longer than ``max_pause_s`` keeps ``keep_s / 2``
    at each end and loses its middle. Audio without usable dynamic range is returned
    unchanged."""
    n = len(wav)
    v = voiced_mask(wav, sr)
    hop = int(sr * HOP_S)
    keep_half = int(round(keep_s / 2 / HOP_S))
    cut: list[tuple[int, int]] = []  # 10 ms frame ranges to drop
    if v.size and v.any():
        i = 0
        while i < v.size:
            if v[i]:
                i += 1
                continue
            j = i
            while j < v.size and not v[j]:
                j += 1
            if (j - i) * HOP_S > max_pause_s:
                # keep keep_half next to speech on each side; leading/trailing silence
                # of the clip keeps keep_half next to speech only
                a = i if i == 0 else i + keep_half
                b = j if j == v.size else j - keep_half
                if b > a:
                    cut.append((a, b))
            i = j
    keep: list[tuple[int, int]] = []  # sample ranges kept
    pos = 0
    for a, b in cut:
        sa, sb = a * hop, min(n, b * hop)
        if sa > pos:
            keep.append((pos, sa))
        pos = sb
    if pos < n:
        keep.append((pos, n))
    if not keep:  # everything silent: keep as is
        keep = [(0, n)]
    comp = np.concatenate([wav[a:b] for a, b in keep]).astype(np.float32, copy=False)
    lengths = np.array([(b - a) / sr for a, b in keep])
    orig_starts = np.array([a / sr for a, _ in keep])
    comp_starts = np.concatenate([[0.0], np.cumsum(lengths)[:-1]])
    return comp, TimeMap(comp_starts, orig_starts, lengths)
