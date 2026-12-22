"""Boundary refinement for CTC word spans.

CTC is peaky: a word's tokens fire on 1-2 frames and the rest of the word is labelled
blank, so raw spans start roughly right but end early. Here every inter-word gap is
split by signal energy:
  - voiced frames right after word i's span    -> extend word i's end
  - voiced frames right before word i+1's span -> move word i+1's start earlier
  - a gap that is voiced throughout            -> given to word i (end = next start)
  - silent frames                              -> stay a gap (real pause)
Spans are never shrunk, so word order and non-overlap are preserved.
"""

from __future__ import annotations

import numpy as np

HOP_S = 0.01


def voiced_mask(wav: np.ndarray, sr: int = 16000, rel_db: float = 35.0,
                floor_margin_db: float = 10.0) -> np.ndarray:
    """10 ms frames -> True where energy is above an adaptive threshold."""
    hop = int(sr * HOP_S)
    n = len(wav) // hop
    if n == 0:
        return np.zeros(0, dtype=bool)
    fr = np.asarray(wav[: n * hop], dtype=np.float64).reshape(n, hop)
    db = 20 * np.log10(np.sqrt((fr**2).mean(axis=1)) + 1e-9)
    noise_floor = np.percentile(db, 10)
    thr = max(db.max() - rel_db, noise_floor + floor_margin_db)
    return db > thr


def refine_spans(spans: list[tuple[float, float]], wav: np.ndarray, sr: int = 16000,
                 offset: float = 0.0, max_hole_s: float = 0.03,
                 max_edge_s: float = 0.5, extend_first: bool = True,
                 extend_last: bool = True) -> list[tuple[float, float]]:
    """Refine (start, end) spans (seconds, absolute = offset + time within ``wav``).

    ``max_hole_s``: unvoiced holes this short (e.g. stop closures) do not end a run.
    ``max_edge_s``: most the first word's start / last word's end may move.
    """
    if not spans:
        return []
    v = voiced_mask(wav, sr)
    # close short holes
    hole = int(round(max_hole_s / HOP_S))
    if hole > 0 and v.size:
        idx = np.flatnonzero(v)
        for a, b in zip(idx, idx[1:]):
            if 1 < b - a <= hole + 1:
                v[a:b] = True
    to_f = lambda t: int(round((t - offset) / HOP_S))
    to_t = lambda f: offset + f * HOP_S

    out = [list(s) for s in spans]
    for i in range(len(out) - 1):
        g0, g1 = to_f(out[i][1]), to_f(out[i + 1][0])
        if g1 <= g0:
            continue
        gap = v[g0:g1]
        if gap.size == 0:
            continue
        if gap.all():
            out[i][1] = out[i + 1][0]
            continue
        # leading voiced run -> previous word's end
        lead = int(np.argmax(~gap)) if gap[0] else 0
        # trailing voiced run -> next word's start
        trail = int(np.argmax(~gap[::-1])) if gap[-1] else 0
        out[i][1] = to_t(g0 + lead)
        out[i + 1][0] = to_t(g1 - trail)
    # first word's start / last word's end: extend into adjacent voiced audio (capped)
    cap = int(round(max_edge_s / HOP_S))
    if extend_first:
        f = k = to_f(out[0][0])
        while k > max(0, f - cap) and k - 1 < v.size and v[k - 1]:
            k -= 1
        out[0][0] = to_t(k)
    if extend_last:
        f = k = to_f(out[-1][1])
        while 0 <= k < min(v.size, f + cap) and v[k]:
            k += 1
        out[-1][1] = to_t(k)
    return [(round(a, 3), round(b, 3)) for a, b in out]


def silence_penalty(log_probs: np.ndarray, wav: np.ndarray, blank: int, frame_s: float = 0.08,
                    sr: int = 16000, penalty: float = -10.0, margin_s: float = 0.04,
                    min_voiced_frac: float = 0.05) -> np.ndarray | None:
    """Copy of ``log_probs`` with ``penalty`` added to every non-blank token on CTC
    frames that contain no voiced audio (± ``margin_s``).

    Why: IndicConformer (full-context CTC) fires a word's first token up to ~0.5 s
    *before* speech starts after a pause, and the last token after it ends (M3 splice
    test). The penalty makes Viterbi put tokens where there is sound. Soft, so strong
    evidence can still win. Returns None (no constraint) when the audio has no usable
    dynamic range (nothing or almost nothing detected as voiced).
    """
    v = voiced_mask(wav, sr)
    T = log_probs.shape[0]
    if v.size == 0 or v.mean() < min_voiced_frac:
        return None
    per = int(round(frame_s / HOP_S))  # 10 ms frames per CTC frame (8)
    m = int(round(margin_s / HOP_S))
    frame_voiced = np.zeros(T, dtype=bool)
    for i in range(T):
        a, b = max(0, i * per - m), min(v.size, (i + 1) * per + m)
        frame_voiced[i] = a < b and v[a:b].any()
    out = log_probs.copy()
    nb = np.ones(log_probs.shape[1], dtype=bool)
    nb[blank] = False
    out[np.ix_(~frame_voiced, nb)] += penalty
    return out
