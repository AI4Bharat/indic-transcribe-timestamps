"""CTC Viterbi forced alignment (numpy, no torchaudio dependency).

Given frame-level log-probabilities (T x V) and a target token sequence, find the
single most likely CTC path that emits exactly that sequence, then turn it into
per-token and per-word frame spans.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

NEG_INF = -np.inf


class AlignmentError(ValueError):
    """Raised when the target cannot be aligned to the given log-probs."""


@dataclass(frozen=True)
class TokenSpan:
    token_index: int  # position in the target sequence
    token_id: int
    start: int  # first frame (inclusive)
    end: int  # last frame + 1 (exclusive)
    score: float  # mean log-prob of this token over its frames


@dataclass(frozen=True)
class WordSpan:
    word_index: int
    start: int  # inclusive frame
    end: int  # exclusive frame
    score: float  # mean frame log-prob over all of the word's token frames


def min_frames_needed(targets: Sequence[int]) -> int:
    """Minimum T for a CTC path: one frame per token plus a blank between repeats."""
    repeats = sum(1 for a, b in zip(targets, targets[1:]) if a == b)
    return len(targets) + repeats


def forced_align(
    log_probs: np.ndarray, targets: Sequence[int], blank: int,
    allowed: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Viterbi CTC forced alignment.

    Args:
        log_probs: (T, V) log-probabilities (log-softmax over V).
        targets: target token ids, must not contain ``blank``.
        blank: blank token id.
        allowed: optional (T, L) bool, or float bias. Bool: target token l may only be
            emitted on frames where ``allowed[:, l]``. Float: added to token l's
            emission log-prob on each frame (soft constraint). Blanks unaffected.

    Returns:
        (frame_labels, path_log_prob). ``frame_labels`` has shape (T,), holding for
        each frame the index into ``targets`` that frame emits, or -1 for blank.
    """
    log_probs = np.asarray(log_probs, dtype=np.float64)
    if log_probs.ndim != 2:
        raise ValueError(f"log_probs must be (T, V), got shape {log_probs.shape}")
    T, V = log_probs.shape
    targets = [int(t) for t in targets]
    if any(t == blank for t in targets):
        raise ValueError("targets must not contain the blank id")
    if any(t < 0 or t >= V for t in targets):
        raise ValueError("target id out of vocab range")
    if not targets:
        return np.full(T, -1, dtype=np.int64), float(log_probs[:, blank].sum())
    if T < min_frames_needed(targets):
        raise AlignmentError(
            f"{T} frames is too few for {len(targets)} tokens "
            f"(need >= {min_frames_needed(targets)})"
        )

    # Extended sequence: blank, y1, blank, y2, ..., yL, blank
    L = len(targets)
    S = 2 * L + 1
    ext = np.full(S, blank, dtype=np.int64)
    ext[1::2] = targets
    # skip transition s-2 -> s allowed when ext[s] is a token different from ext[s-2]
    can_skip = np.zeros(S, dtype=bool)
    can_skip[3::2] = ext[3::2] != ext[1:-2:2]

    emit = log_probs[:, ext]  # (T, S)
    if allowed is not None:
        allowed = np.asarray(allowed)
        if allowed.shape != (T, L):
            raise ValueError(f"allowed must be (T, L)=({T}, {L}), got {allowed.shape}")
        if allowed.dtype == bool:
            emit[:, 1::2] = np.where(allowed, emit[:, 1::2], NEG_INF)
        else:
            emit[:, 1::2] += allowed
    alpha = np.full(S, NEG_INF)
    alpha[0] = emit[0, 0]
    alpha[1] = emit[0, 1]
    # backpointer: 0 = stay, 1 = from s-1, 2 = from s-2
    bp = np.zeros((T, S), dtype=np.int8)

    for t in range(1, T):
        stay = alpha
        prev1 = np.concatenate(([NEG_INF], alpha[:-1]))
        prev2 = np.concatenate(([NEG_INF, NEG_INF], alpha[:-2]))
        prev2 = np.where(can_skip, prev2, NEG_INF)
        cand = np.stack([stay, prev1, prev2])  # (3, S)
        choice = np.argmax(cand, axis=0)
        alpha = cand[choice, np.arange(S)] + emit[t]
        bp[t] = choice

    # Path must end in the last token or the trailing blank.
    end_state = S - 1 if alpha[S - 1] >= alpha[S - 2] else S - 2
    best = float(alpha[end_state])
    if not np.isfinite(best):
        raise AlignmentError("no valid alignment path (all paths have -inf score)")

    states = np.empty(T, dtype=np.int64)
    s = end_state
    for t in range(T - 1, -1, -1):
        states[t] = s
        s -= int(bp[t, s])
    if s not in (0, 1):  # path must start at leading blank or first token
        raise AlignmentError("backtrace did not reach a valid start state")

    frame_labels = np.where(states % 2 == 1, (states - 1) // 2, -1)
    return frame_labels, best


def token_spans(
    log_probs: np.ndarray, targets: Sequence[int], frame_labels: np.ndarray
) -> list[TokenSpan]:
    """Collapse per-frame labels into one contiguous span per target token."""
    log_probs = np.asarray(log_probs)
    spans: list[TokenSpan] = []
    for i, tok in enumerate(targets):
        frames = np.flatnonzero(frame_labels == i)
        if frames.size == 0:  # cannot happen for a valid Viterbi path
            raise AlignmentError(f"token {i} received no frames")
        start, end = int(frames[0]), int(frames[-1]) + 1
        score = float(log_probs[frames, tok].mean())
        spans.append(TokenSpan(i, int(tok), start, end, score))
    return spans


def word_spans(
    spans: Sequence[TokenSpan], tokens_per_word: Sequence[int]
) -> list[WordSpan]:
    """Group token spans into words. ``tokens_per_word[i]`` = #tokens of word i (>0)."""
    if sum(tokens_per_word) != len(spans):
        raise ValueError("tokens_per_word does not sum to the number of token spans")
    out: list[WordSpan] = []
    k = 0
    for w, n in enumerate(tokens_per_word):
        if n <= 0:
            raise ValueError(f"word {w} has {n} tokens; drop empty words before aligning")
        group = spans[k : k + n]
        k += n
        n_frames = sum(s.end - s.start for s in group)
        score = sum(s.score * (s.end - s.start) for s in group) / n_frames
        out.append(WordSpan(w, group[0].start, group[-1].end, float(score)))
    return out


def align_words(
    log_probs: np.ndarray,
    word_token_ids: Sequence[Sequence[int]],
    blank: int,
    path_log_probs: np.ndarray | None = None,
    word_frame_ranges: Sequence[tuple[int, int] | None] | None = None,
    range_penalty: float | None = None,
) -> list[WordSpan]:
    """Align a list of tokenised words and return word frame spans.

    ``path_log_probs``: optional modified matrix used only to choose the path (e.g.
    with a silence penalty); scores are always computed from ``log_probs``.
    ``word_frame_ranges``: optional per-word [f0, f1) frame range the word's tokens
    must fall in (None = unconstrained). With ``range_penalty`` (a negative number)
    the constraint is soft: each out-of-range frame costs that much log-prob.
    """
    targets = [t for w in word_token_ids for t in w]
    allowed = None
    if word_frame_ranges is not None:
        T = np.asarray(log_probs).shape[0]
        inside = np.ones((T, len(targets)), dtype=bool)
        k = 0
        for ids, rng in zip(word_token_ids, word_frame_ranges):
            if rng is not None:
                inside[:, k:k + len(ids)] = False
                inside[max(0, rng[0]):min(T, rng[1]), k:k + len(ids)] = True
            k += len(ids)
        allowed = inside if range_penalty is None else np.where(inside, 0.0, range_penalty)
    labels, _ = forced_align(log_probs if path_log_probs is None else path_log_probs,
                             targets, blank, allowed=allowed)
    spans = token_spans(log_probs, targets, labels)
    return word_spans(spans, [len(w) for w in word_token_ids])
