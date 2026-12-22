import numpy as np
import pytest

from indic_ts.align import (
    AlignmentError,
    align_words,
    forced_align,
    min_frames_needed,
    token_spans,
)

BLANK = 0
V = 6


def make_log_probs(path, peak=0.95, V=V):
    """Log-probs where each frame strongly prefers the label in ``path``."""
    T = len(path)
    p = np.full((T, V), (1 - peak) / (V - 1))
    p[np.arange(T), path] = peak
    return np.log(p)


def test_simple_path_with_leading_trailing_blanks():
    # frames: _ _ 1 1 _ 2 2 2 _ _
    path = [0, 0, 1, 1, 0, 2, 2, 2, 0, 0]
    lp = make_log_probs(path)
    labels, score = forced_align(lp, [1, 2], BLANK)
    assert labels.tolist() == [-1, -1, 0, 0, -1, 1, 1, 1, -1, -1]
    assert np.isfinite(score)
    spans = token_spans(lp, [1, 2], labels)
    assert [(s.start, s.end) for s in spans] == [(2, 4), (5, 8)]


def test_repeated_tokens_need_blank_between():
    # target 3 3: the two must be separated by a blank frame
    path = [0, 3, 3, 0, 3, 0]
    lp = make_log_probs(path)
    labels, _ = forced_align(lp, [3, 3], BLANK)
    assert labels.tolist() == [-1, 0, 0, -1, 1, -1]


def test_repeated_tokens_forced_split_without_blank_evidence():
    # Model emits "3" on 3 frames with no blank; alignment of [3, 3] must still
    # insert a blank somewhere, and each token must get at least one frame.
    path = [3, 3, 3]
    lp = make_log_probs(path)
    labels, _ = forced_align(lp, [3, 3], BLANK)
    assert labels.tolist() == [0, -1, 1]


def test_no_blanks_at_all():
    path = [1, 2, 3]
    lp = make_log_probs(path)
    labels, _ = forced_align(lp, [1, 2, 3], BLANK)
    assert labels.tolist() == [0, 1, 2]


def test_too_few_frames_raises():
    lp = make_log_probs([1, 1])
    assert min_frames_needed([1, 1]) == 3
    with pytest.raises(AlignmentError):
        forced_align(lp, [1, 1], BLANK)


def test_blank_in_targets_rejected():
    with pytest.raises(ValueError):
        forced_align(make_log_probs([0, 1]), [0, 1], BLANK)


def test_empty_targets_all_blank():
    lp = make_log_probs([0, 0, 0])
    labels, _ = forced_align(lp, [], BLANK)
    assert labels.tolist() == [-1, -1, -1]


def test_alignment_follows_evidence_not_uniform():
    # Target is forced even when the model prefers other tokens on some frames.
    path = [0, 1, 5, 5, 0, 2, 0]  # 5 is not in the target
    lp = make_log_probs(path)
    labels, _ = forced_align(lp, [1, 2], BLANK)
    spans = token_spans(lp, [1, 2], labels)
    assert spans[0].start == 1 and spans[1].start <= 5 <= spans[1].end - 1


def test_word_grouping_and_monotonic():
    # word A = [1, 2], word B = [3], word C = [4, 4]
    path = [0, 1, 2, 2, 0, 0, 3, 0, 4, 0, 4, 4, 0]
    lp = make_log_probs(path)
    words = align_words(lp, [[1, 2], [3], [4, 4]], BLANK)
    assert [(w.start, w.end) for w in words] == [(1, 4), (6, 7), (8, 12)]
    for a, b in zip(words, words[1:]):
        assert a.end <= b.start
    assert all(w.score <= 0 for w in words)


def test_matches_brute_force_on_random_inputs():
    """Viterbi path score must equal the best score over all valid CTC paths."""
    import itertools

    rng = np.random.default_rng(0)

    def collapse(p):
        out, prev = [], None
        for x in p:
            if x != prev and x != BLANK:
                out.append(x)
            prev = x
        return out

    for _ in range(20):
        T, Vs = 5, 3
        lp = np.log(rng.dirichlet(np.ones(Vs), size=T))
        target = [1, 1] if rng.random() < 0.5 else [1, 2]
        best = max(
            sum(lp[t, p[t]] for t in range(T))
            for p in itertools.product(range(Vs), repeat=T)
            if collapse(p) == target
        )
        _, score = forced_align(lp, target, BLANK)
        assert score == pytest.approx(best)


def test_allowed_mask_forces_token_into_range():
    # evidence puts token 1 at frame 1, but it is only allowed on frames 4-5
    path = [0, 1, 0, 0, 0, 0, 2, 0]
    lp = make_log_probs(path)
    words = align_words(lp, [[1], [2]], BLANK, word_frame_ranges=[(4, 6), None])
    assert 4 <= words[0].start and words[0].end <= 6
    assert words[1].start >= words[0].end


def test_allowed_mask_infeasible_raises():
    lp = make_log_probs([0, 1, 2, 0])
    with pytest.raises(AlignmentError):
        align_words(lp, [[1], [2]], BLANK, word_frame_ranges=[(3, 4), (0, 1)])


def test_soft_range_penalty_allows_overflow_when_needed():
    # word 1 ([1, 2]) is assigned to frames 0-1 only... but word 0 also wants them
    lp = make_log_probs([1, 2, 3, 0, 0, 0])
    with pytest.raises(AlignmentError):
        align_words(lp, [[1, 2], [3]], BLANK, word_frame_ranges=[(0, 1), (0, 1)])
    words = align_words(lp, [[1, 2], [3]], BLANK, word_frame_ranges=[(0, 1), (0, 1)],
                        range_penalty=-30.0)
    assert words[0].start == 0 and words[1].start >= words[0].end
