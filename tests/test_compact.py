import numpy as np

from indic_ts.compact import compact_pauses


def _tone(segments, total, sr=16000):
    t = np.arange(int(total * sr)) / sr
    w = np.zeros_like(t, dtype=np.float32)
    for a, b in segments:
        m = (t >= a) & (t < b)
        w[m] = 0.5 * np.sin(2 * np.pi * 200 * t[m])
    return w


def test_long_pauses_shortened_short_kept():
    w = _tone([(0.5, 1.0), (2.0, 2.5), (2.6, 3.0)], 4.0)
    c, tm = compact_pauses(w, max_pause_s=0.15, keep_s=0.1)
    # kept: 0.05 lead + 0.5 speech + 0.05 | 0.05 + 0.5 + 0.1 (short pause kept) + 0.4 + 0.05
    assert abs(len(c) / 16000 - 1.7) < 0.02
    assert np.allclose(tm.orig_starts, [0.45, 1.95], atol=0.011)


def test_mapping_identity_inside_pieces_and_junction_sides():
    w = _tone([(0.5, 1.0), (2.0, 2.5)], 3.0)
    c, tm = compact_pauses(w)
    j = tm.comp_starts[1]
    assert abs(tm.to_original(j, "right") - tm.orig_starts[1]) < 1e-9
    assert abs(tm.to_original(j, "left") - (tm.orig_starts[0] + tm.lengths[0])) < 1e-9
    assert abs(tm.to_original(0.3) - (tm.orig_starts[0] + 0.3)) < 1e-9
    # monotone
    ts = np.linspace(0, len(c) / 16000, 200)
    m = [tm.to_original(t, "right") for t in ts]
    assert all(a <= b + 1e-12 for a, b in zip(m, m[1:]))


def test_no_dynamic_range_unchanged():
    w = _tone([(0.0, 2.0)], 2.0)
    c, tm = compact_pauses(w)
    assert len(c) == len(w) and tm.to_original(1.234) == 1.234


def test_map_span_never_straddles_removed_silence():
    w = _tone([(0.5, 1.0), (2.0, 2.5)], 3.0)
    c, tm = compact_pauses(w)
    j = tm.comp_starts[1]
    # mostly after the junction -> clamped to the later piece
    s, e = tm.map_span(j - 0.02, j + 0.3)
    assert abs(s - tm.orig_starts[1]) < 1e-9 and abs(e - (tm.orig_starts[1] + 0.3)) < 1e-9
    # mostly before -> clamped to the earlier piece
    s, e = tm.map_span(j - 0.3, j + 0.02)
    assert abs(e - (tm.orig_starts[0] + tm.lengths[0])) < 1e-9
    # inside one piece -> plain shift
    s, e = tm.map_span(0.1, 0.2)
    assert abs((e - s) - 0.1) < 1e-9


def test_piece_of_original_nearest_side():
    w = _tone([(0.5, 1.0), (2.0, 2.5)], 3.0)
    _, tm = compact_pauses(w)
    assert tm.piece_of_original(0.7) == 0
    assert tm.piece_of_original(2.2) == 1
    assert tm.piece_of_original(1.2) == 0  # in the removed pause, nearer piece 0
    assert tm.piece_of_original(1.8) == 1
