import json

import pytest

from indic_ts.cli import collect_inputs, main
from indic_ts.pipeline import (Segment, SegmentOptions, Transcript, WordTiming, display_len,
                               split_segments)
from indic_ts.writers import _ts, output_paths, to_json, to_labels, to_srt, to_vtt, wrap, write_all


def W(word, a, b, score=-0.1):
    return WordTiming(word, a, b, score, False)


def make_tr(words, opts=None, aligner="hi"):
    segs = [Segment(g[0].start, g[-1].end, " ".join(w.word for w in g), g)
            for g in split_segments(words, opts)]
    return Transcript("x.wav", 30.0, "hi", aligner, False, " ".join(w.word for w in words), segs)


# --- segmentation -------------------------------------------------------------

def test_split_at_sentence_end_and_pause():
    ws = [W("एक", 0, .3), W("दो।", .4, .7), W("तीन", .8, 1.0), W("चार", 1.8, 2.0), W("पाँच", 2.1, 2.3)]
    groups = split_segments(ws)
    assert [[w.word for w in g] for g in groups] == [["एक", "दो।"], ["तीन"], ["चार", "पाँच"]]


def test_split_long_segment_prefers_pause_and_respects_limits():
    # 20 words, 0.5 s each, continuous except one 0.3 s gap after word 12
    ws, t = [], 0.0
    for i in range(20):
        if i == 13:
            t += 0.3
        ws.append(W(f"शब्द{i}", t, t + 0.5)); t += 0.5
    opts = SegmentOptions(max_duration=7.0, max_chars=1000, pause_s=0.5)
    groups = split_segments(ws, opts)
    assert sum(len(g) for g in groups) == 20
    assert all(g[-1].end - g[0].start <= 7.0 for g in groups)
    assert groups[0][-1].word == "शब्द12"  # split at the pause, not mid-run
    # character limit
    groups = split_segments(ws, SegmentOptions(max_duration=100, max_chars=30, pause_s=5))
    assert all(display_len(" ".join(w.word for w in g)) <= 30 for g in groups)
    assert [w for g in groups for w in g] == ws  # order and completeness


def test_single_long_word_is_its_own_segment():
    ws = [W("क" * 200, 0, 10)]
    assert split_segments(ws, SegmentOptions(max_duration=1, max_chars=10)) == [ws]


def test_display_len_ignores_combining_marks():
    assert display_len("क्ष") == 2  # virama is non-spacing
    assert display_len("नमस्ते") < len("नमस्ते")


# --- writers ------------------------------------------------------------------

def test_timestamp_format():
    assert _ts(3725.0456, ",") == "01:02:05,046"
    assert _ts(0, ".") == "00:00:00.000"
    assert _ts(-0.001, ".") == "00:00:00.000"


def test_wrap():
    assert wrap("छोटा वाक्य", 42) == ["छोटा वाक्य"]
    text = " ".join(["शब्द"] * 20)
    lines = wrap(text, 42)
    assert len(lines) == 2 and " ".join(lines) == text
    assert all(display_len(l) <= 42 for l in lines)
    assert abs(display_len(lines[0]) - display_len(lines[1])) <= 6  # balanced


def test_srt_vtt_labels_json():
    ws = [W("नमस्ते", 0.42, 0.91), W("दुनिया।", 1.0, 1.5), W("<b>&", 3.0, 3.4)]
    tr = make_tr(ws)
    srt = to_srt(tr)
    assert srt.startswith("1\n00:00:00,420 --> 00:00:01,500\nनमस्ते दुनिया।\n\n2\n00:00:03,000")
    vtt = to_vtt(tr)
    assert vtt.startswith("WEBVTT\n\n00:00:00.420 --> 00:00:01.500\n")
    assert "&lt;b&gt;&amp;" in vtt and "<b>" not in vtt
    assert to_labels(tr).splitlines()[0] == "0.420\t0.910\tनमस्ते"
    d = json.loads(to_json(tr))
    assert d["text"] == "नमस्ते दुनिया। <b>&" and d["word_timestamps"] is True
    assert [w["word"] for s in d["segments"] for w in s["words"]] == d["text"].split()


def test_no_word_timestamps_outputs():
    tr = Transcript("x.wav", 10, "en", None, False, "hello there",
                    [Segment(0.5, 4.0, "hello there", [])])
    assert "hello there" in to_srt(tr)
    assert to_labels(tr) == "0.500\t4.000\thello there\n"
    assert json.loads(to_json(tr))["word_timestamps"] is False


def test_empty_transcript():
    tr = Transcript("x.wav", 10, "hi", "hi", False, "", [])
    assert to_srt(tr) == "" and to_vtt(tr) == "WEBVTT\n" and to_labels(tr) == ""


def test_write_all(tmp_path):
    tr = make_tr([W("नमस्ते", 0.4, 0.9)])
    paths = write_all(tr, tmp_path / "sub" / "clip.v1", ["json", "srt", "vtt", "labels"])
    assert sorted(p.name for p in paths.values()) == \
        ["clip.v1.json", "clip.v1.labels.txt", "clip.v1.srt", "clip.v1.vtt"]
    assert all(p.exists() for p in paths.values())
    assert not list(tmp_path.rglob("*.tmp"))


# --- CLI (no models) -----------------------------------------------------------

def test_collect_inputs(tmp_path):
    d = tmp_path / "in"
    (d / "sub").mkdir(parents=True)
    for f in ("a.wav", "b.mp3", "notes.txt", "sub/c.flac"):
        (d / f).write_bytes(b"")
    out = tmp_path / "out"
    flat = collect_inputs([str(d)], out, recursive=False)
    assert [(s.name, b) for s, b in flat] == [("a.wav", out / "a"), ("b.mp3", out / "b")]
    rec = collect_inputs([str(d)], out, recursive=True)
    assert (d / "sub/c.flac", out / "sub/c") in rec
    # the same file twice is kept once; two files with the same stem is an error
    assert len(collect_inputs([str(d / "a.wav"), str(d / "a.wav")], out, False)) == 1
    (tmp_path / "a.wav").write_bytes(b"")
    with pytest.raises(SystemExit):
        collect_inputs([str(d / "a.wav"), str(tmp_path / "a.wav")], out, False)
    with pytest.raises(SystemExit):
        collect_inputs([str(tmp_path / "missing.wav")], out, False)


def test_cli_skips_existing_outputs_without_loading_models(tmp_path, capsys):
    (tmp_path / "a.wav").write_bytes(b"")
    out = tmp_path / "out"
    for p in output_paths(out / "a", ["json", "srt"]).values():
        p.parent.mkdir(parents=True, exist_ok=True); p.write_text("x")
    assert main([str(tmp_path / "a.wav"), "--lang", "hi", "--out", str(out), "--formats", "json,srt"]) == 0
    assert "skipping 1" in capsys.readouterr().err


@pytest.mark.parametrize("argv", [["x.wav", "--lang", "bgc"], ["x.wav", "--lang", "xx"],
                                  ["x.wav", "--lang", "hi", "--formats", "docx"]])
def test_cli_rejects_bad_arguments(argv):
    with pytest.raises(SystemExit) as e:
        main(argv)
    assert e.value.code == 2
