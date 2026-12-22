"""Output writers: JSON (the CLAUDE.md schema), SRT, WebVTT and Audacity labels.

Subtitle cues are the transcript's segments (pipeline.split_segments: sentence ends,
pauses, max duration / characters), wrapped into lines of at most ``max_line_chars``
visible characters.
"""

from __future__ import annotations

import json
from pathlib import Path

from .pipeline import Transcript, display_len

FORMATS = ("json", "srt", "vtt", "labels")
EXTENSIONS = {"json": ".json", "srt": ".srt", "vtt": ".vtt", "labels": ".labels.txt"}
MAX_LINE_CHARS = 42


def _ts(t: float, sep: str) -> str:
    ms = max(0, int(round(t * 1000)))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def wrap(text: str, max_line_chars: int = MAX_LINE_CHARS) -> list[str]:
    """Split ``text`` into as few lines as possible of at most ``max_line_chars``
    visible characters, balancing line lengths. Words are never broken; a single word
    longer than the limit gets a line of its own."""
    words = text.split()
    if not words:
        return []
    if display_len(text) <= max_line_chars:
        return [" ".join(words)]
    total = display_len(" ".join(words))
    n_lines = -(-total // max_line_chars)
    target = total / n_lines
    lines, cur = [], []
    for w in words:
        if cur and len(lines) < n_lines - 1:
            now = display_len(" ".join(cur))
            after = display_len(" ".join(cur + [w]))
            # break when adding w overshoots the target by more than stopping short does
            # (or would exceed the limit)
            if after > max_line_chars or after - target > target - now:
                lines.append(" ".join(cur)); cur = []
        cur.append(w)
    lines.append(" ".join(cur))
    return lines


def _cues(tr: Transcript):
    for seg in tr.segments:
        if seg.text.strip():
            end = max(seg.end, seg.start + 0.001)  # never a zero-length cue
            yield seg.start, end, seg.text


def to_json(tr: Transcript, include_chunks: bool = False) -> str:
    return json.dumps(tr.to_dict(include_chunks=include_chunks), ensure_ascii=False, indent=2) + "\n"


def to_srt(tr: Transcript, max_line_chars: int = MAX_LINE_CHARS) -> str:
    out = []
    for i, (st, en, text) in enumerate(_cues(tr), 1):
        out.append(f"{i}\n{_ts(st, ',')} --> {_ts(en, ',')}\n" + "\n".join(wrap(text, max_line_chars)) + "\n")
    return "\n".join(out)


def _vtt_escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def to_vtt(tr: Transcript, max_line_chars: int = MAX_LINE_CHARS) -> str:
    out = ["WEBVTT\n"]
    for st, en, text in _cues(tr):
        lines = [_vtt_escape(l) for l in wrap(text, max_line_chars)]
        out.append(f"{_ts(st, '.')} --> {_ts(en, '.')}\n" + "\n".join(lines) + "\n")
    return "\n".join(out)


def to_labels(tr: Transcript) -> str:
    """Audacity label track (File > Import > Labels): one label per word, or per
    segment when there are no word timestamps."""
    items = ([(w.start, w.end, w.word) for w in tr.words] if tr.word_timestamps
             else [(s.start, s.end, s.text) for s in tr.segments])
    return "".join(f"{a:.3f}\t{b:.3f}\t{t}\n" for a, b, t in items)


def render(tr: Transcript, fmt: str, include_chunks: bool = False,
           max_line_chars: int = MAX_LINE_CHARS) -> str:
    if fmt == "json":
        return to_json(tr, include_chunks)
    if fmt == "srt":
        return to_srt(tr, max_line_chars)
    if fmt == "vtt":
        return to_vtt(tr, max_line_chars)
    if fmt == "labels":
        return to_labels(tr)
    raise ValueError(f"unknown format {fmt!r}; expected one of {FORMATS}")


def output_paths(base: str | Path, formats) -> dict[str, Path]:
    """``base`` = output path without extension (e.g. out/dir/clip)."""
    base = Path(base)
    return {f: base.with_name(base.name + EXTENSIONS[f]) for f in formats}


def write_all(tr: Transcript, base: str | Path, formats, include_chunks: bool = False,
              max_line_chars: int = MAX_LINE_CHARS) -> dict[str, Path]:
    paths = output_paths(base, formats)
    for fmt, path in paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")  # atomic: no half-written outputs
        tmp.write_text(render(tr, fmt, include_chunks, max_line_chars), encoding="utf-8")
        tmp.replace(path)
    return paths
