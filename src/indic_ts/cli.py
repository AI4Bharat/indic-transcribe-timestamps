"""indic-ts: word and segment timestamps for Indic-Transcribe-Core transcripts.

    indic-ts audio.wav --lang hi --out out/ --formats json,srt,vtt
    indic-ts recordings/ --lang ta --out out/ --recursive          # batch over a folder

Models are loaded once per run. In batch mode a file whose outputs all exist is skipped
(use --overwrite to redo it), and a failing file is reported without stopping the rest;
the exit status is 1 if any file failed.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
import warnings
from pathlib import Path

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".aac", ".webm", ".mp4", ".wma"}
LOW_CONFIDENCE = 0.5  # exp(score) below this counts as low confidence in the summary


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def build_parser() -> argparse.ArgumentParser:
    from .langs import HEAD_SCRIPT, ITC_LANGS, ITC_NO_PROMPT
    from .writers import FORMATS, MAX_LINE_CHARS

    usable = [l for l in ITC_LANGS if l not in ITC_NO_PROMPT]
    p = argparse.ArgumentParser(
        prog="indic-ts", description=__doc__.split("\n\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("inputs", nargs="+", metavar="INPUT", help="audio files and/or folders")
    p.add_argument("--lang", required=True, metavar="LANG",
                   help=f"language spoken in the audio (always explicit; no auto-detection). "
                        f"One of: {' '.join(usable)}")
    p.add_argument("--out", default="out", help="output folder")
    p.add_argument("--formats", default="json,srt,vtt",
                   help=f"comma-separated, from: {','.join(FORMATS)} "
                        "(labels = Audacity label track, one label per word)")
    p.add_argument("--aligner-lang", choices=sorted(HEAD_SCRIPT), metavar="HEAD",
                   help="force an IndicConformer head (default: chosen from --lang and the "
                        "transcript; the output is marked approximate if it differs from --lang)")
    p.add_argument("--recursive", action="store_true", help="also search subfolders of folder inputs")
    p.add_argument("--overwrite", action="store_true", help="redo files whose outputs already exist")
    p.add_argument("--max-segment-duration", type=float, default=7.0, metavar="S",
                   help="longest segment / subtitle cue, seconds")
    p.add_argument("--max-segment-chars", type=int, default=84, metavar="N",
                   help="most visible characters per segment / cue")
    p.add_argument("--segment-pause", type=float, default=0.5, metavar="S",
                   help="a pause at least this long always ends a segment")
    p.add_argument("--max-line-chars", type=int, default=MAX_LINE_CHARS, metavar="N",
                   help="subtitle line width (srt, vtt)")
    p.add_argument("--include-chunks", action="store_true",
                   help="add per-chunk debug info to the JSON")
    p.add_argument("--device", help="torch device, e.g. cuda or cuda:1; unset = cuda if available")
    p.add_argument("--aligner-backend", choices=("nemo", "onnx"), default="nemo",
                   help="IndicConformer runtime: nemo (vendored NeMo encoder, PyTorch; default) or "
                        "onnx (the Hugging Face repo's ONNX graphs, onnxruntime, fp32)")
    p.add_argument("--aligner-dtype", choices=("fp16", "fp32"), default="fp16",
                   help="precision of the nemo backend (default fp16; GPU only)")
    return p


def collect_inputs(inputs: list[str], out_dir: Path, recursive: bool) -> list[tuple[Path, Path]]:
    """[(audio file, output base path without extension)]. A file given directly goes
    to out/<stem>; files found in a folder keep their path relative to that folder."""
    pairs: list[tuple[Path, Path]] = []
    for item in inputs:
        src = Path(item)
        if src.is_dir():
            it = src.rglob("*") if recursive else src.glob("*")
            found = sorted(f for f in it if f.is_file() and f.suffix.lower() in AUDIO_EXTS)
            if not found:
                _log(f"warning: no audio files in {src}{'' if recursive else ' (try --recursive)'}")
            pairs += [(f, out_dir / f.relative_to(src).with_suffix("")) for f in found]
        elif src.is_file():
            pairs.append((src, out_dir / src.stem))
        else:
            raise SystemExit(f"indic-ts: error: no such file or folder: {src}")
    seen: dict[Path, Path] = {}
    for src, base in pairs:
        if base in seen and seen[base].resolve() != src.resolve():
            raise SystemExit(f"indic-ts: error: {seen[base]} and {src} would both write {base}.*; "
                             "pass them separately with different --out folders")
        seen[base] = src
    # the same file given twice: keep it once
    return list({base: (src, base) for src, base in pairs}.values())


def _quiet() -> None:
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning, module="onnxruntime")
    try:
        from transformers.utils import logging as hf_logging
        hf_logging.disable_progress_bar()
        hf_logging.set_verbosity_error()
    except Exception:
        pass


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    from .langs import ITC_LANGS, ITC_NO_PROMPT
    from .writers import FORMATS, output_paths, write_all

    if args.lang in ITC_NO_PROMPT:
        parser.error(f"--lang {args.lang}: Indic-Transcribe-Core lists it, but the shipped "
                     f"checkpoint has no prompt token for it, so it cannot transcribe it")
    if args.lang not in ITC_LANGS:
        parser.error(f"--lang {args.lang}: unknown; see --help for the list")
    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    bad = [f for f in formats if f not in FORMATS]
    if bad or not formats:
        parser.error(f"--formats: unknown {bad or 'empty'}; choose from {','.join(FORMATS)}")
    formats = list(dict.fromkeys(formats))
    out_dir = Path(args.out)
    jobs = collect_inputs(args.inputs, out_dir, args.recursive)
    if not jobs:
        _log("indic-ts: nothing to do (no audio files found)")
        return 1
    todo = [(s, b) for s, b in jobs
            if args.overwrite or not all(p.exists() for p in output_paths(b, formats).values())]
    if len(todo) < len(jobs):
        _log(f"skipping {len(jobs) - len(todo)} file(s) whose outputs exist (--overwrite to redo)")
    if not todo:
        return 0

    _quiet()
    from .pipeline import Pipeline, SegmentOptions

    t0 = time.time()
    _log("loading models ...")
    pipe = Pipeline(device=args.device, aligner_backend=args.aligner_backend,
                    aligner_dtype=args.aligner_dtype, segment_options=SegmentOptions(
        max_duration=args.max_segment_duration, max_chars=args.max_segment_chars,
        pause_s=args.segment_pause))
    _log(f"models loaded in {time.time() - t0:.1f} s")

    failed = 0
    for i, (src, base) in enumerate(todo, 1):
        t0 = time.time()
        try:
            tr = pipe.run(src, args.lang, aligner_lang=args.aligner_lang)
            paths = write_all(tr, base, formats, include_chunks=args.include_chunks,
                              max_line_chars=args.max_line_chars)
        except Exception as e:  # report and go on with the next file
            failed += 1
            _log(f"[{i}/{len(todo)}] {src}: FAILED: {type(e).__name__}: {e}")
            continue
        dt = time.time() - t0
        words = tr.words
        if tr.word_timestamps:
            n_int = sum(w.interpolated for w in words)
            n_low = sum(w.score is not None and math.exp(w.score) < LOW_CONFIDENCE for w in words)
            detail = f"{len(words)} words ({n_int} interpolated, {n_low} low-confidence)"
        else:
            detail = "segment times only (no word timestamps for this language)"
        head = (f"aligner {tr.aligner_lang}{' (approximate)' if tr.approximate else ''}"
                if tr.word_timestamps else "no aligner")
        _log(f"[{i}/{len(todo)}] {src}: {tr.duration:.1f} s audio, {len(tr.segments)} segments, "
             f"{detail}, {head}; {dt:.1f} s ({tr.duration / max(dt, 1e-9):.0f}x real time) "
             f"-> {base}{{{','.join(p.name[len(base.name):] for p in paths.values())}}}")
    if failed:
        _log(f"{failed} of {len(todo)} file(s) failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
