"""Command line entry point: python -m game_analyzer <video file or link>."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .frames import FrameError, extract_frames
from .report import Report
from .source import SUPPORTED_EXTENSIONS, SourceError, resolve_source

EPILOG = (
    "Input: a local video file (" + ", ".join(sorted(SUPPORTED_EXTENSIONS)) + ") or an "
    "direct http(s) link to one of those video files. Links are downloaded to "
    "--work-dir/downloads. Use --start and --duration to analyse an excerpt."
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="game_analyzer",
        description="Analyse Papa's Pizzeria gameplay: did the player make the "
                    "pizza the customer ordered?",
        epilog=EPILOG)
    p.add_argument("input", help="local video file or link")
    p.add_argument("--fps", type=float, default=1.0, help="frames per second to sample")
    p.add_argument("--start", type=float, default=0.0, help="excerpt start (seconds)")
    p.add_argument("--duration", type=float, default=None, help="excerpt length (seconds)")
    p.add_argument("--work-dir", type=Path, default=Path("work"), help="scratch folder")
    p.add_argument("--output", type=Path, default=None, help="report JSON path")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        video = resolve_source(args.input, args.work_dir / "downloads")
        frames = extract_frames(video, args.work_dir / "frames" / video.stem,
                                fps=args.fps, start=args.start, duration=args.duration)
    except (SourceError, FrameError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    report = Report(recording=video.name, source=args.input, frames_analysed=len(frames))
    out = args.output or args.work_dir / "reports" / f"{video.stem}.json"
    report.save(out)
    print(f"{video.name}: {len(frames)} frames sampled, report written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
