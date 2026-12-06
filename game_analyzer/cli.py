"""Command line entry point: python -m game_analyzer <video file or link>."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .frames import FrameError
from .pipeline import analyse_video
from .report import Report
from .source import SUPPORTED_EXTENSIONS, SourceError, resolve_source

EPILOG = (
    "Input: a local video file (" + ", ".join(sorted(SUPPORTED_EXTENSIONS)) + ") or a "
    "direct http(s) link to one of those video files. Links are downloaded to "
    "--work-dir/downloads. Use --start and --duration to analyse an excerpt. "
    "Reading the game's own scores needs Windows (built-in OCR); use --no-game-scores "
    "elsewhere. Requires ffmpeg on PATH."
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="game_analyzer",
        description="Analyse Papa's Pizzeria gameplay: how long was each pizza baked and "
                    "how evenly was it cut? Results are checked against the scores the "
                    "game shows after each order.",
        epilog=EPILOG)
    p.add_argument("input", help="local video file or link")
    p.add_argument("--fps", type=float, default=1.0, help="frames per second for stage detection")
    p.add_argument("--start", type=float, default=0.0, help="excerpt start (seconds)")
    p.add_argument("--duration", type=float, default=None, help="excerpt length (seconds)")
    p.add_argument("--work-dir", type=Path, default=Path("work"), help="scratch folder")
    p.add_argument("--output", type=Path, default=None, help="report JSON path")
    p.add_argument("--no-game-scores", action="store_true",
                   help="do not read the game's on-screen scores (no OCR needed)")
    return p


def _mmss(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    return f"{int(seconds // 60)}:{seconds % 60:05.2f}"


def print_summary(report: Report) -> None:
    print(f"{report.recording}: {report.frames_analysed} frames, {len(report.orders)} order(s)")
    for o in report.orders:
        print(f"  Order {o.order_index}")
        if o.oven_seconds is not None:
            line = (f"    baking : in oven {_mmss(o.oven_placed)} -> {_mmss(o.oven_removed)} "
                    f"({o.oven_seconds:.1f} s), predicted score {o.predicted_baking}")
            if o.screen_scores:
                line += f" | game showed {o.screen_scores.baking}"
            print(line)
        if o.cut_count is not None:
            line = (f"    cutting: {o.cut_count} cuts measured at {_mmss(o.cut_checked_at)}, "
                    f"slices {o.cut_slice_shares}, "
                    f"{'even' if o.cut_even else 'UNEVEN'}")
            if o.screen_scores:
                line += f" | game showed {o.screen_scores.cutting}"
            print(line)
        if o.screen_scores:
            s = o.screen_scores
            print(f"    game scores (waiting/topping/baking/cutting) at {_mmss(s.first_seen)}: "
                  f"{s.waiting}/{s.topping}/{s.baking}/{s.cutting}")
    for note in report.notes:
        print(f"  note: {note}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        video = resolve_source(args.input, args.work_dir / "downloads")
        report = analyse_video(video, args.input, args.work_dir, fps=args.fps,
                               start=args.start, duration=args.duration,
                               read_game_scores=not args.no_game_scores)
    except (SourceError, FrameError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    out = args.output or args.work_dir / "reports" / f"{video.stem}.json"
    report.save(out)
    print_summary(report)
    print(f"report written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
