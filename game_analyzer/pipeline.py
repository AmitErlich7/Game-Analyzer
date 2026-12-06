"""Whole analysis of one recording: stages -> bake time -> cuts -> game scores."""
from __future__ import annotations

from pathlib import Path

import cv2

from .bake import DEFAULT_BAKE_MODEL, BakeModel, find_bake, pizza_in_oven
from .cut import final_cut_frame
from .frames import Frame, extract_frames
from .report import OrderResult, Report, ScreenScores, Segment
from .scores import OcrUnavailable, ServeResult, read_serve_results
from .stages import classify_frame, smooth, to_segments

MIN_SEGMENT_SECONDS = 5.0   # shorter oven/cut segments are transitions, not orders
FINE_FPS = 4.0              # sampling rate inside the oven and cutting segments


def _read(frame: Frame):
    return cv2.imread(str(frame.path))


def _fine_frames(video: Path, work_dir: Path, name: str, seg_start: float, seg_end: float) -> list[Frame]:
    start = max(0.0, seg_start - 1.0)
    return extract_frames(video, work_dir / "fine" / name, fps=FINE_FPS, start=start,
                          duration=seg_end - start + 3.0)


def analyse_video(video: Path, source: str, work_dir: Path, fps: float = 1.0,
                  start: float = 0.0, duration: float | None = None,
                  model: BakeModel = DEFAULT_BAKE_MODEL,
                  read_game_scores: bool = True) -> Report:
    frames = extract_frames(video, work_dir / "frames" / video.stem, fps=fps,
                            start=start, duration=duration)
    report = Report(recording=video.name, source=source, frames_analysed=len(frames),
                    bake_model={"intercept": model.intercept, "slope": model.slope})
    if not frames:
        report.notes.append("no frames could be extracted")
        return report

    labels = smooth([classify_frame(_read(f)) for f in frames])
    stamps = [f.timestamp for f in frames]
    segments = to_segments(stamps, labels)
    report.segments = [Segment(s.stage, s.start, s.end) for s in segments]

    serves: list[ServeResult] = []
    if read_game_scores:
        try:
            serves = read_serve_results((f.timestamp, _read(f)) for f in frames)
        except OcrUnavailable as exc:
            report.notes.append(f"game scores not read: {exc}")

    ovens = [s for s in segments if s.stage == "oven" and s.end - s.start >= MIN_SEGMENT_SECONDS]
    cuts = [s for s in segments if s.stage == "cut" and s.end - s.start >= MIN_SEGMENT_SECONDS]
    for k, oven in enumerate(ovens):
        order = OrderResult(order_index=k + 1)
        fine = _fine_frames(video, work_dir, f"{video.stem}_oven{k + 1}", oven.start, oven.end)
        bake = find_bake([f.timestamp for f in fine], [pizza_in_oven(_read(f)) for f in fine])
        if bake is not None:
            order.oven_placed, order.oven_removed = bake.placed, bake.removed
            order.oven_seconds = bake.duration
            order.predicted_baking = round(model.predict(bake.duration))

        cut = next((c for c in cuts if c.start >= oven.end - 1.0), None)
        if cut is not None:
            cfine = _fine_frames(video, work_dir, f"{video.stem}_cut{k + 1}", cut.start, cut.end)
            on_board = ((f.timestamp, im) for f in cfine
                        if classify_frame(im := _read(f)) == "cut")
            final = final_cut_frame(on_board)
            if final is not None:
                t, _, res = final
                order.cut_checked_at = t
                order.cut_count = len(res.cuts)
                order.cut_slice_shares = [round(s, 1) for s in res.slice_shares]
                order.cut_max_imbalance = round(res.max_imbalance, 1)
                order.cut_angle_error = None if res.angle_error is None else round(res.angle_error, 1)
                order.cut_even = res.even
            serve_from = cut.end - 1.0
        else:
            serve_from = oven.end
        serve = next((s for s in serves if s.start >= serve_from), None)
        if serve is not None:
            sc = serve.scores
            order.screen_scores = ScreenScores(sc.waiting, sc.topping, sc.baking, sc.cutting,
                                               serve.start, serve.end)
        report.orders.append(order)
    if not ovens:
        report.notes.append("no oven segment found: is this Papa's Pizzeria gameplay?")
    return report
