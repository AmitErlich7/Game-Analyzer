"""Measure oven time per order, pair it with the on-screen baking score, and check how
well a line fitted on the other orders predicts each score (leave-one-out).
Usage: python scripts/eval_bake.py <video> [<video> ...]   (1 fps frames must be in work/frames)"""
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from game_analyzer.bake import find_bake, fit_bake_model, pizza_in_oven  # noqa: E402
from game_analyzer.frames import extract_frames  # noqa: E402
from game_analyzer.scores import read_serve_results  # noqa: E402
from game_analyzer.stages import classify_frame, smooth, to_segments  # noqa: E402

orders = []  # (clip, oven_duration, baking_score)
for video in sys.argv[1:]:
    video = Path(video)
    files = sorted((ROOT / "work/frames" / video.stem).glob("frame_*.jpg"))
    imgs = [cv2.imread(str(f)) for f in files]
    labels = smooth([classify_frame(i) for i in imgs])
    segs = to_segments(list(range(len(imgs))), labels)
    ovens = [s for s in segs if s.stage == "oven" and s.end - s.start >= 5]
    serves = read_serve_results((i, im) for i, im in enumerate(imgs))
    print(f"{video.name}: {len(ovens)} oven segments, {len(serves)} serve windows")
    for k, (seg, serve) in enumerate(zip(ovens, serves)):
        start = max(0.0, seg.start - 1)
        fine = extract_frames(video, ROOT / "work/fine" / video.stem, fps=4, start=start,
                              duration=seg.end - start + 3)
        present = [pizza_in_oven(cv2.imread(str(f.path))) for f in fine]
        bake = find_bake([f.timestamp for f in fine], present)
        print(f"  order {k + 1}: in oven {bake.placed:.2f}s -> {bake.removed:.2f}s = {bake.duration:.2f}s, "
              f"baking score on screen {serve.scores.baking}")
        orders.append((video.stem, bake.duration, serve.scores.baking))

print()
if len(orders) >= 3:
    full = fit_bake_model([o[1] for o in orders], [o[2] for o in orders])
    print(f"line fitted on all {len(orders)} orders: score = {full.intercept:.1f} {full.slope:+.2f} * seconds "
          f"(reaches 100 at {full.ideal_seconds:.1f}s)")
    errs = []
    for i, (clip, dur, score) in enumerate(orders):
        rest = [o for j, o in enumerate(orders) if j != i]
        m = fit_bake_model([o[1] for o in rest], [o[2] for o in rest])
        pred = m.predict(dur)
        errs.append(abs(pred - score))
        print(f"  leave-one-out {clip} {dur:.1f}s: predicted {pred:.0f}, on screen {score}, error {abs(pred - score):.1f}")
    print(f"mean absolute error {sum(errs) / len(errs):.1f} points")
