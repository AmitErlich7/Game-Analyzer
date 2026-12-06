"""Run the cut analyzer on every cutting-board segment and print it next to the
cutting score the game shows after serving.
Usage: python scripts/eval_cut.py <video> [<video> ...]   (1 fps frames must be in work/frames)"""
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from game_analyzer.cut import final_cut_frame  # noqa: E402
from game_analyzer.frames import extract_frames  # noqa: E402
from game_analyzer.scores import read_serve_results  # noqa: E402
from game_analyzer.stages import classify_frame, smooth, to_segments  # noqa: E402

for video in map(Path, sys.argv[1:]):
    files = sorted((ROOT / "work/frames" / video.stem).glob("frame_*.jpg"))
    imgs = [cv2.imread(str(f)) for f in files]
    segs = to_segments(list(range(len(imgs))), smooth([classify_frame(i) for i in imgs]))
    cuts = [s for s in segs if s.stage == "cut"]
    serves = read_serve_results((i, im) for i, im in enumerate(imgs))
    print(f"{video.name}: {len(cuts)} cutting segments, {len(serves)} serve windows")
    for k, (seg, serve) in enumerate(zip(cuts, serves)):
        start = max(0.0, seg.start - 1)
        fine = extract_frames(video, ROOT / "work/finecut" / video.stem, fps=4, start=start,
                              duration=seg.end - start + 3)
        frames = ((f.timestamp, im) for f in fine
                  if classify_frame(im := cv2.imread(str(f.path))) == "cut")
        final = final_cut_frame(frames)
        if final is None:
            print(f"  order {k + 1}: no finished cuts found; on-screen cutting score {serve.scores.cutting}")
            continue
        t, _, res = final
        lines = ", ".join(f"normal {l.angle:5.1f} deg offset {l.offset * 100:+5.1f}%" for l in res.cuts)
        print(f"  order {k + 1}: final cuts at t={t:.2f}s | {len(res.cuts)} cuts ({lines}) | "
              f"slices {[round(s, 1) for s in res.slice_shares]} | max imbalance {res.max_imbalance:.1f} pts | "
              f"angle error {res.angle_error:.1f} deg | verdict {'EVEN' if res.even else 'UNEVEN'} | "
              f"on-screen cutting score {serve.scores.cutting}")
