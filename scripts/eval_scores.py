"""Read the score tiles of every serve window and compare with the values read by eye.
Usage: python scripts/eval_scores.py"""
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from game_analyzer.scores import find_tiles, read_scores, vote_scores  # noqa: E402

# waiting, topping, baking, cutting as shown on screen (read by eye from the recordings)
TRUTH = {
    "first-game-clip": [(100, 100, 84, 100), (97, 100, 56, 97)],
    "second-game-clip": [(100, 100, 94, 99), (100, 100, 98, 100)],
}

ok = total = 0
for name, expected in TRUTH.items():
    files = sorted((ROOT / "work/frames" / name).glob("frame_*.jpg"))
    windows, current = [], []
    for i, f in enumerate(files):
        img = cv2.imread(str(f))
        boxes, _ = find_tiles(img)
        if boxes is not None:
            r = read_scores(img)
            if r:
                current.append((i, r))
        elif current:
            windows.append(current)
            current = []
    if current:
        windows.append(current)
    print(name, "serve windows:", len(windows))
    for k, win in enumerate(windows):
        got = vote_scores([r for _, r in win])
        want = expected[k] if k < len(expected) else None
        good = got is not None and got.as_tuple() == want
        ok += good
        total += 1
        print(f"  t={win[0][0]}-{win[-1][0]}s frames read={len(win)} voted={got.as_tuple() if got else None} "
              f"expected={want} {'OK' if good else 'MISMATCH'}")
print(f"{ok}/{total} serve windows correct")
