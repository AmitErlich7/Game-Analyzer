"""Score the stage rules against hand labels. Usage: python scripts/eval_stages.py"""
import sys
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from game_analyzer.stages import classify_frame, read_labels  # noqa: E402

total = right = 0
for name in ("first-game-clip", "second-game-clip"):
    confusion = Counter()
    ok = n = 0
    for t, lab in read_labels(ROOT / "labels" / f"{name}.csv"):
        img = cv2.imread(str(ROOT / "work/frames" / name / f"frame_{int(t) + 1:06d}.jpg"))
        pred = classify_frame(img)
        n += 1
        ok += pred == lab
        if pred != lab:
            confusion[(lab, pred)] += 1
            print(f"  {name} t={t:.0f}: labelled {lab}, got {pred}")
    print(f"{name}: {ok}/{n}")
    total += n
    right += ok
print(f"overall {right}/{total}")
