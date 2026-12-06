"""Build a labelled contact sheet from extracted 1 fps frames.
Usage: python scripts/contact_sheet.py <clip-name> <step-seconds> <out.jpg>"""
import sys
from pathlib import Path

import cv2
import numpy as np

name, step, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
files = sorted(Path("work/frames", name).glob("frame_*.jpg"))
tiles = []
for i in range(0, len(files), step):
    img = cv2.imread(str(files[i]))
    h, w = img.shape[:2]
    img = cv2.resize(img[:, int(w * 0.07):int(w * 0.93)], (300, 190))
    cv2.putText(img, f"t={i}", (6, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    tiles.append(img)
cols = 6
while len(tiles) % cols:
    tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)]
cv2.imwrite(out, np.vstack(rows))
print(len(files), "frames,", len(tiles), "tiles")
