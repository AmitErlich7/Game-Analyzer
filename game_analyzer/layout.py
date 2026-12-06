"""Locate the game area inside a recording (screen recordings add black bars)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Fractions of the game area (measured on 2130x1366 recordings).
SCENE_X = (0.0, 0.73)      # left part: customer scene, build board, oven, cutting board
TICKET_X = (0.75, 0.98)    # right part: order ticket
TICKET_Y = (0.20, 0.85)


@dataclass(frozen=True)
class Area:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    def crop(self, image: np.ndarray, fx=(0.0, 1.0), fy=(0.0, 1.0)) -> np.ndarray:
        """Crop `image` to a sub-region given as fractions of this area."""
        xa = self.x0 + int(fx[0] * self.width)
        xb = self.x0 + int(fx[1] * self.width)
        ya = self.y0 + int(fy[0] * self.height)
        yb = self.y0 + int(fy[1] * self.height)
        return image[ya:yb, xa:xb]


def _longest_run(mask: np.ndarray) -> tuple[int, int]:
    """(start, end) of the longest run of True values, end exclusive."""
    best = (0, 0)
    start = None
    for i, on in enumerate(list(mask) + [False]):
        if on and start is None:
            start = i
        elif not on and start is not None:
            if i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    return best


def find_game_area(image: np.ndarray, threshold: int = 25) -> Area:
    """Bounding box of the game: the longest run of bright columns and rows.

    Using runs (not min/max) ignores thin bright border lines at the frame edge.
    """
    bright = image.max(axis=2) > threshold
    x0, x1 = _longest_run(bright.mean(axis=0) > 0.5)
    y0, y1 = _longest_run(bright.mean(axis=1) > 0.5)
    if x1 <= x0 or y1 <= y0:
        return Area(0, 0, image.shape[1], image.shape[0])
    return Area(x0, y0, x1, y1)
