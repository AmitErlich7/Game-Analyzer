"""Estimate how well a pizza was baked from how long it stayed in the oven.

In the recordings the pizza looks the same in the oven and on the cutting board
whatever the bake time, so colour carries no signal. The game's baking score does
follow the time in the oven (about -2 points per second beyond the ideal time),
so the analyzer measures that time and maps it to a score with a line fitted on
labelled bakes (see fit_bake_model).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .layout import SCENE_X, Area, find_game_area
from .stages import stage_signals, classify

# Window (fractions of the scene area) around the first oven slot, where the player
# puts the pizza, and the share of that window the cheese disc must cover.
SLOT_WINDOW = ((0.0, 0.45), (0.05, 0.60))
MIN_DISC = 0.05


def disc_fraction(image: np.ndarray, area: Area | None = None) -> float:
    """Share of the slot window covered by the largest pale-yellow cheese disc."""
    area = area or find_game_area(image)
    scene = area.crop(image, fx=SCENE_X)
    h, w = scene.shape[:2]
    (xa, xb), (ya, yb) = SLOT_WINDOW
    win = scene[int(ya * h):int(yb * h), int(xa * w):int(xb * w)]
    hsv = cv2.cvtColor(win, cv2.COLOR_BGR2HSV)
    mask = ((hsv[..., 0] >= 22) & (hsv[..., 0] <= 34) & (hsv[..., 1] > 40)
            & (hsv[..., 1] < 190) & (hsv[..., 2] > 215)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    best = max((int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n)), default=0)
    return best / float(win.shape[0] * win.shape[1])


def pizza_in_oven(image: np.ndarray, area: Area | None = None) -> bool:
    """True on oven-screen frames that show the cheese disc (the build board has the
    same bright disc, so the stage must be checked too)."""
    area = area or find_game_area(image)
    return classify(stage_signals(image, area)) == "oven" and disc_fraction(image, area) >= MIN_DISC


@dataclass(frozen=True)
class Bake:
    placed: float    # timestamp of the first frame with the pizza in the oven
    removed: float   # timestamp of the first frame after it is gone

    @property
    def duration(self) -> float:
        return self.removed - self.placed


def find_bake(timestamps: list[float], present: list[bool]) -> Bake | None:
    """First run of frames with the pizza present (a single dropped frame is ignored)."""
    start = None
    for i, (t, p) in enumerate(zip(timestamps, present)):
        if p and start is None:
            start = t
        elif not p and start is not None:
            nxt = present[i + 1] if i + 1 < len(present) else False
            if not nxt:
                return Bake(start, t)
    if start is not None:
        return Bake(start, timestamps[-1])
    return None


@dataclass(frozen=True)
class BakeModel:
    """score = intercept + slope * seconds_in_oven, clamped to 0..100."""
    intercept: float
    slope: float

    def predict(self, seconds: float) -> float:
        return float(min(100.0, max(0.0, self.intercept + self.slope * seconds)))

    @property
    def ideal_seconds(self) -> float:
        """Oven time at which the line reaches 100."""
        return (100.0 - self.intercept) / self.slope


def fit_bake_model(durations: list[float], scores: list[float]) -> BakeModel:
    if len(durations) < 2 or len(set(durations)) < 2:
        raise ValueError("need at least two different oven times to fit a line")
    slope, intercept = np.polyfit(durations, scores, 1)
    return BakeModel(float(intercept), float(slope))


# Line fitted on the four orders in the two recordings used to build the analyzer
# (see scripts/eval_bake.py): about -2.2 points per second, 100 at about 21.8 s.
# All four bakes were 22 s or longer, so shorter bakes are extrapolated.
DEFAULT_BAKE_MODEL = BakeModel(intercept=148.5, slope=-2.22)
