"""Label each sampled frame with the station the player is at.

Stages:
  scene  customer counter (taking the order, serving, waiting between customers)
  build  topping board          oven  baking station
  cut    cutting board          end   day-end screens (no station buttons)

The rules use colours that are the same for every recording of the game:
a dark grill fills the oven screen, a tan board fills the build screen, a blue
"Finish Order" button appears while cutting, and the round station buttons at
the top right disappear on the end screens.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .layout import SCENE_X, Area, find_game_area

STAGES = ("scene", "build", "oven", "cut", "end")

# Thresholds measured on two 2130x1366 recordings (see labels/ and scripts/eval_stages.py).
DARK_OVEN = 0.30     # share of dark pixels in the scene area
TAN_BUILD = 0.40     # share of tan board pixels in the scene area
BLUE_CUT = 0.08      # share of blue button pixels in the panel footer
BUTTONS_END = 0.01   # share of blue station-button pixels; below this -> end screen

PANEL_FOOTER = ((0.75, 0.98), (0.78, 0.95))
STATION_BUTTONS = ((0.74, 0.98), (0.0, 0.14))


@dataclass(frozen=True)
class StageSignals:
    dark: float
    tan: float
    blue_footer: float
    blue_buttons: float


def _blue(hsv: np.ndarray, min_v: int = 120) -> float:
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return float(((h >= 100) & (h <= 125) & (s > 150) & (v > min_v)).mean())


def stage_signals(image: np.ndarray, area: Area | None = None) -> StageSignals:
    area = area or find_game_area(image)
    scene = cv2.cvtColor(area.crop(image, fx=SCENE_X), cv2.COLOR_BGR2HSV)
    h, s, v = scene[..., 0], scene[..., 1], scene[..., 2]
    dark = float((v < 90).mean())
    tan = float(((h >= 8) & (h <= 22) & (s > 60) & (s < 170) & (v > 120)).mean())
    footer = cv2.cvtColor(area.crop(image, *PANEL_FOOTER), cv2.COLOR_BGR2HSV)
    buttons = cv2.cvtColor(area.crop(image, *STATION_BUTTONS), cv2.COLOR_BGR2HSV)
    return StageSignals(dark, tan, _blue(footer), _blue(buttons))


def classify(sig: StageSignals) -> str:
    if sig.blue_buttons < BUTTONS_END:
        return "end"
    if sig.blue_footer > BLUE_CUT:
        return "cut"
    if sig.dark > DARK_OVEN:
        return "oven"
    if sig.tan > TAN_BUILD:
        return "build"
    return "scene"


def classify_frame(image: np.ndarray, area: Area | None = None) -> str:
    return classify(stage_signals(image, area))


def read_labels(path: Path) -> list[tuple[float, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return [(float(r["timestamp"]), r["stage"]) for r in csv.DictReader(f)]


@dataclass(frozen=True)
class Segment:
    stage: str
    start: float
    end: float  # timestamp of the last frame in the segment


def smooth(labels: list[str], window: int = 3) -> list[str]:
    """Majority vote over a sliding window to remove one-frame flicker."""
    half = window // 2
    out = []
    for i in range(len(labels)):
        chunk = labels[max(0, i - half): i + half + 1]
        out.append(max(set(chunk), key=chunk.count))
    return out


def to_segments(timestamps: list[float], labels: list[str]) -> list[Segment]:
    segs: list[Segment] = []
    for t, lab in zip(timestamps, labels):
        if segs and segs[-1].stage == lab:
            segs[-1] = Segment(lab, segs[-1].start, t)
        else:
            segs.append(Segment(lab, t, t))
    return segs
