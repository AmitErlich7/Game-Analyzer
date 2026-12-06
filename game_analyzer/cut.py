"""Measure how the pizza was cut, from the cutting-board frames.

The cuts show up as thin pale slits across the pizza. The analyzer fits the pizza
circle, finds the slit lines with a Hough transform, and reports the angle between
the cuts, how far each is from the centre and how even the slices are.

The game's own cutting score (shown after serving) was 97-100 in all recorded orders,
and the geometry measured here did not explain the small differences between them.
So this module gives a measured verdict (even / uneven), not a predicted score.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .layout import SCENE_X, Area, find_game_area

SLIT_SEARCH = 0.85      # look for slits inside this share of the pizza radius
MIN_SUPPORT = 4.0       # a cut needs slit pixels worth at least this many radii
THETA_STEP = 0.5        # degrees
# Verdict limits: chosen so the four recorded orders (score 97-100) count as even.
# They were not tested on bad cuts, because the recordings contain none.
MAX_IMBALANCE = 8.0     # largest slice may differ from an equal share by this many points
MAX_ANGLE_ERROR = 8.0   # degrees away from perpendicular, for two cuts


@dataclass(frozen=True)
class Circle:
    cx: float
    cy: float
    r: float


@dataclass(frozen=True)
class CutLine:
    angle: float     # degrees of the line's normal, 0..180
    offset: float    # signed distance from the pizza centre, in units of the radius
    support: float   # slit pixels on the line, in units of the radius


@dataclass(frozen=True)
class CutResult:
    cuts: list[CutLine]
    slice_shares: list[float]    # percent of the pizza per slice
    max_imbalance: float         # largest |share - equal share|, in percentage points
    angle_error: float | None    # degrees from perpendicular (two cuts only)
    even: bool


def scene_of(image: np.ndarray, area: Area | None = None) -> np.ndarray:
    area = area or find_game_area(image)
    return area.crop(image, fx=SCENE_X)


def pizza_circle(scene: np.ndarray) -> Circle | None:
    """Circle of the pizza on the light cutting board (cuts and guide lines tolerated)."""
    hsv = cv2.cvtColor(scene, cv2.COLOR_BGR2HSV)
    board = ((hsv[..., 1] < 45) & (hsv[..., 2] > 195)).astype(np.uint8)
    board = cv2.morphologyEx(board, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(board)
    if n < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = (int(v) for v in stats[i, :4])
    sub = hsv[y:y + h, x:x + w]
    pz = (sub[..., 1] >= 60).astype(np.uint8)
    pz = cv2.morphologyEx(pz, cv2.MORPH_OPEN, np.ones((21, 21), np.uint8))   # drops dashed guides, cursor
    pz = cv2.morphologyEx(pz, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8))  # bridges the slits
    n, _, st2, cen = cv2.connectedComponentsWithStats(pz)
    if n < 2:
        return None
    j = 1 + int(np.argmax(st2[1:, cv2.CC_STAT_AREA]))
    return Circle(float(cen[j][0] + x), float(cen[j][1] + y),
                  math.sqrt(float(st2[j, cv2.CC_STAT_AREA]) / math.pi))


def slit_mask(scene: np.ndarray, c: Circle) -> np.ndarray:
    hsv = cv2.cvtColor(scene, cv2.COLOR_BGR2HSV)
    yy, xx = np.ogrid[:scene.shape[0], :scene.shape[1]]
    inside = (yy - c.cy) ** 2 + (xx - c.cx) ** 2 < (SLIT_SEARCH * c.r) ** 2
    return ((hsv[..., 1] < 70) & (hsv[..., 2] > 120) & inside).astype(np.uint8)


def find_cut_lines(mask: np.ndarray, c: Circle, max_lines: int = 4) -> list[CutLine]:
    """Strongest straight lines in the slit mask (Hough transform, one-pixel votes)."""
    thetas = np.deg2rad(np.arange(0, 180, THETA_STEP))
    ys, xs = np.nonzero(mask)
    xs = xs - c.cx
    ys = ys - c.cy
    bins = int(c.r) + 1  # rho bins of 2 px covering [-r, r]
    acc = np.zeros((len(thetas), bins), np.int32)
    for k, th in enumerate(thetas):
        idx = ((xs * np.cos(th) + ys * np.sin(th) + c.r) / 2).astype(int)
        ok = (idx >= 0) & (idx < bins)
        acc[k] = np.bincount(idx[ok], minlength=bins)
    acc = acc + np.roll(acc, 1, axis=1) + np.roll(acc, -1, axis=1)
    lines: list[CutLine] = []
    dk = int(8 / THETA_STEP)
    dj = max(1, int(0.12 * c.r / 2))
    for _ in range(max_lines):
        k, j = np.unravel_index(np.argmax(acc), acc.shape)
        support = acc[k, j] / c.r
        if support < MIN_SUPPORT:
            break
        lines.append(CutLine(float(np.rad2deg(thetas[k])), float((j * 2 - c.r) / c.r), float(support)))
        for kk in range(k - dk, k + dk + 1):  # suppress near-duplicate lines (wraps at 180 deg)
            acc[kk % len(thetas), max(0, j - dj):j + dj + 1] = 0
    return lines


def slice_shares(lines: list[CutLine], grid: int = 400) -> list[float]:
    """Percent of the pizza disc in each region formed by the cut lines."""
    g = np.linspace(-1, 1, grid)
    x, y = np.meshgrid(g, g)
    disc = x ** 2 + y ** 2 <= 1
    key = np.zeros(x.shape, np.int64)
    for bit, ln in enumerate(lines):
        t = math.radians(ln.angle)
        key |= ((x * math.cos(t) + y * math.sin(t) - ln.offset) > 0).astype(np.int64) << bit
    counts = np.bincount(key[disc], minlength=2 ** len(lines)).astype(float)
    counts = counts[counts > 0]
    return [float(v) for v in counts / disc.sum() * 100]


def analyse_cuts(image: np.ndarray, area: Area | None = None) -> CutResult | None:
    scene = scene_of(image, area)
    c = pizza_circle(scene)
    if c is None:
        return None
    lines = find_cut_lines(slit_mask(scene, c), c)
    if not lines:
        return CutResult([], [100.0], 0.0, None, False)
    shares = slice_shares(lines)
    equal = 100.0 / len(shares)
    imbalance = max(abs(s - equal) for s in shares)
    angle_error = None
    if len(lines) == 2:
        diff = abs(lines[0].angle - lines[1].angle) % 180
        angle_error = abs(min(diff, 180 - diff) - 90)
    even = imbalance <= MAX_IMBALANCE and (angle_error is None or angle_error <= MAX_ANGLE_ERROR)
    return CutResult(lines, shares, imbalance, angle_error, even)


def final_cut_frame(frames, expected_cuts: int = 2):
    """Last (timestamp, image, result) in which `expected_cuts` cuts are all visible.

    `frames` yields (timestamp, image) from one cutting-board segment in time order.
    The cut being dragged shows only as a dashed guide, so a frame counts once the
    last slit is drawn.
    """
    final = None
    for t, image in frames:
        result = analyse_cuts(image)
        if result is not None and len(result.cuts) >= expected_cuts:
            final = (t, image, result)
    return final
