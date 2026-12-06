"""Read the four score tiles the game shows after an order is served.

Tiles (left to right): waiting (green), topping (yellow), baking (orange),
cutting (blue). Each tile is located by colour, then its white digits are read
with the Windows built-in OCR engine (offline, no key needed; Windows only).
"""
from __future__ import annotations

import asyncio
import re
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

from .layout import SCENE_X, Area, find_game_area

TILE_NAMES = ("waiting", "topping", "baking", "cutting")
# HSV hue ranges (OpenCV 0-180) of the four tiles, same order as TILE_NAMES.
TILE_HUES = ((38, 80), (20, 32), (4, 14), (100, 125))
SEARCH_Y = (0.80, 1.0)       # tiles sit at the bottom of the customer scene
MIN_TILE_FRAC = 0.045        # tile width as a fraction of game-area width
MAX_TILE_FRAC = 0.10


class OcrUnavailable(RuntimeError):
    """The Windows OCR engine could not be used."""


@dataclass(frozen=True)
class Scores:
    waiting: int
    topping: int
    baking: int
    cutting: int

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.waiting, self.topping, self.baking, self.cutting)


def _find_tile(hsv: np.ndarray, hue_range: tuple[int, int], min_px: int, max_px: int):
    lo, hi = hue_range
    mask = ((hsv[..., 0] >= lo) & (hsv[..., 0] <= hi) & (hsv[..., 1] > 170) & (hsv[..., 2] > 170))
    mask = cv2.morphologyEx(mask.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    best = None
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if not (min_px <= w <= max_px and min_px <= h <= max_px):
            continue
        if abs(w - h) > 0.25 * max(w, h) or area < 0.6 * w * h:
            continue
        if best is None or area > best[4]:
            best = (x, y, w, h, area)
    return best


def find_tiles(image: np.ndarray, area: Area | None = None):
    """Return four (x, y, w, h) boxes in scene-crop coordinates, or None."""
    area = area or find_game_area(image)
    crop = area.crop(image, fx=SCENE_X, fy=SEARCH_Y)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    min_px = int(MIN_TILE_FRAC * area.width)
    max_px = int(MAX_TILE_FRAC * area.width)
    boxes = [_find_tile(hsv, hr, min_px, max_px) for hr in TILE_HUES]
    if any(b is None for b in boxes):
        return None, crop
    ys = [b[1] for b in boxes]
    if max(ys) - min(ys) > 0.2 * min_px:
        return None, crop
    xs = [b[0] for b in boxes]
    if xs != sorted(xs):
        return None, crop
    return [b[:4] for b in boxes], crop


def _digits_mask(tile: np.ndarray) -> np.ndarray | None:
    """Tight black-on-white image of the digits only.

    The small '%' sign is dropped by keeping only the tall white shapes (the digits).
    """
    white = (tile.min(axis=2) > 215).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(white)
    heights = [stats[i, cv2.CC_STAT_HEIGHT] for i in range(1, n)]
    if not heights:
        return None
    keep = np.zeros_like(white)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_HEIGHT] >= 0.7 * max(heights):
            keep[labels == i] = 1
    ys, xs = np.where(keep)
    if len(xs) == 0:
        return None
    tight = keep[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return (255 - tight * 255).astype(np.uint8)


# The OCR engine is flaky on a lone short number (a clean "84" can come back empty at
# every scale). Repeating the number three times in one line gives it enough context,
# and several scales/gaps are tried so one bad read does not decide the result.
OCR_SCALES = (2.0, 3.0, 4.0)
OCR_GAPS = (25, 40)
OCR_REPEATS = 3
_LOOKALIKES = str.maketrans({"I": "1", "l": "1", "|": "1", "t": "1", "T": "1", "i": "1",
                             "!": "1", "O": "0", "o": "0", "D": "0", "S": "5", "B": "8"})


def _variants(mask: np.ndarray) -> list[np.ndarray]:
    out = []
    for scale in OCR_SCALES:
        big = cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        for gap in OCR_GAPS:
            spacer = np.full((big.shape[0], int(gap * scale / 2)), 255, np.uint8)
            parts = []
            for _ in range(OCR_REPEATS):
                parts += [big, spacer]
            row = cv2.copyMakeBorder(np.hstack(parts[:-1]), 20, 20, 20, 20,
                                     cv2.BORDER_CONSTANT, value=255)
            out.append(cv2.cvtColor(row, cv2.COLOR_GRAY2BGR))
    return out


async def _ocr_texts(images: list[np.ndarray]) -> list[str]:
    try:
        from winocr import recognize_cv2
    except ImportError as exc:  # pragma: no cover - depends on platform
        raise OcrUnavailable("install winocr (Windows only): pip install winocr") from exc
    return [(await recognize_cv2(img, "en")).text for img in images]


def parse_percent(text: str) -> int | None:
    m = re.search(r"\d+", text.translate(_LOOKALIKES))
    if not m:
        return None
    value = int(m.group())
    return value if 0 <= value <= 100 else None


def read_scores(image: np.ndarray, area: Area | None = None) -> Scores | None:
    """Scores shown in this frame, or None if the four tiles or their digits are not readable."""
    boxes, crop = find_tiles(image, area)
    if boxes is None:
        return None
    values = []
    for x, y, w, h in boxes:
        pad = int(0.08 * w)
        mask = _digits_mask(crop[y + pad:y + h - pad, x + pad:x + w - pad])
        if mask is None:
            return None
        parsed = [parse_percent(tok) for text in asyncio.run(_ocr_texts(_variants(mask)))
                  for tok in text.split()]
        votes = Counter(v for v in parsed if v is not None)
        if not votes:
            return None
        values.append(votes.most_common(1)[0][0])
    return Scores(*values)


def vote_scores(readings: list[Scores]) -> Scores | None:
    """Per-tile majority over several frames of the same serve window."""
    if not readings:
        return None
    cols = list(zip(*(r.as_tuple() for r in readings)))
    return Scores(*(Counter(c).most_common(1)[0][0] for c in cols))


@dataclass(frozen=True)
class ServeResult:
    start: float   # first timestamp at which the four tiles were readable
    end: float
    scores: Scores
    frames: int


def read_serve_results(frames) -> list[ServeResult]:
    """Group consecutive frames that show the score tiles and vote their values.

    `frames` is an iterable of (timestamp, BGR image) in time order.
    """
    results: list[ServeResult] = []
    run: list[tuple[float, Scores]] = []

    def flush() -> None:
        if run:
            voted = vote_scores([s for _, s in run])
            if voted is not None:
                results.append(ServeResult(run[0][0], run[-1][0], voted, len(run)))
            run.clear()

    for t, image in frames:
        boxes, _ = find_tiles(image)
        if boxes is None:
            flush()
            continue
        reading = read_scores(image)
        if reading is not None:
            run.append((t, reading))
    flush()
    return results
