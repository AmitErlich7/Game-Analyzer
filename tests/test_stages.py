import cv2
import numpy as np
import pytest

from game_analyzer.layout import find_game_area
from game_analyzer.stages import classify_frame, smooth, to_segments

W, H, BAR = 500, 300, 50


def _bgr(h, s, v):
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0])


def make_frame(scene=None, footer=None, buttons=True):
    """Synthetic recording frame: black bars left/right, grey game area."""
    img = np.zeros((H, W, 3), np.uint8)
    gx0, gx1 = BAR, W - BAR
    gw = gx1 - gx0
    img[:, gx0:gx1] = (150, 150, 150)

    def paint(fx, fy, colour):
        x0, x1 = gx0 + int(fx[0] * gw), gx0 + int(fx[1] * gw)
        y0, y1 = int(fy[0] * H), int(fy[1] * H)
        img[y0:y1, x0:x1] = colour

    if scene is not None:
        paint((0.0, 0.73), (0.0, 1.0), scene)
    if footer is not None:
        paint((0.75, 0.98), (0.78, 0.95), footer)
    if buttons:
        paint((0.74, 0.98), (0.0, 0.14), _bgr(110, 220, 220))
    return img


BLUE = _bgr(110, 220, 220)


def test_find_game_area_ignores_bars_and_edge_lines():
    img = make_frame()
    img[:, -2:] = 255  # thin bright line at the far edge, like the real recordings
    area = find_game_area(img)
    assert (area.x0, area.x1) == (BAR, W - BAR)


@pytest.mark.parametrize("name,kwargs,expected", [
    ("scene", dict(scene=(150, 150, 150)), "scene"),
    ("oven", dict(scene=(20, 20, 20)), "oven"),
    ("build", dict(scene=_bgr(15, 110, 200)), "build"),
    ("cut", dict(scene=(150, 150, 150), footer=BLUE), "cut"),
    ("end", dict(scene=(150, 150, 150), buttons=False), "end"),
])
def test_classify_frame(name, kwargs, expected):
    assert classify_frame(make_frame(**kwargs)) == expected


def test_smooth_removes_single_frame_flicker():
    assert smooth(["oven", "oven", "cut", "oven", "oven"]) == ["oven"] * 5


def test_to_segments():
    segs = to_segments([0, 1, 2, 3], ["scene", "scene", "oven", "oven"])
    assert [(s.stage, s.start, s.end) for s in segs] == [("scene", 0, 1), ("oven", 2, 3)]
