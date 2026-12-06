import math

import cv2
import numpy as np
import pytest

from game_analyzer.cut import (CutLine, find_cut_lines, pizza_circle,
                               slice_shares, slit_mask)


def board_scene(cuts, size=700, radius=200, centre=(350, 360)):
    """Tan table, light board, yellow pizza disc and pale slits along `cuts`
    (angle of the normal in degrees, offset in pixels from the centre)."""
    img = np.full((size, size, 3), (110, 160, 205), np.uint8)           # tan table
    cv2.rectangle(img, (40, 100), (size - 40, size - 40), (228, 228, 228), -1)  # board
    cv2.circle(img, centre, radius, (80, 225, 245), -1)                # cheese (yellow)
    for angle, off in cuts:
        t = math.radians(angle)
        nx, ny = math.cos(t), math.sin(t)
        px, py = centre[0] + nx * off, centre[1] + ny * off
        dx, dy = -ny, nx  # direction of the line
        p1 = (int(px - dx * radius), int(py - dy * radius))
        p2 = (int(px + dx * radius), int(py + dy * radius))
        cv2.line(img, p1, p2, (225, 225, 225), 7)
    # the game area for these tests is the whole image: add a bright border column
    return img


def test_pizza_circle_found_with_cuts():
    img = board_scene([(0, 0), (90, 0)])
    c = pizza_circle(img)
    assert c is not None
    assert c.cx == pytest.approx(350, abs=4)
    assert c.cy == pytest.approx(360, abs=4)
    assert c.r == pytest.approx(200, abs=8)


def test_find_two_perpendicular_cuts():
    img = board_scene([(0, 0), (90, 0)])
    c = pizza_circle(img)
    lines = find_cut_lines(slit_mask(img, c), c)
    assert len(lines) == 2
    angles = sorted(l.angle % 180 for l in lines)
    assert angles[0] == pytest.approx(0, abs=1.5) or angles[0] == pytest.approx(180, abs=1.5)


def test_slice_shares_even_cross():
    shares = slice_shares([CutLine(0, 0, 8), CutLine(90, 0, 8)])
    assert len(shares) == 4
    assert all(s == pytest.approx(25, abs=0.5) for s in shares)


def test_slice_shares_off_centre_is_uneven():
    shares = slice_shares([CutLine(0, 0.5, 8), CutLine(90, 0, 8)])
    assert max(shares) - min(shares) > 20


def test_analyse_even_and_uneven(monkeypatch):
    # analyse_cuts crops with the game area; feed the synthetic scene through scene_of
    import game_analyzer.cut as cut
    monkeypatch.setattr(cut, "scene_of", lambda image, area=None: image)
    even = cut.analyse_cuts(board_scene([(0, 0), (90, 0)]))
    assert even is not None and even.even and len(even.cuts) == 2
    uneven = cut.analyse_cuts(board_scene([(0, 110), (90, 0)]))  # one cut far off centre
    assert uneven is not None and not uneven.even


def test_no_cuts_is_not_even(monkeypatch):
    import game_analyzer.cut as cut
    monkeypatch.setattr(cut, "scene_of", lambda image, area=None: image)
    result = cut.analyse_cuts(board_scene([]))
    assert result is not None and not result.even and result.cuts == []
