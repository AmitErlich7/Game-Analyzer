import pytest

from game_analyzer.bake import Bake, BakeModel, find_bake, fit_bake_model


def test_find_bake_basic():
    ts = [0, 1, 2, 3, 4, 5]
    present = [False, True, True, True, False, False]
    bake = find_bake(ts, present)
    assert bake == Bake(1, 4)
    assert bake.duration == 3


def test_find_bake_ignores_single_dropped_frame():
    ts = [0, 1, 2, 3, 4, 5, 6]
    present = [False, True, True, False, True, True, False]
    assert find_bake(ts, present) == Bake(1, 6)


def test_find_bake_pizza_never_removed():
    assert find_bake([0, 1, 2], [True, True, True]) == Bake(0, 2)


def test_find_bake_none_when_absent():
    assert find_bake([0, 1], [False, False]) is None


def test_fit_recovers_line():
    model = fit_bake_model([20, 30, 40], [100, 80, 60])
    assert model.slope == pytest.approx(-2.0)
    assert model.intercept == pytest.approx(140.0)
    assert model.ideal_seconds == pytest.approx(20.0)


def test_predict_is_clamped():
    model = BakeModel(intercept=140.0, slope=-2.0)
    assert model.predict(5) == 100.0
    assert model.predict(100) == 0.0
    assert model.predict(30) == pytest.approx(80.0)


def test_fit_needs_two_different_times():
    with pytest.raises(ValueError):
        fit_bake_model([25, 25], [90, 90])
