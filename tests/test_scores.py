import pytest

from game_analyzer.scores import Scores, parse_percent, vote_scores


@pytest.mark.parametrize("text,expected", [
    ("97", 97), ("IOO", 100), ("loo", 100), ("100", 100), ("84", 84),
    ("", None), ("abc", None), ("970", None),  # more than 100 is rejected
])
def test_parse_percent(text, expected):
    assert parse_percent(text) == expected


def test_vote_scores_takes_majority_per_tile():
    readings = [Scores(100, 100, 84, 100), Scores(100, 0, 84, 100), Scores(100, 100, 54, 100)]
    assert vote_scores(readings) == Scores(100, 100, 84, 100)


def test_vote_scores_empty():
    assert vote_scores([]) is None
