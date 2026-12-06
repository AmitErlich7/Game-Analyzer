import json

import pytest

from game_analyzer.cli import main
from game_analyzer.frames import extract_frames
from game_analyzer.source import SourceError, is_url, resolve_source


def test_is_url():
    assert is_url("https://youtu.be/abc")
    assert not is_url("C:/videos/run.mp4")


def test_missing_file_rejected(tmp_path):
    with pytest.raises(SourceError, match="not found"):
        resolve_source(str(tmp_path / "nope.mp4"), tmp_path)


def test_unsupported_extension_rejected(tmp_path):
    bad = tmp_path / "notes.txt"
    bad.write_text("x")
    with pytest.raises(SourceError, match="Unsupported"):
        resolve_source(str(bad), tmp_path)


def test_extract_frames_timestamps(synthetic_video, tmp_path):
    frames = extract_frames(synthetic_video, tmp_path / "f", fps=1.0)
    assert len(frames) == 3
    assert [f.timestamp for f in frames] == [0.0, 1.0, 2.0]


def test_extract_excerpt_offsets_timestamps(synthetic_video, tmp_path):
    frames = extract_frames(synthetic_video, tmp_path / "f", fps=1.0, start=1.0, duration=1.0)
    assert len(frames) == 1
    assert frames[0].timestamp == 1.0


def test_cli_writes_report(synthetic_video, tmp_path):
    out = tmp_path / "report.json"
    code = main([str(synthetic_video), "--work-dir", str(tmp_path / "w"), "--output", str(out)])
    assert code == 0
    data = json.loads(out.read_text())
    assert data["recording"] == "clip.mp4"
    assert data["frames_analysed"] == 3


def test_cli_on_non_game_video_reports_no_orders(synthetic_video, tmp_path):
    out = tmp_path / "report.json"
    code = main([str(synthetic_video), "--work-dir", str(tmp_path / "w"),
                 "--output", str(out), "--no-game-scores"])
    assert code == 0
    data = json.loads(out.read_text())
    assert data["orders"] == []
    assert any("oven" in n for n in data["notes"])
