"""Extract frames from a video with FFmpeg."""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


class FrameError(Exception):
    """Raised when frame extraction fails."""


@dataclass(frozen=True)
class Frame:
    path: Path
    timestamp: float  # seconds from the start of the excerpt


def extract_frames(video: Path, out_dir: Path, fps: float = 1.0,
                   start: float = 0.0, duration: float | None = None) -> list[Frame]:
    """Extract `fps` frames per second into out_dir; return them with timestamps."""
    if shutil.which("ffmpeg") is None:
        raise FrameError("ffmpeg was not found on PATH.")
    if fps <= 0:
        raise FrameError("fps must be positive.")
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("frame_*.jpg"):
        old.unlink()
    cmd = ["ffmpeg", "-v", "error", "-y", "-ss", str(start)]
    if duration is not None:
        cmd += ["-t", str(duration)]
    cmd += ["-i", str(video), "-vf", f"fps={fps}", "-q:v", "2",
            str(out_dir / "frame_%06d.jpg")]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise FrameError(f"ffmpeg failed: {result.stderr.strip()[-300:]}")
    files = sorted(out_dir.glob("frame_*.jpg"))
    return [Frame(path=f, timestamp=start + i / fps) for i, f in enumerate(files)]
