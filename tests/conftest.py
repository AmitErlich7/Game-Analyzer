import cv2
import numpy as np
import pytest


@pytest.fixture
def synthetic_video(tmp_path):
    """A 3-second 10 fps mp4 whose frame colour changes every second."""
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
    colours = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
    for sec in range(3):
        frame = np.full((120, 160, 3), colours[sec], dtype=np.uint8)
        for _ in range(10):
            writer.write(frame)
    writer.release()
    return path
