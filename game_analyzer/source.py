"""Resolve a user-supplied input (local file or link) to a local video path."""
from __future__ import annotations

import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

SUPPORTED_EXTENSIONS = {".mp4", ".mkv", ".webm", ".mov", ".avi"}
_URL_RE = re.compile(r"^https?://", re.IGNORECASE)


class SourceError(Exception):
    """Raised when the input cannot be turned into a usable video file."""


def is_url(value: str) -> bool:
    return bool(_URL_RE.match(value.strip()))


def resolve_source(value: str, download_dir: Path) -> Path:
    """Return a local video path for a file path or a link.

    Direct links to video files are downloaded into download_dir.
    """
    value = value.strip()
    if is_url(value):
        return _download(value, download_dir)
    path = Path(value).expanduser()
    if not path.is_file():
        raise SourceError(f"File not found: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise SourceError(f"Unsupported format '{path.suffix}'. Accepted: {allowed}")
    return path


def _download(url: str, download_dir: Path) -> Path:
    """Download a direct link to a video file (no site extractors)."""
    name = Path(urllib.parse.urlparse(url).path).name or "video.mp4"
    if Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise SourceError("Link must point directly to a video file "
                          f"({', '.join(sorted(SUPPORTED_EXTENSIONS))}).")
    download_dir.mkdir(parents=True, exist_ok=True)
    target = download_dir / name
    try:
        urllib.request.urlretrieve(url, target)
    except (urllib.error.URLError, OSError) as exc:
        raise SourceError(f"Download failed: {exc}") from exc
    return target
