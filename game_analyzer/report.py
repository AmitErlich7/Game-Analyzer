"""Result types shared by all analysis stages."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class OrderResult:
    order_index: int
    ticket_timestamp: float            # when the order ticket is visible
    requested: list[str] = field(default_factory=list)
    detected: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    extra: list[str] = field(default_factory=list)
    on_screen_score: int | None = None  # the game's own score, used as ground truth
    score_timestamp: float | None = None


@dataclass
class Report:
    recording: str
    source: str
    frames_analysed: int
    orders: list[OrderResult] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8")
