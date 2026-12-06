"""Result types shared by the pipeline and the CLI."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class ScreenScores:
    """The four percentages the game shows after an order is served."""
    waiting: int
    topping: int
    baking: int
    cutting: int
    first_seen: float   # seconds in the recording: replay here to check
    last_seen: float


@dataclass
class OrderResult:
    order_index: int
    # baking
    oven_placed: float | None = None      # seconds: pizza goes into the oven
    oven_removed: float | None = None     # seconds: pizza comes out
    oven_seconds: float | None = None
    predicted_baking: int | None = None   # from the oven time (fitted line)
    # cutting
    cut_checked_at: float | None = None   # seconds: frame the cuts were measured on
    cut_count: int | None = None
    cut_slice_shares: list[float] = field(default_factory=list)
    cut_max_imbalance: float | None = None
    cut_angle_error: float | None = None
    cut_even: bool | None = None
    # what the game itself showed (used to check the analyzer)
    screen_scores: ScreenScores | None = None


@dataclass
class Segment:
    stage: str
    start: float
    end: float


@dataclass
class Report:
    recording: str
    source: str
    frames_analysed: int
    segments: list[Segment] = field(default_factory=list)
    orders: list[OrderResult] = field(default_factory=list)
    bake_model: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8")
