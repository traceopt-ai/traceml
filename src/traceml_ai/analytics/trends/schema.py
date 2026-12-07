from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class TrendBand:
    """
    One normalized band inside a trailing analysis window.

    Fractions are expressed in [0, 1], where 0.0 is the start of the retained
    trailing window and 1.0 is the end of that window.
    """

    start_frac: float
    end_frac: float

    def __post_init__(self) -> None:
        if not (0.0 <= float(self.start_frac) < float(self.end_frac) <= 1.0):
            raise ValueError(
                "TrendBand requires 0.0 <= start_frac < end_frac <= 1.0"
            )


@dataclass(frozen=True)
class TrendBands:
    """
    Canonical band layout for one trend computation.

    baseline:
        Earlier reference band in the caller's selected window.
    mid:
        Middle reference band used by memory diagnosis to confirm direction.
    recent:
        Most recent band representing current behavior.
    """

    baseline: TrendBand = field(default_factory=lambda: TrendBand(0.0, 0.10))
    mid: TrendBand = field(default_factory=lambda: TrendBand(0.45, 0.55))
    recent: TrendBand = field(default_factory=lambda: TrendBand(0.90, 1.00))


@dataclass(frozen=True)
class TrendComputationConfig:
    """Trend policy applied to the caller's selected analysis window."""

    min_points: int = 10
    deadband_pct: float = 0.02
    bands: TrendBands = field(default_factory=TrendBands)

    def __post_init__(self) -> None:
        if int(self.min_points) < 3:
            raise ValueError("min_points must be at least 3")
        if float(self.deadband_pct) < 0.0:
            raise ValueError("deadband_pct must be non-negative")


DEFAULT_TREND_CONFIG = TrendComputationConfig()


@dataclass(frozen=True)
class TrendEvidence:
    """
    Structured trend evidence computed from one numeric series.

    All averages use the finite values in the caller's selected window.
    Deltas are recent minus baseline / mid.
    """

    points_used: int

    baseline_avg: float
    mid_avg: float
    recent_avg: float

    delta_vs_baseline: float
    delta_vs_mid: float

    delta_pct_vs_baseline: Optional[float]
    delta_pct_vs_mid: Optional[float]
