# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""How a run-length series is sampled, shared by every telemetry domain.

A live chart shows the last N samples. Once a run outlives that window the
chart has to describe the WHOLE run instead, which means choosing a rolling
window, a stride, and a point budget. That machinery is identical for every
domain, so it lives here once and each repository executes its own SQL
against the plan this module produces.

What this module deliberately does not know: table names, column names,
metric definitions, or anything about a display framework. It plans; the
caller reads.
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass
from typing import Literal, Optional

# System overview and per-rank Process metrics share a duration across cadences.
RECENT_WINDOW_S = 60.0


def finite(value: Optional[float]) -> Optional[float]:
    """A usable number, or ``None``.

    NaN and the infinities survive every ordinary guard: ``nan <= 0`` is
    False, so a corrupt sample walks past a positivity check and only fails
    later, at an ``int()`` that cannot convert it. The house convention is
    to reject them at the boundary, as `renderers/step_time/renderer.py`
    and `diagnostics/system/policy.py` already do.
    """
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


SeriesMode = Literal["recent", "retained"]
"""Which view a chart is showing.

``recent`` is the last N samples as they were taken. ``retained`` is the
whole run, rolled and decimated to fit a point budget. The payload states
which one it holds; a view must never infer it from which field happens to
be populated.
"""

# SQLite grew numeric RANGE frame offsets in 3.28. A time frame is the
# honest one: unreported samples leave holes in the cadence, so a ROW frame
# silently spans more wall clock than it claims. Older engines fall back to
# the row frame.
HAS_RANGE_FRAME = sqlite3.sqlite_version_info >= (3, 28, 0)

# Window functions themselves arrived in 3.25. A whole-run read that uses
# one is simply unavailable below that, and the recent-window view stands
# in. Stated as a capability, deliberately: expressing it as a caught
# `sqlite3.Error` also swallows every real failure, which is how a corrupt
# database came to look like a host with no history.
HAS_WINDOW_FUNCTIONS = sqlite3.sqlite_version_info >= (3, 25, 0)


@dataclass(frozen=True)
class RunSeriesPolicy:
    """The knobs that decide how a whole-run series is shaped.

    Defaults are the values both the System and Process blocks arrived at
    independently, which is why they are worth sharing rather than copying
    a third time.
    """

    roll_min_s: float = 30.0
    roll_max_s: float = 300.0
    roll_fraction: float = 50.0  # about a fiftieth of the run
    max_points: int = 120
    # The run must outgrow the live window by this much before the chart
    # switches to the whole-run view, so a chart near the boundary does not
    # flip back and forth every tick.
    retained_factor: float = 1.2

    def __post_init__(self) -> None:
        if self.roll_fraction <= 0:
            raise ValueError("roll_fraction must be positive")
        if self.max_points <= 0:
            raise ValueError("max_points must be positive")
        if self.roll_min_s <= 0 or self.roll_max_s < self.roll_min_s:
            raise ValueError("rolling-window bounds are invalid")

    def window_for(self, span_s: float) -> float:
        """The rolling window for a run of ``span_s`` seconds, in round steps.

        Round steps rather than a raw fraction so the label a card prints
        ("rolling 2 min") stays a number a reader recognises.
        """
        usable = finite(span_s)
        if usable is None or usable <= 0:
            return self.roll_min_s
        span_s = usable
        raw = max(
            self.roll_min_s,
            min(self.roll_max_s, span_s / self.roll_fraction),
        )
        for step in (30.0, 60.0, 120.0, 300.0):
            if raw <= step:
                # The ladder is a display convenience, not an override: a
                # policy that caps the window below a rung must still be
                # honoured, or the chart aggregates over more time than the
                # caller allowed.
                return min(max(step, self.roll_min_s), self.roll_max_s)
        return self.roll_max_s

    def bucket_width_for(self, span_s: float) -> float:
        """The width for a whole-run series that BUCKETS rather than rolls.

        The rolling window is the floor: while the run still fits the
        point budget a bucket is exactly the window, so a short run keeps
        its resolution and the label it already prints. Past the budget
        the bucket WIDENS instead of the count growing, which is what
        makes ``max_points`` a real ceiling rather than a suggestion.

        Widening rather than striding is deliberate. Every point stays
        the real mean and the real floor of one contiguous slice, so a
        chart labelled "average and lowest" is telling the truth about
        both words. A strided series cannot show a dip it never plotted.
        The cost is stated rather than hidden: a brief dip inside one
        wide slice is averaged in, and the recent-window view is what
        resolves short events.
        """
        window = self.window_for(span_s)
        usable = finite(span_s)
        if usable is None or usable <= 0:
            return window
        # Samples at both ends of the span can open a bucket, so a budget of
        # N points has N - 1 intervals between them.
        cap_width = (
            math.nextafter(usable, math.inf)
            if self.max_points == 1
            else usable / float(self.max_points - 1)
        )
        return max(window, cap_width)

    def mode_for(self, run_span_s: float, window_span_s: float) -> SeriesMode:
        """Whether the chart should describe the window or the whole run."""
        run = finite(run_span_s)
        window = finite(window_span_s)
        if run is None or window is None or window <= 0:
            return "recent"
        run_span_s, window_span_s = run, window
        if run_span_s > window_span_s * self.retained_factor:
            return "retained"
        return "recent"


DEFAULT_RUN_SERIES_POLICY = RunSeriesPolicy()


@dataclass(frozen=True)
class RunSeriesPlan:
    """Everything a repository needs to read one whole-run series.

    Carries no SQL of its own beyond the window frame, which is fully
    determined by the numbers here. The alternative, letting each domain
    build the frame itself, is what produced two copies of this logic in
    the first place.
    """

    window_s: float
    cadence_s: float
    stride: int
    max_points: int
    sample_count: int

    @property
    def preceding_rows(self) -> int:
        """Rows of history one rolling aggregate covers, for a ROW frame.

        Guarded a second time: ``plan_run_series`` rejects a non-finite
        cadence, but this dataclass is public and a plan built by hand must
        not be able to take an ``int()`` conversion down with it.
        """
        window = finite(self.window_s)
        cadence = finite(self.cadence_s)
        if window is None or cadence is None:
            return 1
        return max(1, int(round(window / max(cadence, 1e-6))) - 1)

    @property
    def eligible_count(self) -> int:
        """Samples that can carry a full window.

        A partial window at the head of a run averages fewer samples than it
        claims, so those rows are excluded before the stride is chosen. This
        is what keeps the point budget honest: dividing by the raw count
        overshoots it.
        """
        return max(0, self.sample_count - self.preceding_rows)

    def frame_clause(self) -> str:
        """The window frame for a rolling aggregate over ``window_s``."""
        window = finite(self.window_s)
        if HAS_RANGE_FRAME and window is not None:
            return f"RANGE BETWEEN {window:.6f} PRECEDING AND CURRENT ROW"
        return f"ROWS BETWEEN {self.preceding_rows} PRECEDING AND CURRENT ROW"


def stride_for(eligible_count: int, max_points: int) -> int:
    """Keep at most ``max_points`` samples, by ceiling division.

    Ceiling, not floor: a floor divides the run into more buckets than the
    budget allows and the chart ships more points than its own label
    promises.
    """
    if eligible_count <= 0 or max_points <= 0:
        return 1
    return max(1, (eligible_count + max_points - 1) // max_points)


def cadence_of(span_s: float, sample_count: int) -> Optional[float]:
    """The observed gap between samples, or ``None`` when unknowable.

    Measured rather than assumed: a configured sampler interval says what
    was asked for, and this says what arrived.
    """
    usable = finite(span_s)
    if sample_count < 2 or usable is None or usable <= 0:
        return None
    return usable / float(sample_count - 1)


def plan_run_series(
    *,
    span_s: float,
    sample_count: int,
    cadence_s: Optional[float] = None,
    policy: RunSeriesPolicy = DEFAULT_RUN_SERIES_POLICY,
) -> Optional[RunSeriesPlan]:
    """Plan one whole-run read, or ``None`` when there is nothing to plan.

    ``cadence_s`` may be supplied by a caller that already knows it; when
    omitted it is measured from the span and the count.
    """
    span = finite(span_s)
    if sample_count < 2 or span is None or span <= 0:
        return None
    observed = (
        finite(cadence_s)
        if cadence_s is not None
        else cadence_of(span, sample_count)
    )
    if observed is None or observed <= 0:
        return None

    window_s = policy.window_for(span)
    plan = RunSeriesPlan(
        window_s=window_s,
        cadence_s=float(observed),
        stride=1,
        max_points=policy.max_points,
        sample_count=int(sample_count),
    )
    return RunSeriesPlan(
        window_s=window_s,
        cadence_s=float(observed),
        stride=stride_for(plan.eligible_count, policy.max_points),
        max_points=policy.max_points,
        sample_count=int(sample_count),
    )


__all__ = [
    "DEFAULT_RUN_SERIES_POLICY",
    "RECENT_WINDOW_S",
    "finite",
    "HAS_RANGE_FRAME",
    "RunSeriesPlan",
    "RunSeriesPolicy",
    "SeriesMode",
    "cadence_of",
    "HAS_WINDOW_FUNCTIONS",
    "plan_run_series",
    "stride_for",
]
