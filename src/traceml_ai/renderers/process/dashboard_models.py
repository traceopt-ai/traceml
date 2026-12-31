# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Trainer card values, per-rank timelines and reporting status."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple, Optional, Tuple

from traceml_ai.renderers.shared.freshness import FreshnessState


@dataclass(frozen=True)
class TrainerMetrics:
    """Mean host CPU share and sampled memory peaks for one or more ranks."""

    cpu_avg_percent: Optional[float] = None
    ram_peak_bytes: Optional[float] = None
    gpu_allocated_peak_bytes: Optional[float] = None
    gpu_reserved_peak_bytes: Optional[float] = None


class TrainerSample(NamedTuple):
    """One trainer observation on the rank's own clock, before aggregation."""

    timestamp: Optional[float]
    cpu_percent: Optional[float]
    ram_bytes: Optional[float]
    allocated_bytes: Optional[float]
    reserved_bytes: Optional[float]


@dataclass(frozen=True)
class RankSnapshot:
    """One rank's own state, on its own clock.

    Ranks are read independently rather than aligned on a shared step: a
    rank that stops reporting must keep its own history instead of being
    squeezed out by livelier peers, and a rank that never reports must not
    shrink everyone else's window.
    """

    global_rank: int

    metrics: TrainerMetrics = field(default_factory=TrainerMetrics)
    ram_total_bytes: Optional[float] = None
    gpu_total_bytes: Optional[float] = None

    age_s: Optional[float] = None
    freshness: FreshnessState = "unknown"
    samples: Tuple[TrainerSample, ...] = ()

    @property
    def gpu_reported(self) -> bool:
        """Whether this rank reported a GPU in the recent window."""
        return self.gpu_total_bytes is not None and self.gpu_total_bytes > 0


@dataclass(frozen=True)
class RankCoverage:
    """Who is reporting, and who has gone quiet.

    Stated rather than implied. A block that silently drops a dead rank
    forgets it a few minutes after it died, which is exactly when its
    death starts to matter.

    A rank sits in exactly one of three buckets. ``unknown`` is the one
    worth stating: it is a rank that sent data but no usable timestamp,
    so it is neither proven live nor proven dead. Folding it into either
    of the other two invents a fact the telemetry did not carry.
    """

    total: int = 0
    live: int = 0
    stale: int = 0
    unknown: int = 0


@dataclass(frozen=True)
class ProcessDashboardPayload:
    """Trainer measurements and visibility for one dashboard refresh."""

    ranks: Tuple[RankSnapshot, ...] = ()
    coverage: RankCoverage = field(default_factory=RankCoverage)
    metrics: TrainerMetrics = field(default_factory=TrainerMetrics)
    has_data: bool = False
    gpu_available: bool = False
    fresh_until_s: Optional[float] = None


__all__ = [
    "ProcessDashboardPayload",
    "RankCoverage",
    "RankSnapshot",
    "TrainerMetrics",
    "TrainerSample",
]
