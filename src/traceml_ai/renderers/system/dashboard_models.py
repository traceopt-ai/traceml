# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""System dashboard data shared by Overview and Resources."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple


@dataclass(frozen=True)
class GpuRow:
    """Latest reporting status and board limit for a GPU seen in the window."""

    gpu_idx: int
    power_limit: Optional[float] = None
    reported: bool = False


@dataclass(frozen=True)
class NodeLiveness:
    """Whether the host this payload describes is still reporting.

    System is single-node by construction, so this is one answer about
    the payload rather than a map over entities. The verdict is the
    shared freshness module's word; the card prints it and does not
    restate it in its own vocabulary.
    """

    state: str = "unknown"
    age_s: Optional[float] = None


@dataclass(frozen=True)
class RunContext:
    """Which machine and which slice of the job this payload describes."""

    world_size: int = 0
    gpu_count: int = 0
    hostname: str = ""
    # The host this payload describes: which node was picked, how many
    # were seen in the window, and its name. A mapping rather than an
    # index because the card needs all three to say "node 0 of 2".
    system_node: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class SystemRollups:
    """GPU reporting status and host information."""

    gpus: Tuple[GpuRow, ...] = ()
    ctx: Optional[RunContext] = None
    status: Optional[str] = None
    # Whether the host is still reporting at all, which is a different
    # question from `status`: that one says a READ failed and the numbers
    # are held over, this one says the MACHINE went quiet.
    node_liveness: Optional[NodeLiveness] = None

    @property
    def gpus_unreported(self) -> bool:
        """True when the host has GPUs but none reported in the latest sample."""
        return bool(self.gpus) and not any(g.reported for g in self.gpus)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "SystemRollups":
        """Adapt the compute layer's rollup mapping."""
        if not raw:
            return cls()

        ctx = raw.get("ctx")
        return cls(
            gpus=tuple(GpuRow(**row) for row in raw.get("gpus") or ()),
            ctx=(
                RunContext(
                    world_size=int(ctx.get("world_size") or 0),
                    gpu_count=int(ctx.get("gpu_count") or 0),
                    hostname=str(ctx.get("hostname") or ""),
                    system_node=ctx.get("system_node"),
                )
                if ctx
                else None
            ),
            status=raw.get("status"),
            node_liveness=(
                NodeLiveness(
                    state=str(live.get("state") or "unknown"),
                    age_s=live.get("age_s"),
                )
                if (live := raw.get("node_liveness"))
                else None
            ),
        )


@dataclass(frozen=True)
class OverviewMetric:
    """The displayed statistic, its sample history and optional capacity."""

    value: Optional[float]
    values: Tuple[Optional[float], ...]
    total: Optional[float] = None


@dataclass(frozen=True)
class GpuDeviceMetrics:
    """One GPU's readings aligned with SystemOverview.timestamps."""

    gpu_idx: int
    utilization: OverviewMetric
    memory: OverviewMetric
    power: OverviewMetric
    temperature: OverviewMetric


@dataclass(frozen=True)
class SystemOverview:
    """One point per host sample on a shared time axis in seconds."""

    window_s: float
    timestamps: Tuple[float, ...]
    gpu_util: OverviewMetric
    gpu_memory: OverviewMetric
    cpu: OverviewMetric
    ram: OverviewMetric
    gpu_power: Optional[OverviewMetric] = None
    gpu_temperature: Optional[OverviewMetric] = None


@dataclass(frozen=True)
class SystemDashboardPayload:
    """Everything the System card needs, and nothing it has to derive."""

    window_len: int = 0
    gpu_available: bool = False
    rollups: SystemRollups = field(default_factory=SystemRollups)
    overview: Optional[SystemOverview] = None
    gpu_devices: Tuple[GpuDeviceMetrics, ...] = ()


__all__ = [
    "GpuDeviceMetrics",
    "GpuRow",
    "RunContext",
    "NodeLiveness",
    "OverviewMetric",
    "SystemDashboardPayload",
    "SystemOverview",
    "SystemRollups",
]
