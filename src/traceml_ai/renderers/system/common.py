# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Shared contracts and reporting helpers for System telemetry renderers.

``SystemCLISnapshot`` defines the terminal payload. Reporting helpers are
shared by the dashboard and terminal computations so both surfaces interpret
missing GPU rows consistently. Rolling-series policy remains in
``renderers.shared.run_series``.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional

# One definition, shared with the final summary. ``measurements`` sits below
# the renderers, so the predicate lives there and is re-exported here.
from traceml_ai.measurements.system import gpu_reported, positive

__all__ = [
    "SystemCLISnapshot",
    "gpu_reported",
    "positive",
    "reading",
]


def reading(value: Any) -> Optional[float]:
    """A measurement, or None when there was not one.

    A NULL column is the sampler saying it could not read the metric. The
    difference from ``positive`` is that 0.0 is a real reading here: a
    device can genuinely sit at 0% or 0 W, and only absence is None.

    Lives here because the dashboard computer and the terminal computer
    read the same rows, and a coercion applied on one of them is half an
    answer.
    ``SystemCLIClusterBuilder`` still carries its own equivalent, which
    is already correct and is left alone rather than folded in here,
    because its ``except`` is broader and proving that equivalence is
    not free.
    """
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class SystemCLISnapshot:
    """Compact CLI snapshot for system telemetry."""

    # Host readings, absent when the sampler could not take them. 0.0 is
    # a level a machine can genuinely be at, so it cannot also mean
    # "not measured".
    cpu: Optional[float]
    ram_used: Optional[float]
    ram_total: Optional[float]

    gpu_available: bool
    gpu_count: int

    gpu_util_total: Optional[float]
    # The display-ready mean over `gpu_util_devices`. Compute owns this
    # arithmetic; renderers only format the result.
    gpu_util_avg: Optional[float]
    gpu_util_skew: Optional[float]
    gpu_mem_used: Optional[float]
    gpu_mem_total: Optional[float]
    gpu_mem_headroom_min: Optional[float]
    gpu_mem_headroom_min_idx: Optional[int]

    gpu_temp_max: Optional[float]
    gpu_power_usage: Optional[float]
    gpu_power_limit: Optional[float]

    # Devices the util total was summed over, which is NOT gpu_count when
    # a device failed to report. Zero means the current sample had no util
    # readings; None preserves compatibility with payloads that predate
    # this field.
    gpu_util_devices: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cpu": self.cpu,
            "ram_used": self.ram_used,
            "ram_total": self.ram_total,
            "gpu_available": self.gpu_available,
            "gpu_count": self.gpu_count,
            "gpu_util_total": self.gpu_util_total,
            "gpu_util_avg": self.gpu_util_avg,
            "gpu_util_devices": self.gpu_util_devices,
            "gpu_mem_used": self.gpu_mem_used,
            "gpu_mem_total": self.gpu_mem_total,
            "gpu_temp_max": self.gpu_temp_max,
            "gpu_power_usage": self.gpu_power_usage,
            "gpu_power_limit": self.gpu_power_limit,
            "gpu_util_skew": self.gpu_util_skew,
            "gpu_mem_headroom_min": self.gpu_mem_headroom_min,
            "gpu_mem_headroom_min_idx": self.gpu_mem_headroom_min_idx,
        }
