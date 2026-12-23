# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Render host and per-device metrics on the System overview's sample clock."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

from traceml_ai.renderers.system.dashboard_models import (
    GpuDeviceMetrics,
    SystemOverview,
)

from . import charting
from .formatting import gb

_GPU_COLORS = (
    "#3569ed",
    "#0d9e91",
    "#8854da",
    "#ed862b",
    "#0ea5e9",
    "#ec4899",
    "#65a30d",
    "#a16207",
)

_FIELDS = {
    "cpu": ("cpu", "%", 1),
    "ram": ("ram", " GiB", 2),
    "util": ("utilization", "%", 1),
    "mem": ("memory", " GiB", 2),
    "power": ("power", " W", 0),
    "temp": ("temperature", " °C", 0),
}


def gpu_color(index: int) -> str:
    """Keep each device's color stable across charts and the details table."""
    return _GPU_COLORS[index % len(_GPU_COLORS)]


def resource_chart_options(
    key: str,
    overview: Optional[SystemOverview],
    accent: str,
    devices: Sequence[GpuDeviceMetrics] = (),
) -> Optional[Dict[str, Any]]:
    """Plot one host line or one line per GPU at the original sample times."""
    if overview is None or not overview.timestamps:
        return None

    field, unit, digits = _FIELDS[key]
    if key in ("cpu", "ram"):
        traces = [(f"Host {key.upper()}", accent, getattr(overview, field))]
    else:
        traces = [
            (
                f"GPU {device.gpu_idx}",
                gpu_color(device.gpu_idx) if len(devices) > 1 else accent,
                getattr(device, field),
            )
            for device in devices
        ]

    newest = overview.timestamps[-1]
    seconds = [stamp - newest for stamp in overview.timestamps]
    lines = []
    measured = []
    for name, color, metric in traces:
        values = metric.values
        if key in ("ram", "mem"):
            values = tuple(gb(v) for v in values)
        measured.extend(v for v in values if v is not None)
        points = [[t, v] for t, v in zip(seconds, values)]
        line = charting.line_series(name, color, points)
        # A single point or a reading between gaps needs a visible marker.
        markers = len(values) == 1 or None in values
        line.update(smooth=False, showSymbol=markers, symbolSize=5)
        lines.append(line)

    if not measured:
        return None

    options = charting.multi_line_options(unit)
    options["series"] = lines
    options["animation"] = False
    # Short Y labels (e.g. 0%) leave little space for the first clock tick.
    options["grid"]["left"] = 8
    charting.apply_span_axis(
        options, overview.window_s, newest, wall_clock=True
    )
    options["xAxis"]["axisLabel"].update(charting.RESOURCE_AXIS_LABEL)
    if key in ("cpu", "util"):
        low, high, tick = charting.drift_axis_bounds(measured, min_span=10)
        if high > 100:
            low, high = max(0, 100 - 2 * tick), 100
            tick = (high - low) / 2
    else:
        minimum = 5.0
        if key in ("ram", "mem"):
            memory = overview.ram if key == "ram" else overview.gpu_memory
            minimum = 0.02 * (gb(memory.total) or 1)
        low, high, tick = charting.drift_axis_bounds(
            measured, min_span=minimum
        )
    axis = options["yAxis"]
    axis.update(min=low, max=high, interval=tick)
    axis["axisLabel"].update(charting.RESOURCE_AXIS_LABEL)
    axis["axisLabel"][":formatter"] = charting.value_axis_formatter(tick, unit)
    tooltip = options["tooltip"]
    tooltip["confine"] = True
    tooltip[":valueFormatter"] = (
        f"v=>Number.isFinite(v)?v.toFixed({digits})+'{unit}':'—'"
    )
    return options
