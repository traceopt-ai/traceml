# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Render one GPU metric on the System overview's sample clock."""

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
    "util": ("utilization", "%", 1),
    "mem": ("memory", " GiB", 2),
    "power": ("power", " W", 0),
    "temp": ("temperature", " °C", 0),
}


def gpu_color(index: int) -> str:
    """Keep each device's color stable across charts and the details table."""
    return _GPU_COLORS[index % len(_GPU_COLORS)]


def gpu_chart_options(
    key: str,
    overview: SystemOverview,
    devices: Sequence[GpuDeviceMetrics],
    accent: str,
) -> Optional[Dict[str, Any]]:
    """Plot individual readings, preserving missing samples and genuine zeros."""
    if not overview.timestamps:
        return None

    field, unit, digits = _FIELDS[key]
    newest = overview.timestamps[-1]
    seconds = [stamp - newest for stamp in overview.timestamps]
    lines = []
    measured = []
    for device in devices:
        values = getattr(device, field).values
        if key == "mem":
            values = tuple(gb(v) for v in values)
        measured.extend(v for v in values if v is not None)
        color = gpu_color(device.gpu_idx) if len(devices) > 1 else accent
        points = [[t, v] for t, v in zip(seconds, values)]
        line = charting.line_series(f"GPU {device.gpu_idx}", color, points)
        # A single point or a reading between gaps needs a visible marker.
        markers = len(values) == 1 or None in values
        line.update(smooth=False, showSymbol=markers, symbolSize=5)
        lines.append(line)

    if not measured:
        return None

    options = charting.multi_line_options(unit)
    options["series"] = lines
    options["animation"] = False
    charting.apply_span_axis(options, overview.window_s, newest)
    options["xAxis"]["axisLabel"].update(color="#60728f", fontSize=11)
    if key == "util":
        low, high, tick = charting.drift_axis_bounds(measured, min_span=10)
        if high > 100:
            low, high = max(0, 100 - 2 * tick), 100
            tick = (high - low) / 2
    else:
        minimum = (
            0.02 * (gb(overview.gpu_memory.total) or 1) if key == "mem" else 5
        )
        low, high, tick = charting.drift_axis_bounds(
            measured, min_span=minimum
        )
    axis = options["yAxis"]
    axis.update(min=low, max=high, interval=tick)
    axis["axisLabel"].update(
        {
            ":formatter": charting.value_axis_formatter(tick, unit),
            "color": "#60728f",
            "fontSize": 11,
        }
    )
    tooltip = options["tooltip"]
    tooltip["confine"] = True
    tooltip[":valueFormatter"] = (
        f"v=>Number.isFinite(v)?v.toFixed({digits})+'{unit}':'—'"
    )
    return options
