# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Shared resource timelines on the original device, host or rank clocks."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

from nicegui import ui

from traceml_ai.renderers.process.dashboard_models import RankSnapshot
from traceml_ai.renderers.shared.run_series import RECENT_WINDOW_S
from traceml_ai.renderers.system.dashboard_models import (
    GpuDeviceMetrics,
    SystemOverview,
)

from . import charting, theme
from .formatting import NA, gb

_SERIES_COLORS = (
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


def series_color(index: int) -> str:
    """Keep each device or rank the same color across metrics."""
    return _SERIES_COLORS[index % len(_SERIES_COLORS)]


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
                series_color(device.gpu_idx) if len(devices) > 1 else accent,
                getattr(device, field),
            )
            for device in devices
        ]

    minimum = 10.0 if unit == "%" else 5.0
    if key in ("ram", "mem"):
        memory = overview.ram if key == "ram" else overview.gpu_memory
        minimum = 0.02 * (gb(memory.total) or 1)
    return _timeline_options(
        [
            (name, color, list(zip(overview.timestamps, metric.values)))
            for name, color, metric in traces
        ],
        window_s=overview.window_s,
        unit=unit,
        digits=digits,
        min_span=minimum,
    )


def trainer_chart_options(
    key: str, ranks: Sequence[RankSnapshot], accent: str
) -> Optional[Dict[str, Any]]:
    """Each rank samples independently, including during CUDA teardown."""
    field = {
        "cpu": "cpu_percent",
        "rss": "ram_bytes",
        "alloc": "allocated_bytes",
        "reserved": "reserved_bytes",
    }[key]
    traces = []
    for rank in ranks:
        color = series_color(rank.global_rank) if len(ranks) > 1 else accent
        samples = [
            (s.timestamp, getattr(s, field))
            for s in rank.samples
            if s.timestamp is not None
        ]
        traces.append((f"Rank {rank.global_rank}", color, samples))
    return _timeline_options(
        traces,
        window_s=RECENT_WINDOW_S,
        unit="%" if key == "cpu" else " GiB",
        digits=1 if key == "cpu" else 2,
        min_span=10.0 if key == "cpu" else 0.01,
    )


def _timeline_options(
    traces: Sequence[Tuple[str, str, Sequence[Tuple[float, Optional[float]]]]],
    *,
    window_s: float,
    unit: str,
    digits: int,
    min_span: float,
) -> Optional[Dict[str, Any]]:
    # Keep one clock across ranks even if the latest reading lacks this metric.
    newest = max(
        (ts for _, _, samples in traces for ts, _ in samples), default=None
    )
    if newest is None:
        return None
    lines = []
    measured = []
    for name, color, samples in traces:
        points = [
            [ts - newest, gb(v) if unit == " GiB" else v] for ts, v in samples
        ]
        values = [value for _, value in points]
        measured.extend(v for v in values if v is not None)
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
    charting.apply_span_axis(options, window_s, newest, wall_clock=True)
    options["xAxis"]["axisLabel"].update(charting.RESOURCE_AXIS_LABEL)
    low, high, tick = charting.drift_axis_bounds(measured, min_span=min_span)
    if unit == "%" and high > 100:
        low, high = max(0, 100 - 2 * tick), 100
        tick = (high - low) / 2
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


def build_metric_card(
    title: str, icon: str, color: str
) -> Tuple[ui.element, ui.html]:
    """The GPU and Trainer selectors share a button and a live reading."""
    card = (
        ui.element("button")
        .classes("glass tml-resource tml-metric-card")
        .props("type=button")
        .style(f"--trace:{color}")
    )
    with card:
        with ui.element("div").classes("tml-resource-title"):
            ui.html(theme.resource_icon(icon, color), sanitize=False)
            ui.label(title)
        reading = ui.html(NA, sanitize=False).classes("tml-reading")
    return card, reading


def build_resource_chart(
    panel: Dict[str, Any], name: str, *, legend: bool = False
) -> None:
    panel[f"{name}_chart"] = ui.echart({}).classes("tml-resource-chart")
    panel[f"{name}_chart"].set_visibility(False)
    panel[f"{name}_empty"] = ui.label("Waiting for data").classes(
        "cmeta tml-resource-chart tml-resource-empty"
    )
    if legend:
        panel[f"{name}_legend"] = ui.html("", sanitize=False).classes(
            "tml-resource-legend"
        )


def update_resource_chart(
    panel: Dict[str, Any],
    name: str,
    options: Optional[Dict[str, Any]],
    *,
    has_data: bool,
) -> None:
    """Replace the series and clear the previous legend on empty windows."""
    chart = panel[f"{name}_chart"]
    empty = panel[f"{name}_empty"]
    chart.set_visibility(options is not None)
    empty.set_visibility(options is None)
    if options is None:
        empty.text = "Not reported" if has_data else "Waiting for data"
        chart.options["series"] = []
    else:
        chart.options.update(options)
    if f"{name}_legend" in panel:
        panel[f"{name}_legend"].content = "".join(
            f'<span style="--trace:{line["lineStyle"]["color"]}">{line["name"]}</span>'
            for line in chart.options["series"]
        )
    chart.update()
