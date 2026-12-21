# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""System overview, host CPU history and GPU resources."""

from __future__ import annotations

from contextlib import nullcontext
from datetime import datetime
from functools import partial
from typing import Any, Dict, List, Optional, Sequence

from nicegui import ui

from traceml_ai.renderers.system.dashboard_models import (
    GpuDeviceMetrics,
    OverviewMetric,
    RunContext,
    SystemDashboardPayload,
    SystemRollups,
    SystemSeries,
)

from . import charting, theme
from .formatting import (
    NA,
    format_elapsed,
    format_gb_pair,
    format_window,
    num,
)
from .gpu_chart import gpu_chart_options, gpu_color

_GPU_ICON = (
    "M2 5h20v13H2z M7 18v2h9v-2 M12.5 11.5a3 3 0 1 1-6 0 3 3 0 1 1 6 0 M17 9v5"
)
_MEMORY_ICON = (
    "M2 6h20v11H2z M5 17v2m4-2v2m6-2v2m4-2v2 M6 10v3m4-3v3m4-3v3m4-3v3"
)
_CPU_ICON = "M5 5h14v14H5z M9 9h6v6H9z M9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3"

_GPU_TILES = {
    "util": ("GPU utilization", _GPU_ICON, "#0d9e91"),
    "mem": ("GPU memory", _MEMORY_ICON, "#ed862b"),
    "power": ("GPU power", "M14 2 4 14h7l-1 8 10-12h-7z", "#8854da"),
    "temp": (
        "Temperature",
        "M9 14V5a3 3 0 0 1 6 0v9a5 5 0 1 1-6 0M12 11v6",
        "#d75469",
    ),
}

_SYSTEM_TILES = (
    (
        "util",
        *_GPU_TILES["util"],
        "Average utilization",
        "Average across GPUs",
    ),
    (
        "mem",
        *_GPU_TILES["mem"],
        "Peak memory used",
        "Highest usage across GPUs",
    ),
    (
        "cpu",
        "CPU usage",
        _CPU_ICON,
        "#3569ed",
        "Average CPU usage",
        "Host CPU usage",
    ),
    (
        "ram",
        "RAM usage",
        _MEMORY_ICON,
        "#8854da",
        "Peak RAM used",
        "Host RAM in use",
    ),
)

_MONO = "font-family:var(--mono);"
# The CPU heading's and value's tooltips wrap at this width. Each opens
# from its own edge of the card (heading left, value right), flush with its
# text, so that the wrapped text stays over the System card.
_TIP_WRAP = 'max-width="min(320px, 80vw)" :offset="[0, 14]"'
_TIP_FROM_LEFT = f'{_TIP_WRAP} anchor="bottom left" self="top left"'
_TIP_FROM_RIGHT = f'{_TIP_WRAP} anchor="bottom right" self="top right"'


# --- pure display rules ----------------------------------------------------
def format_span(seconds: Optional[float]) -> str:
    """The window a chart covers, as one phrase in its label: 'last 3 min'."""
    if not seconds or seconds <= 0:
        return ""
    if seconds < 90:
        return f"last {seconds:.0f} s"
    return f"last {seconds / 60.0:.0f} min"


def node_scope_text(ctx: Optional[RunContext]) -> str:
    """'node 0 of 2' when the payload dropped other machines, else ''.

    Reads only the System payload's own ``system_node`` (the hosts seen in
    this window); the strip's node count lives on the CONTEXT payload and
    is not this block's to read.
    """
    node = ctx.system_node if ctx is not None else None
    if not isinstance(node, dict):
        return ""
    in_window = int(node.get("nodes_in_window") or 1)
    if in_window <= 1:
        return ""
    rank = node.get("node_rank")
    label = f"node {rank}" if rank is not None else node.get("hostname", "")
    return f"{label} of {in_window}"


def gpu_layout(
    *, has_data: bool, gpu_available: bool, previous: str = ""
) -> str:
    """Which GPU slots the card shows: 'gpu', 'cpu_only' or 'waiting'.

    'cpu_only' needs a sample that says so. A payload without data
    carries ``gpu_available`` at its default False rather than as a
    reading. Before the first sample, folding on it would collapse every
    GPU host's card for one tick and expand it on the next, so the GPU
    slots keep their places and wait.

    Once a sample has said there is no GPU, the fold holds through later
    payloads without data. The compute layer sends one when its reads
    have failed past the stale TTL. A host does not gain a GPU mid-run,
    so going back to waiting would only regrow the GPU slots the fold
    removed, each one showing an absence.
    """
    if gpu_available:
        return "gpu"
    if has_data or previous == "cpu_only":
        return "cpu_only"
    return "waiting"


def cpu_axis_max(values: List[Any]) -> float:
    """Zero-anchored ceiling whose half is a whole percent (0 / 5 / 10)."""
    vals = [float(v) for v in values if v is not None]
    peak = (max(vals) * 1.2) if vals else 0.0
    for top in (4.0, 10.0, 20.0, 30.0, 40.0, 60.0, 80.0, 100.0):
        if peak <= top:
            return top
    return 100.0


def overview_sparkline(
    timestamps: Sequence[float],
    values: Sequence[Optional[float]],
    key: str,
    *,
    min_span: float = 0.0,
) -> str:
    """Draw a time-scaled trace, breaking the line at missing samples."""
    measured = [v for v in values if v is not None]
    if not measured:
        return ""
    low, high = min(measured), max(measured)
    if high > low:
        low, high, _ = charting.drift_axis_bounds(measured, min_span=min_span)
    span = timestamps[-1] - timestamps[0]
    lines, fills = [], []
    for i, (timestamp, value) in enumerate(zip(timestamps, values)):
        if value is None:
            continue
        x = f"{100 * (timestamp - timestamps[0]) / span:.1f}" if span else "50"
        y = 38 - 34 * (value - low) / (high - low) if high > low else 21
        point = f"{x},{y:.1f}"
        if i == 0 or values[i - 1] is None:
            # A round cap makes an isolated reading visible.
            lines.append(f"M{point}l0,0")
            fills.append(f"M{x},46L{point}")
        else:
            lines.append(f"L{point}")
            fills.append(f"L{point}")
        if i + 1 == len(values) or values[i + 1] is None:
            fills.append("V46Z")

    return (
        '<svg class="tml-trend" aria-hidden="true" viewBox="0 0 100 46" preserveAspectRatio="none">'
        f'<defs><linearGradient id="tml-fill-{key}" x2="0" y2="1">'
        '<stop stop-color="currentColor" stop-opacity=".18"/>'
        '<stop offset="1" stop-color="currentColor" stop-opacity="0"/>'
        "</linearGradient></defs>"
        f'<path d="{"".join(fills)}" fill="url(#tml-fill-{key})"/>'
        f'<path d="{"".join(lines)}" fill="none" stroke="currentColor" stroke-width="{4 if len(measured) == 1 else 1.7}" '
        'vector-effect="non-scaling-stroke" stroke-linecap="round" stroke-linejoin="round"/></svg>'
    )


# Host CPU is psutil.cpu_percent(): the mean across logical cores, where 100%
# means all cores are fully used. Process CPU uses per-rank semantics.
CPU_LABEL = "cpu utilization"
CPU_DEFINITION = (
    "Average utilization across logical CPU cores. 100% means all cores "
    "are fully utilized."
)


def _device_summary(devices: Sequence[GpuDeviceMetrics]) -> str:
    """Show the same window as the chart, with all four metrics per GPU."""
    rows = []
    for device in devices:
        idx = device.gpu_idx
        memory = " ".join(format_gb_pair(device.memory.value, None)).rstrip()
        rows.append(
            f'<tr><th scope="row" style="--trace:{gpu_color(idx)}"><span>GPU </span>{idx}</th>'
            f'<td>{num(device.utilization.value, "{:.1f}%")}</td>'
            f"<td>{memory}</td>"
            f'<td>{num(device.power.value, "{:.0f} W")}</td>'
            f'<td>{num(device.temperature.value, "{:.0f} °C")}</td></tr>'
        )
    return (
        '<table><caption class="ctitle">Device summary</caption>'
        '<thead><tr><th scope="col">GPU</th>'
        '<th scope="col">Avg util<span>ization</span></th>'
        '<th scope="col">Peak mem<span>ory</span></th>'
        '<th scope="col">Avg power</th>'
        '<th scope="col">Peak temp<span>erature</span></th></tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table>'
    )


# --- relative time axis ----------------------------------------------------
def _newest_epoch(x_time: List[str]) -> Optional[float]:
    """Epoch seconds of the newest parseable stamp, for the clock axis."""
    for value in reversed(x_time):
        try:
            return datetime.fromisoformat(value).timestamp()
        except Exception:
            continue
    return None


def _relative_seconds(x_time: List[str]) -> List[Optional[float]]:
    """Seconds before the newest sample (<= 0), aligned with ``x_time``."""
    stamps: List[Optional[float]] = []
    for s in x_time:
        try:
            stamps.append(datetime.fromisoformat(s).timestamp())
        except Exception:
            stamps.append(None)
    present = [t for t in stamps if t is not None]
    if not present:
        return []
    last = max(present)
    return [t - last if t is not None else None for t in stamps]


def _apply_span_axis(
    options: Dict[str, Any], span: float, newest_epoch: Optional[float] = None
) -> None:
    """Pin a chart to its span and label it in wall-clock time.

    The x values are seconds before the newest sample, which keeps the
    series arithmetic simple, but a reader debugging a slowdown needs the
    clock: it is what their logs and every other dashboard are keyed on,
    and it is what the Process block beside this one already shows. The
    formatters convert on the fly from the newest sample's epoch, and the
    hover label carries both readings ("19:10 · 45 min ago") so the axis
    and the tooltip never speak two different vocabularies.
    """
    span = max(float(span), 1.0)
    axis = options["xAxis"]
    axis["min"] = -span
    axis["max"] = 0
    axis["interval"] = span / 3.0
    if newest_epoch is None:
        axis["axisLabel"]["show"] = False
        return
    axis["axisLabel"]["show"] = True
    clock = (
        "const d=new Date((%f+%%s)*1000);const q=n=>('0'+n).slice(-2);"
        "const c=q(d.getHours())+':'+q(d.getMinutes())%s;"
        % (float(newest_epoch), "+':'+q(d.getSeconds())" if span < 600 else "")
    )
    axis["axisLabel"][":formatter"] = "v=>{%s return c;}" % (clock % "v")
    pointer = options.get("tooltip", {}).get("axisPointer", {}).get("label")
    if pointer is not None:
        pointer[":formatter"] = (
            "p=>{%s const s=Math.round(-p.value);"
            "return c+(s<1?' · now':(s<120?' · '+s+' s ago':"
            "' · '+Math.floor(s/60)+' min ago'));}" % (clock % "p.value")
        )


# --- build / update --------------------------------------------------------
def _tile_title(title: str, icon: str, color: str) -> None:
    ui.html(
        f'<svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" '
        f'fill="none" stroke="{color}" stroke-width="1.7"><path d="{icon}"/></svg>',
        sanitize=False,
    )
    ui.label(title)


def _build_overview(panel: Dict[str, Any]) -> None:
    """Create the four cards once. Only readings and status change on each tick."""
    with ui.element("div").classes("tml-system-head"):
        ui.label("System").classes("ctitle")
        panel["note"] = ui.label("waiting for data").classes("cmeta")
        with ui.element("div").classes("cmeta tml-system-window"):
            ui.icon("schedule", size="15px")
            panel["window"] = ui.label("")

    with ui.element("div").classes("tml-system-grid") as grid:
        panel["grid"] = grid
        for key, title, icon, color, summary, point in _SYSTEM_TILES:
            tile = (
                ui.element("article")
                .classes("glass tml-resource")
                .style(f"--trace:{color}")
            )
            panel["tile_els"][key] = tile
            with tile:
                with ui.element("div").classes("tml-resource-title"):
                    _tile_title(title, icon, color)
                    info = (
                        ui.element("button")
                        .classes("tml-info")
                        .props(f'type=button aria-label="About {title}"')
                    )
                    with info:
                        ui.icon("info_outline", size="17px")
                        with (
                            ui.tooltip()
                            .classes("tml-resource-tip")
                            .props(
                                'anchor="top middle" self="bottom middle"'
                            ) as tip
                        ):
                            ui.label("Value")
                            ui.label(summary)
                            ui.label("Each point")
                            panel["points"][key] = ui.label(point)
                    # Quasar handles hover. Keep taps and keyboard access local.
                    for event in ("focus", "click"):
                        info.on(
                            event,
                            js_handler=f"() => getElement({tip.id}).show()",
                        )
                    for event in ("blur", "keydown.esc"):
                        info.on(
                            event,
                            js_handler=f"() => getElement({tip.id}).hide()",
                        )
                panel["tiles"][key] = ui.html(NA, sanitize=False).classes(
                    "tml-reading"
                )


def build_system_section(
    overview_slot: Optional[ui.element] = None,
    *,
    gpu_slot: Optional[ui.element] = None,
    host_slot: Optional[ui.element] = None,
) -> Dict[str, Any]:
    """Build the overview and both detail views for one System subscription."""
    panel: Dict[str, Any] = {
        "tiles": {},
        "tile_els": {},
        "points": {},
        "gpu_layout": "gpu",
        "_cpu_sig": None,
    }
    with (
        overview_slot
        if overview_slot is not None
        else ui.element("section").classes("w-full")
    ):
        _build_overview(panel)

    with host_slot if host_slot is not None else nullcontext():
        _build_cpu_details(panel)
    with gpu_slot if gpu_slot is not None else nullcontext():
        _build_gpu_details(panel)
    return panel


def _build_cpu_details(panel: Dict[str, Any]) -> None:
    with ui.element("section").classes("glass reveal tml-system-details"):
        cpu = (
            ui.expansion("CPU utilization")
            .classes("w-full tml-exp tml-exp-flush")
            .props("dense expand-icon-class=text-grey-6")
            .style("margin-top:2px;")
        )
        with cpu.add_slot("header"):
            with (
                ui.row()
                .classes("w-full items-center")
                .style("gap:10px; min-width:0;")
            ):
                ui.label("CPU utilization").classes("tml-exp-title")
                hint = ui.label("click to open").classes("cmeta")
        cpu.on_value_change(
            lambda event: hint.set_text(
                "click to close" if event.value else "click to open"
            )
        )
        panel["cpu_hint"] = hint
        panel["cpu"] = cpu
        with cpu:
            with (
                ui.row()
                .classes("w-full items-baseline")
                .style("gap:8px; margin:2px 0 2px;")
            ):
                panel["cpu_label"] = ui.label(CPU_LABEL).classes("estlabel")
                # One tooltip element per label, retitled on update: calling
                # .tooltip() on every tick would add a new element each time.
                with panel["cpu_label"]:
                    panel["cpu_label_tip"] = ui.tooltip(CPU_DEFINITION).props(
                        _TIP_FROM_LEFT
                    )
                ui.element("div").style("flex:1;")
                # The value says which statistic it is: a window median sits
                # beside a line whose last point is the newest sample. On a
                # narrow card the row wraps; margin-left:auto keeps the value
                # at the right edge on its own line.
                with ui.element("div").style(
                    "display:flex; align-items:baseline; gap:6px; "
                    "margin-left:auto;"
                ):
                    panel["cpu_value_name"] = ui.label("").classes("estlabel")
                    panel["cpu_value"] = ui.label("").style(
                        f"{_MONO} font-size:var(--text-sm); font-weight:600; "
                        "color:var(--ink);"
                    )
                    panel["cpu_value_tip"] = ui.tooltip("").props(
                        _TIP_FROM_RIGHT
                    )
            panel["cpu_chart"] = ui.echart(
                charting.span_line_options(theme.C_CPU, "%")
            ).style("height:92px; width:100%;")
        # A chart built inside a collapsed panel has no width until it opens.
        cpu.on(
            "after-show", lambda: panel["cpu_chart"].run_chart_method("resize")
        )


def _build_gpu_details(panel: Dict[str, Any]) -> None:
    panel["gpu_metric"] = "util"
    panel["gpu_cards"] = {}
    panel["gpu_readings"] = {}
    with ui.element("section").classes("tml-gpu-view") as container:
        panel["gpu_container"] = container
        with ui.element("div").classes("tml-system-head"):
            panel["gpu_note"] = ui.label("").classes("cmeta")
            with ui.element("div").classes("cmeta tml-system-window"):
                ui.icon("schedule", size="15px")
                panel["gpu_window"] = ui.label("")
        with ui.element("div").classes("tml-system-grid"):
            for key, (title, icon, color) in _GPU_TILES.items():
                pressed = "true" if key == panel["gpu_metric"] else "false"
                card = (
                    ui.element("button")
                    .classes("glass tml-resource tml-gpu-card")
                    .props(f'type=button aria-pressed="{pressed}"')
                    .style(f"--trace:{color}")
                )
                card.on("click", partial(_select_gpu_metric, panel, key))
                panel["gpu_cards"][key] = card
                with card:
                    with ui.element("div").classes("tml-resource-title"):
                        _tile_title(title, icon, color)
                    panel["gpu_readings"][key] = ui.html(
                        NA, sanitize=False
                    ).classes("tml-reading")

        with ui.element("section").classes("glass tml-system-details"):
            with ui.element("div").classes("tml-system-head"):
                panel["gpu_title"] = ui.label(_GPU_TILES["util"][0]).classes(
                    "ctitle"
                )
                panel["gpu_limit"] = ui.label("").classes("cmeta")
            panel["gpu_chart"] = ui.echart(
                charting.multi_line_options("%")
            ).classes("tml-gpu-chart")
            panel["gpu_chart"].set_visibility(False)
            panel["gpu_empty"] = ui.label("Waiting for data").classes(
                "cmeta tml-gpu-chart tml-gpu-empty"
            )
            # A wrapping legend keeps each device visible on narrow screens.
            panel["gpu_legend"] = ui.html("", sanitize=False).classes(
                "tml-gpu-legend"
            )

        panel["device_summary"] = ui.html("", sanitize=False).classes(
            "glass tml-device-summary"
        )
        panel["device_summary"].set_visibility(False)


def _set_gpu_layout(panel: Dict[str, Any], layout: str) -> None:
    """Keep placeholders until the host reports whether it has GPUs."""
    if panel.get("gpu_layout") == layout:
        return
    panel["gpu_layout"] = layout
    panel["_overview"] = None
    kept = layout != "cpu_only"
    if "gpu_tab" in panel:
        tabs = panel["resource_tabs"]
        if not kept and tabs.value == "GPUs":
            tabs.set_value("Host system")
        panel["gpu_tab"].set_visibility(kept)

    panel["grid"].classes(
        replace="tml-system-grid" if kept else "tml-system-grid tml-two"
    )
    for key in ("util", "mem"):
        panel["tile_els"][key].style(f"display:{'block' if kept else 'none'};")
    panel["gpu_container"].style(f"display:{'block' if kept else 'none'};")


def _update_cpu_chart(
    panel: Dict[str, Any],
    roll: SystemRollups,
    series: SystemSeries,
    *,
    changed: bool,
    secs: List[Optional[float]],
    span: float,
    newest_epoch: Optional[float],
    whole_run: bool,
) -> None:
    """Update the CPU trace, axis, value and label for the selected view."""
    cpu = list(series.cpu)
    run = series.cpu_run
    run_t = list(run.t)
    run_avg = list(run.avg)
    run_max = list(run.max)
    run_span = float(run.span_s)
    chart = panel["cpu_chart"]

    if changed and whole_run:
        newest = run_t[-1]
        chart.options["series"][0]["data"] = [
            [t - newest, value] for t, value in zip(run_t, run_avg)
        ]
        _apply_span_axis(chart.options, run_span, newest)
        # Peaks are not drawn, but they keep a smoothed spike inside the axis.
        ymax = cpu_axis_max(run_max or run_avg)
    elif changed:
        chart.options["series"][0]["data"] = [
            [second, value]
            for second, value in zip(secs, cpu)
            if second is not None
        ]
        _apply_span_axis(chart.options, span, newest_epoch)
        ymax = cpu_axis_max(cpu)
    if changed:
        chart.options["yAxis"]["max"] = ymax
        chart.options["yAxis"]["interval"] = ymax / 2.0
        chart.update()

    # The window median, over the same samples the recent chart draws and
    # the span its heading names. It stays the recent median when the chart
    # shows whole-run history, so there the label names its window.
    cpu_p50 = roll.cpu.p50 if roll.cpu else None
    span_words = format_span(span)
    if cpu_p50 is None:
        panel["cpu_value"].text = ""
        panel["cpu_value_name"].text = ""
        panel["cpu_value_tip"].text = ""
    else:
        panel["cpu_value"].text = f"{cpu_p50:.0f}%"
        if not whole_run:
            panel["cpu_value_name"].text = "median"
            scope = "in the chart window" + (
                f", the {span_words}" if span_words else ""
            )
        elif span_words:
            panel["cpu_value_name"].text = f"median · {span_words}"
            scope = f"in the {span_words}"
        else:
            panel["cpu_value_name"].text = "median"
            scope = "in the recent window"
        panel["cpu_value_tip"].text = (
            f"Median of the samples {scope}. {CPU_DEFINITION}"
        )
    if whole_run:
        window = format_window(run.window_s)
        panel["cpu_label"].text = f"{CPU_LABEL} · recent history" + (
            f" · rolling {window}" if window else ""
        )
        # A clause whose span or window formats empty is left out rather
        # than printed as a dangling "previous ." phrase.
        history = format_span(run_span)[5:]
        tip = [f"Available history, {history}."] if history else []
        if window:
            tip.append(f"Each point averages the previous {window}.")
        panel["cpu_label_tip"].text = " ".join(tip + [CPU_DEFINITION])
    else:
        panel["cpu_label"].text = (
            f"{CPU_LABEL} · {span_words}" if span_words else CPU_LABEL
        )
        panel["cpu_label_tip"].text = CPU_DEFINITION


def _metric_content(
    key: str,
    metric: Optional[OverviewMetric],
    timestamps: Sequence[float],
    *,
    caption: str = "",
) -> str:
    """Format the same reading and sparkline for Overview and Resources."""
    if metric is None or metric.value is None:
        return NA
    if key in ("mem", "ram"):
        number, unit = format_gb_pair(metric.value, metric.total)
        unit = unit.replace(".0 GiB", " GiB")
        min_span = 0.02 * (metric.total or metric.value)
    elif key in ("power", "temp"):
        number = f"{metric.value:.0f}"
        unit = "W" if key == "power" else "°C"
        min_span = 5.0
    else:
        number, unit = f"{metric.value:.1f}", "%"
        min_span = 5.0

    # Both tabs can be mounted at once. SVG gradient IDs must be unique.
    svg_id = f"gpu-{key}" if caption else key
    trend = overview_sparkline(
        timestamps, metric.values, svg_id, min_span=min_span
    )
    label = f'<div class="cmeta">{caption}</div>' if caption else ""
    return f'<div class="kval">{theme.kval(number, unit)}{label}</div>{trend}'


def _update_system_tiles(
    panel: Dict[str, Any], data: SystemDashboardPayload, layout: str
) -> None:
    roll = data.rollups
    overview = data.overview
    notes = []
    node_note = node_scope_text(roll.ctx)
    if node_note:
        notes.append(node_note)
    live = roll.node_liveness
    if live is not None and live.state == "stale":
        age = format_elapsed(live.age_s) if live.age_s is not None else ""
        notes.append(f"not reporting for {age}" if age else "not reporting")
    if roll.status:
        notes.append(roll.status)
    if not data.window_len and not roll.status:
        notes.append("waiting for data")
    elif roll.gpus_unreported:
        notes.append("GPU sample unreported")
    elif roll.gpus:
        total = len(roll.gpus)
        reporting = sum(g.reported for g in roll.gpus)
        if reporting < total:
            notes.append(f"Latest sample: {reporting}/{total} GPUs reporting")
    panel["note"].text = " · ".join(notes)
    panel["gpu_note"].text = (
        panel["note"].text if data.window_len else roll.status or ""
    )

    single = len(roll.gpus) == 1
    panel["points"]["util"].text = (
        "GPU utilization" if single else "Average across GPUs"
    )
    panel["points"]["mem"].text = (
        "GPU memory used" if single else "Highest usage across GPUs"
    )
    devices = len(data.gpu_devices)
    if overview is not None and (overview, devices) == panel.get("_overview"):
        return
    panel["_overview"] = (overview, devices)
    panel["window"].text = (
        f"Last {overview.window_s:g} seconds" if overview else ""
    )
    panel["gpu_window"].text = panel["window"].text
    timestamps = overview.timestamps if overview else ()
    metrics = {}
    if overview:
        metrics = {
            "util": overview.gpu_util,
            "mem": overview.gpu_memory,
            "power": overview.gpu_power,
            "temp": overview.gpu_temperature,
            "cpu": overview.cpu,
            "ram": overview.ram,
        }
    for key, tile in panel["tiles"].items():
        if layout == "cpu_only" and key in ("util", "mem"):
            tile.content = ""
        else:
            tile.content = _metric_content(key, metrics.get(key), timestamps)

    average = "Average per GPU" if devices > 1 else "Average"
    for key, tile in panel["gpu_readings"].items():
        caption = average if key in ("util", "power") else "Peak"
        tile.content = _metric_content(
            key, metrics.get(key), timestamps, caption=caption
        )


def _select_gpu_metric(panel: Dict[str, Any], key: str) -> None:
    """Switch the current client's chart immediately using its latest payload."""
    if key == panel["gpu_metric"]:
        return
    panel["gpu_metric"] = key
    for name, card in panel["gpu_cards"].items():
        card.props(f'aria-pressed="{str(name == key).lower()}"')
    _update_gpu_chart(panel)


def _update_gpu_chart(panel: Dict[str, Any]) -> None:
    key = panel["gpu_metric"]
    title, _, accent = _GPU_TILES[key]
    panel["gpu_title"].text = title
    data = panel.get("gpu_data")
    if data is None:
        return
    overview = data.overview if panel["gpu_layout"] == "gpu" else None
    devices = data.gpu_devices
    limit_text = ""
    if key == "power" and devices:
        # A host-wide maximum is not necessarily every board's limit.
        limits = {g.gpu_idx: g.power_limit for g in data.rollups.gpus}
        common = {limits.get(g.gpu_idx) for g in devices}
        if len(common) == 1 and None not in common:
            limit = common.pop()
            suffix = " per GPU" if len(devices) > 1 else ""
            limit_text = f"{limit:g} W limit{suffix}"
    panel["gpu_limit"].text = limit_text

    # Devices can change while their combined average stays the same.
    signature = (key, overview, devices)
    if signature == panel.get("_gpu_sig"):
        return
    chart = panel["gpu_chart"]
    empty = panel["gpu_empty"]
    options = (
        gpu_chart_options(key, overview, devices, accent) if overview else None
    )
    chart.set_visibility(options is not None)
    empty.set_visibility(options is None)
    if options is None:
        empty.text = "Not reported" if overview else "Waiting for data"
        chart.options["series"] = []
    else:
        chart.options.update(options)
    panel["gpu_legend"].content = "".join(
        f'<span style="--trace:{line["lineStyle"]["color"]}">{line["name"]}</span>'
        for line in chart.options["series"]
    )
    chart.update()
    panel["_gpu_sig"] = signature


def update_system_section(panel: Dict[str, Any], data: Any) -> None:
    """Coordinate System presentation updates from one computed payload."""
    if not isinstance(data, SystemDashboardPayload):
        return
    roll = data.rollups
    series = data.series
    gpu_on = data.gpu_available
    has_data = bool(data.window_len)
    layout = gpu_layout(
        has_data=has_data,
        gpu_available=gpu_on,
        previous=panel.get("gpu_layout", ""),
    )
    _set_gpu_layout(panel, layout)

    x_time = list(series.x_time)
    secs = _relative_seconds(x_time)
    newest_epoch = _newest_epoch(x_time)
    present = [second for second in secs if second is not None]
    span = -min(present) if present else 0.0

    # The UI timer is faster than sampling; avoid resending unchanged charts.
    signature = (
        series.x_time,
        series.cpu,
        series.cpu_run_mode,
        series.cpu_run,
    )
    changed = signature != panel["_cpu_sig"]
    panel["_cpu_sig"] = signature

    _update_cpu_chart(
        panel,
        roll,
        series,
        changed=changed,
        secs=secs,
        span=span,
        newest_epoch=newest_epoch,
        whole_run=series.cpu_run_mode == "retained",
    )
    _update_system_tiles(panel, data, layout)
    if panel.get("gpu_data") is not data:
        devices = data.gpu_devices
        summary = panel["device_summary"]
        show_summary = layout == "gpu" and len(devices) > 1
        summary.set_visibility(show_summary)
        summary.content = _device_summary(devices) if show_summary else ""
        panel["gpu_data"] = data
    _update_gpu_chart(panel)
