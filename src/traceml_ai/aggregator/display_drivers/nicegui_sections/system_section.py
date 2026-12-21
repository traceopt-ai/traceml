# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""System overview and collapsible host CPU, GPU power and device details."""

from __future__ import annotations

import math
from contextlib import nullcontext
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from nicegui import ui

from traceml_ai.renderers.system.dashboard_models import (
    GpuRow,
    RunContext,
    SystemDashboardPayload,
    SystemRollups,
    SystemSeries,
)

from . import charting, theme
from .formatting import format_elapsed, format_gb_pair, format_window, gb

_GPU_ICON = (
    "M2 5h20v13H2z M7 18v2h9v-2 M12.5 11.5a3 3 0 1 1-6 0 3 3 0 1 1 6 0 M17 9v5"
)
_MEMORY_ICON = (
    "M2 6h20v11H2z M5 17v2m4-2v2m6-2v2m4-2v2 M6 10v3m4-3v3m4-3v3m4-3v3"
)
_CPU_ICON = "M5 5h14v14H5z M9 9h6v6H9z M9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3"

_SYSTEM_TILES = (
    (
        "util",
        "GPU utilization",
        _GPU_ICON,
        "#0d9e91",
        "Average utilization",
        "Average across GPUs",
    ),
    (
        "mem",
        "GPU memory",
        _MEMORY_ICON,
        "#ed862b",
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

_GPU_COLORS = (
    "#f97316",
    "#3b82f6",
    "#10b981",
    "#a855f7",
    "#0d9488",
    "#0ea5e9",
    "#eab308",
    "#ec4899",
)
_LIMIT_RED = "#dc2626"
# The floor reference is deliberately not red: red belongs to the limit.
_FLOOR_GREY = "#94a3b8"
_MONO = "font-family:var(--mono);"
# The CPU heading's and value's tooltips wrap at this width. Each opens
# from its own edge of the card (heading left, value right), flush with its
# text, so that the wrapped text stays over the System card.
_TIP_WRAP = 'max-width="min(320px, 80vw)" :offset="[0, 14]"'
_TIP_FROM_LEFT = f'{_TIP_WRAP} anchor="bottom left" self="top left"'
_TIP_FROM_RIGHT = f'{_TIP_WRAP} anchor="bottom right" self="top right"'


# --- pure display rules ----------------------------------------------------
def gpu_color(index: int) -> str:
    return _GPU_COLORS[int(index) % len(_GPU_COLORS)]


def format_span(seconds: Optional[float]) -> str:
    """The window a chart covers, as one phrase in its label: 'last 3 min'."""
    if not seconds or seconds <= 0:
        return ""
    if seconds < 90:
        return f"last {seconds:.0f} s"
    return f"last {seconds / 60.0:.0f} min"


def disclosure_text(
    gpus: Sequence[GpuRow],
    roll: SystemRollups,
    *,
    is_open: bool,
) -> str:
    """Header of GPU details: the utilisation range, and nothing else.

    The range is read from the payload rather than recomputed. Computing
    it here made a SECOND definition of "the spread across GPUs" living
    beside ``gpu_delta``, and the two could disagree: this is the range of
    window medians, that is the 95th percentile of per-tick max minus min.
    Both are legitimate; two unnamed ones on one card were not.

    The text reports the observed range without assigning a verdict. Its
    tail reflects the disclosure's current state, including user changes.
    """
    n = len(gpus)
    if n == 0:
        return ""
    tail = " · click to close" if is_open else " · click to open"
    if n == 1:
        return "1 GPU" + tail
    span = roll.util_range
    if not span:
        return f"{n} GPUs" + tail
    low, high = span
    return f"{n} GPUs · util {low:.0f} to {high:.0f}%" + tail


def section_hint(is_open: bool) -> str:
    """Header tail of the CPU and power sections, worded like the GPU rows."""
    return "click to close" if is_open else "click to open"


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


def should_auto_open(*, prev_over: bool, over: bool) -> bool:
    """Open on the rising edge only: never fight a user who closed it."""
    return bool(over and not prev_over)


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


def power_axis_bounds(
    values: List[Optional[float]], limit: Optional[float]
) -> Tuple[float, float, float]:
    """(min, max, tick) in round watts that keep data and limit in frame.

    At most four intervals of a round size (10 / 20 / 25 / 50 W), the
    bounds multiples of it, so labels read 40 / 60 / 80 / 100 / 120 and
    never 20 / 50 / 110.
    """
    vals = [float(v) for v in values if v is not None]
    if limit is not None:
        vals.append(float(limit))
    if not vals:
        return (0.0, 100.0, 50.0)
    low = max(0.0, min(vals) - 5.0)
    high = max(vals) + 5.0
    for tick in (10.0, 20.0, 25.0, 50.0, 100.0, 250.0, 500.0):
        lo = math.floor(low / tick) * tick
        hi = math.ceil(high / tick) * tick
        if hi <= lo:
            hi = lo + tick
        if (hi - lo) / tick <= 4:
            return (lo, hi, tick)
    return (lo, hi, tick)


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


def odd_ones_out(roll: SystemRollups) -> set:
    """GPU indices the computer marked as the smaller utilisation group.

    Read, not derived. The rule splits at the midpoint between the lowest
    and highest per-GPU median and selects the smaller side, which derives
    a threshold and then picks entities by it. That is the shape of a
    diagnosis rule, so it moved to the compute layer unchanged; this reads
    the answer.
    """
    return {int(i) for i in roll.odd_gpus}


# Host CPU is psutil.cpu_percent(): the mean across logical cores, where 100%
# means all cores are fully used. Process CPU uses per-rank semantics.
CPU_LABEL = "cpu utilization"
CPU_DEFINITION = (
    "Average utilization across logical CPU cores. 100% means all cores "
    "are fully utilized."
)

# Absent value marker. "n/a" rather than a dash: the Process card on the
# same page already reads "N/A", and one page should not spell absence two
# ways.
NA = "n/a"


def _num(value: Any, fmt: str = "{:.0f}") -> str:
    return fmt.format(float(value)) if value is not None else NA


def power_value_text(now: Optional[float], limit: Optional[float]) -> str:
    """The current power reading, with its limit when one is reported.

    Empty when there is no reading, so the heading never shows a made-up 0.
    """
    if now is None:
        return ""
    if limit:
        return f"{now:.0f} / {limit:.0f} W"
    return f"{now:.0f} W"


def rows_html(
    gpus: Sequence[GpuRow],
    power_series: List[Dict[str, Any]],
    roll: SystemRollups,
) -> str:
    """Build GPU rows and highlight the smaller side of a wide util split.

    Both the decision to highlight and the choice of which GPUs arrive on
    the payload. The card used to hold a threshold of its own and compare
    the spread against it, which is a severity call in the one layer that
    may not make one.

    Absent values use ``NA`` and are never represented as zero.
    """
    series_by_idx = {
        int(p.get("gpu_idx", -1)): p.get("values") or []
        for p in power_series or []
    }
    marked = odd_ones_out(roll) if roll.rows_over else set()
    head = (
        "<tr><th>gpu</th><th>util</th><th>power trend</th>"
        "<th>mem GiB</th><th>temp °C</th><th>W / limit</th></tr>"
    )
    rows = []
    for g in gpus:
        idx = int(g.gpu_idx)
        color = gpu_color(idx)
        used, total = g.mem_used, g.mem_total
        if used is not None and total:
            mem = f"{gb(used):.2f} / {gb(total):.1f}"
        elif used is not None:
            mem = f"{gb(used):.2f}"
        else:
            mem = NA
        power, limit = g.power, g.power_limit
        if power is not None and limit:
            watts = f"{power:.0f} / {limit:.0f}"
        elif power is not None:
            watts = f"{power:.0f} W"
        else:
            watts = NA
        util = g.util_p50
        if util is None:
            util = g.util_now
        cls = ' class="tml-mark"' if idx in marked else ""
        rows.append(
            f"<tr{cls}>"
            f'<td><span style="color:{color}">■</span> gpu{idx}</td>'
            f'<td class="tml-util">{_num(util)}</td>'
            f"<td>{charting.sparkline_svg(series_by_idx.get(idx, []), color)}</td>"
            f"<td>{mem}</td><td>{_num(g.temp)}</td><td>{watts}</td>"
            "</tr>"
        )
    return f'<table class="tml-gpus">{head}{"".join(rows)}</table>'


# --- relative time axis ----------------------------------------------------
def shared_run_axis(
    run_t: List[float], prun: List[Dict[str, Any]]
) -> Optional[Tuple[float, float]]:
    """One (anchor, span) covering both whole-run series.

    Returns the newest clock across the two and the reach back to the
    oldest, so both charts can be pinned to the same interval.
    """
    starts = [run_t[0]] + [e["t"][0] for e in prun if e.get("t")]
    ends = [run_t[-1]] + [e["t"][-1] for e in prun if e.get("t")]
    if not starts or not ends:
        return None
    newest = max(ends)
    return (newest, max(newest - min(starts), 1.0))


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
def _collapsible(
    title: str,
    *,
    margin_top: str,
    hint_text: Callable[[bool], str],
    flush: bool = False,
) -> Tuple[Any, Any]:
    """One section of the card: a header that opens and closes its content.

    The CPU, power and GPU sections share this header so they read alike:
    the title, then a muted hint from ``hint_text(is_open)``, rewritten as
    soon as the section opens or closes. ``flush`` drops the content's
    side padding so a chart keeps the full card width it had before it
    was put in a section. Returns the expansion and the hint label.
    """
    hint: Any = None

    def on_change(event: Any) -> None:
        if hint is not None:
            hint.text = hint_text(bool(event.value))

    exp = (
        ui.expansion(title, on_value_change=on_change)
        .classes("w-full tml-exp" + (" tml-exp-flush" if flush else ""))
        .props("dense expand-icon-class=text-grey-6")
        .style(f"margin-top:{margin_top};")
    )
    with exp.add_slot("header"):
        with (
            ui.row()
            .classes("w-full items-center")
            .style("gap:10px; min-width:0;")
        ):
            ui.label(title).classes("tml-exp-title")
            hint = ui.label(hint_text(False)).classes("cmeta")
    return exp, hint


def _rows_hint(panel: Dict[str, Any], is_open: bool) -> str:
    """GPU details header for the GPUs the last update described."""
    described = panel.get("_rows_described")
    if described is None:
        return ""
    gpus, roll = described
    return disclosure_text(gpus, roll, is_open=is_open)


def _resize_on_open(exp: Any, chart: Any) -> None:
    """Redraw the chart at its real width once its section has opened.

    A chart built inside a closed section has no width yet. Quasar fires
    ``after-show`` in the browser when the section finishes opening.
    """
    exp.on("after-show", lambda: chart.run_chart_method("resize"))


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
                    ui.html(
                        f'<svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" '
                        f'fill="none" stroke="{color}" stroke-width="1.7"><path d="{icon}"/></svg>',
                        sanitize=False,
                    )
                    ui.label(title)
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
        "_over": False,
        "_sig": None,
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
        cpu, panel["cpu_hint"] = _collapsible(
            "CPU utilization",
            margin_top="2px",
            hint_text=section_hint,
            flush=True,
        )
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
        _resize_on_open(cpu, panel["cpu_chart"])


def _build_gpu_details(panel: Dict[str, Any]) -> None:
    with ui.element("section").classes("glass reveal tml-system-details"):
        power, panel["power_hint"] = _collapsible(
            "GPU power",
            margin_top="2px",
            hint_text=section_hint,
            flush=True,
        )
        panel["power"] = power
        with power:
            panel["power_head"] = (
                ui.row()
                .classes("w-full items-baseline")
                .style("gap:8px; margin:8px 0 2px;")
            )
            with panel["power_head"]:
                panel["power_label"] = ui.label("gpu power · per GPU").classes(
                    "estlabel"
                )
                with panel["power_label"]:
                    panel["power_label_tip"] = ui.tooltip("").props(
                        _TIP_FROM_LEFT
                    )
                ui.element("div").style("flex:1;")
                panel["power_value"] = ui.label("").style(
                    f"{_MONO} font-size:var(--text-sm); font-weight:600; "
                    "color:var(--ink);"
                )
            panel["power_chart"] = ui.echart(
                charting.multi_line_options(" W")
            ).style("height:150px; width:100%;")
            # Shown only in the waiting layout, at the chart's height, so a GPU
            # host's chart replaces it without moving anything below.
            panel["power_placeholder"] = ui.label("waiting for data").style(
                "font-family:var(--sans); font-size:var(--text-sm); color:var(--muted); height:150px; "
                "width:100%; display:none; align-items:center; "
                "justify-content:center;"
            )

        exp, panel["rows_hint"] = _collapsible(
            "GPU details",
            margin_top="2px",
            hint_text=lambda is_open: _rows_hint(panel, is_open),
        )
        with exp:
            panel["rows_html"] = ui.html("", sanitize=False).classes(
                "w-full overflow-x-auto"
            )
        panel["rows"] = exp
        panel["rows_placeholder"] = ui.label("GPU details").style(
            "font-family:var(--sans); font-size:var(--text-sm); color:var(--muted); margin-top:6px; "
            "padding:4px 2px; display:none;"
        )


def _set_gpu_layout(panel: Dict[str, Any], layout: str) -> None:
    """Keep placeholders until the host reports whether it has GPUs."""
    if panel.get("gpu_layout") == layout:
        return
    panel["gpu_layout"] = layout
    panel["_overview"] = None
    gpu = layout == "gpu"
    waiting = layout == "waiting"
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
    panel["power"].style(f"display:{'block' if kept else 'none'};")
    panel["power_head"].style(f"display:{'flex' if kept else 'none'};")
    panel["power_chart"].style(f"display:{'block' if gpu else 'none'};")
    panel["power_placeholder"].style(
        f"display:{'flex' if waiting else 'none'};"
    )
    panel["rows"].style(f"display:{'block' if gpu else 'none'};")
    panel["rows_placeholder"].style(
        f"display:{'block' if waiting else 'none'};"
    )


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
    aligned: Optional[Tuple[float, float]],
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
        newest, axis_span = aligned or (run_t[-1], run_span)
        chart.options["series"][0]["data"] = [
            [t - newest, value] for t, value in zip(run_t, run_avg)
        ]
        _apply_span_axis(chart.options, axis_span, newest)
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

    single = len(roll.gpus) == 1
    panel["points"]["util"].text = (
        "GPU utilization" if single else "Average across GPUs"
    )
    panel["points"]["mem"].text = (
        "GPU memory used" if single else "Highest usage across GPUs"
    )
    if overview is not None and overview == panel.get("_overview"):
        return
    panel["_overview"] = overview
    panel["window"].text = (
        f"Last {overview.window_s:g} seconds" if overview else ""
    )
    metrics = {}
    if overview:
        metrics = {
            "util": overview.gpu_util,
            "mem": overview.gpu_memory,
            "cpu": overview.cpu,
            "ram": overview.ram,
        }
    for key, tile in panel["tiles"].items():
        metric = metrics.get(key)
        if layout == "cpu_only" and key in ("util", "mem"):
            tile.content = ""
            continue
        if overview is None or metric is None or metric.value is None:
            tile.content = NA
            continue
        # Keep small changes in proportion without smoothing away peaks.
        if key in ("mem", "ram"):
            number, unit = format_gb_pair(metric.value, metric.total)
            unit = unit.replace(".0 GiB", " GiB")
            min_span = 0.02 * (metric.total or metric.value)
        else:
            number, unit = f"{metric.value:.1f}", "%"
            min_span = 5.0  # percentage points
        trend = overview_sparkline(
            overview.timestamps, metric.values, key, min_span=min_span
        )
        tile.content = (
            f'<div class="kval">{theme.kval(number, unit)}</div>{trend}'
        )


def _update_power_chart(
    panel: Dict[str, Any],
    roll: SystemRollups,
    series: SystemSeries,
    *,
    layout: str,
    changed: bool,
    secs: List[Optional[float]],
    span: float,
    newest_epoch: Optional[float],
    whole_run: bool,
    aligned: Optional[Tuple[float, float]],
) -> None:
    """Update the per-GPU power chart or its waiting placeholder."""
    if layout != "gpu":
        # Only a waiting card shows this slot; a CPU-only card hides it.
        panel["power_label"].text = "gpu power"
        panel["power_label_tip"].text = ""
        panel["power_value"].text = ""
        panel["power_placeholder"].text = (
            "waiting for data" if layout == "waiting" else ""
        )
        return

    gpu_power = roll.gpu_power
    limit = gpu_power.limit if gpu_power else None
    if len(roll.gpus) == 1:
        now = gpu_power.now if gpu_power else None
        panel["power_value"].text = power_value_text(now, limit)
    else:
        panel["power_value"].text = ""
    pseries = list(series.gpu_power)
    flat = [value for item in pseries for value in (item.get("values") or [])]
    chart = panel["power_chart"]
    if not any(value is not None for value in flat):
        chart.style("display:none;")
        panel["power_label"].text = "gpu power · not reported"
        panel["power_label_tip"].text = ""
        return
    if not changed:
        return

    run = list(series.gpu_power_run)
    run_span = float(run[0].get("span_s") or 0.0) if run else 0.0
    if whole_run:
        # Draw each bucket's mean and minimum. The maximum stays in the payload.
        newest = (
            aligned or (max(item["t"][-1] for item in run if item.get("t")),)
        )[0]
        lines = []
        for item in run:
            index = int(item.get("gpu_idx", 0))
            xs = [timestamp - newest for timestamp in item["t"]]
            floor_line = charting.line_series(
                f"gpu{index} floor",
                gpu_color(index),
                [[x, value] for x, value in zip(xs, item.get("min") or [])],
                width=0.9,
            )
            floor_line["lineStyle"]["opacity"] = 0.35
            floor_line["tooltip"] = {"show": False}
            lines.append(floor_line)
            lines.append(
                charting.line_series(
                    f"gpu{index}",
                    gpu_color(index),
                    [[x, value] for x, value in zip(xs, item["avg"])],
                )
            )
    else:
        lines = [
            charting.line_series(
                f"gpu{int(item.get('gpu_idx', 0))}",
                gpu_color(int(item.get("gpu_idx", 0))),
                [
                    [second, value]
                    for second, value in zip(secs, item.get("values") or [])
                    if second is not None
                ],
            )
            for item in pseries
        ]

    if lines:
        refs = []
        if limit is not None:
            refs.append(
                (
                    float(limit),
                    f"{float(limit):.0f} W limit",
                    _LIMIT_RED,
                    "insideEndTop",
                )
            )
        floor_w = gpu_power.floor if gpu_power else None
        if floor_w is not None and (
            limit is None or float(floor_w) < float(limit) * 0.9
        ):
            # Opposite label corners prevent the two reference lines from
            # colliding or being clipped at the card edge.
            refs.append(
                (
                    float(floor_w),
                    f"{float(floor_w):.0f} W lowest seen",
                    _FLOOR_GREY,
                    "insideStartBottom",
                )
            )
        # ECharts merges options, so an explicit empty markLine clears old
        # reference lines when a later payload no longer reports them.
        lines[0]["markLine"] = (
            charting.mark_lines(refs) if refs else {"data": []}
        )

    chart.options["series"] = lines
    bounds_source = (
        [
            value
            for item in run
            for value in item["avg"] + (item.get("min") or [])
        ]
        if whole_run
        else flat
    )
    low, high, tick = power_axis_bounds(bounds_source, limit)
    chart.options["yAxis"]["min"] = low
    chart.options["yAxis"]["max"] = high
    chart.options["yAxis"]["interval"] = tick
    if whole_run:
        anchor, axis_span = aligned or (
            max(item["t"][-1] for item in run if item.get("t")),
            run_span,
        )
        _apply_span_axis(chart.options, axis_span, anchor)
    else:
        _apply_span_axis(chart.options, span, newest_epoch)
    chart.style("display:block;")
    chart.update()

    single = len(roll.gpus) == 1
    if single:
        # The value beside the chart already carries the limit.
        head = "gpu power"
    elif limit is not None:
        head = f"gpu power · per GPU vs {float(limit):.0f} W limit"
    else:
        head = "gpu power · per GPU"
    if whole_run:
        window = format_window(float(run[0].get("window_s") or 0.0))
        panel["power_label"].text = f"{head} · recent history" + (
            f" · average and lowest every {window}" if window else ""
        )
        panel["power_label_tip"].text = (
            f"Available history, {format_span(run_span)[5:]}. "
            + (
                f"The solid line shows the GPU's average power every "
                f"{window}; the faint line shows the lowest reading "
                "during the same interval."
                if single
                else f"Solid lines show each GPU's average power every "
                f"{window}; faint lines show the lowest reading during "
                "the same interval."
            )
        )
    else:
        span_words = format_span(span)
        panel["power_label"].text = (
            f"{head} · {span_words}" if span_words else head
        )
        panel["power_label_tip"].text = (
            "Recent power readings for "
            + ("the GPU" if single else "each GPU")
            + ", compared with its power limit."
        )


def _update_gpu_rows(
    panel: Dict[str, Any],
    roll: SystemRollups,
    series: SystemSeries,
    *,
    layout: str,
) -> None:
    """Update per-GPU disclosure state, summary text and row contents."""
    if layout != "gpu":
        # Only a waiting card shows this slot; a CPU-only card hides it.
        panel["rows_placeholder"].text = (
            "GPU details" if layout == "waiting" else ""
        )
        return

    gpus = list(roll.gpus)
    pseries = list(series.gpu_power)
    over = roll.rows_over
    if should_auto_open(prev_over=panel["_over"], over=over):
        panel["rows"].value = True
    panel["_over"] = over
    panel["_rows_described"] = (gpus, roll)
    panel["rows_hint"].text = disclosure_text(
        gpus, roll, is_open=bool(panel["rows"].value)
    )
    panel["rows_html"].content = rows_html(gpus, pseries, roll)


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
    pseries = list(series.gpu_power)
    signature = (
        x_time[-1] if x_time else None,
        data.window_len,
        len(pseries),
        roll.gpu_power.limit if roll.gpu_power else None,
        gpu_on,
    )
    changed = signature != panel.get("_sig")
    panel["_sig"] = signature

    cpu_run_t = list(series.cpu_run.t)
    power_run = list(series.gpu_power_run)
    # Read, not decided. The card asked ">2 points" of one series and
    # "non-empty" of the other, so its two charts could disagree about
    # which view they were showing.
    cpu_whole = series.cpu_run_mode == "retained"
    power_whole = series.power_run_mode == "retained"
    # Whole-run charts share one clock so vertical comparisons align.
    aligned = (
        shared_run_axis(cpu_run_t, power_run)
        if cpu_whole and power_whole
        else None
    )

    _update_cpu_chart(
        panel,
        roll,
        series,
        changed=changed,
        secs=secs,
        span=span,
        newest_epoch=newest_epoch,
        whole_run=cpu_whole,
        aligned=aligned,
    )
    _update_system_tiles(panel, data, layout)
    _update_power_chart(
        panel,
        roll,
        series,
        layout=layout,
        changed=changed,
        secs=secs,
        span=span,
        newest_epoch=newest_epoch,
        whole_run=power_whole,
        aligned=aligned,
    )
    _update_gpu_rows(
        panel,
        roll,
        series,
        layout=layout,
    )
