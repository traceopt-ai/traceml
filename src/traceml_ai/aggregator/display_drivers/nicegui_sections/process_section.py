# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Trainer process cards, CPU and RAM history, and per-rank details."""

from __future__ import annotations

import html
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from nicegui import ui

from traceml_ai.renderers.process.dashboard_models import (
    ProcessDashboardPayload,
    RankChart,
    RankSnapshot,
)
from traceml_ai.renderers.shared.run_series import RECENT_WINDOW_S

from . import charting, theme
from .formatting import (
    NA,
    format_age,
    format_elapsed,
    format_gb_pair,
    format_percent,
    num,
)

# The smallest range the memory graph draws, in GiB. A steady trainer moves
# by kilobytes, and an axis fitted to that printed "0.586 GiB" on all three
# ticks. A hundredth of a GiB is below any movement worth reading here.
_MEMORY_MIN_SPAN_GB = 0.01

WAITING = "waiting for data"

_TRAINER_TILES = (
    ("cpu", "CPU usage", theme.CPU_ICON, "#3569ed"),
    ("rss", "Process RAM", theme.MEMORY_ICON, "#8854da"),
    ("alloc", "CUDA allocated", theme.GPU_ICON, "#0d9e91"),
    ("reserved", "CUDA reserved", theme.MEMORY_ICON, "#ed862b"),
)

_CPU_TOOLTIP_ONE = (
    "CPU used by the trainer process, as a share of the host's total CPU "
    "capacity: 100% means every logical core busy. DataLoader workers are "
    "separate processes and are not included, so host CPU high with this "
    "low means the work is outside the trainer. On a hyperthreaded host, "
    "logical capacity is reached before the cores saturate."
)
_CPU_TOOLTIP_MANY = (
    "Each rank's trainer process, as a share of the host's total CPU "
    "capacity: 100% means every logical core busy. DataLoader workers are "
    "separate processes and are not included, so host CPU high with these "
    "low means the work is outside the trainer. On a hyperthreaded host, "
    "logical capacity is reached before the cores saturate."
)
_MEMORY_TOOLTIP_ONE = (
    "Physical RAM held by the trainer process (its resident set). The "
    "shape is the point: steady growth across the run is the signature of "
    "a leak, which ends with the OS killing the process. It covers the "
    "history retained for this run, not necessarily the whole run."
)
_MEMORY_TOOLTIP_MANY = (
    "Physical RAM held by each rank's trainer process (its resident set). "
    "The shape is the point: steady growth across the run is the signature "
    "of a leak, which ends with the OS killing one rank. It covers the "
    "history retained for this run, not necessarily the whole run."
)

# Hover values at the precision the tiles print, not rounded to a whole
# unit: a CPU hover of "23%" beside a "22.9%" tile reads as a second
# measurement.
_CPU_HOVER = "v=>v.toFixed(1)+'%'"


def build_process_section() -> Dict[str, Any]:
    """Build the block once; ``update_process_section`` fills it per tick."""
    panel: Dict[str, Any] = {
        "tiles": {},
        "tile_els": {},
        "_gpu_tiles": True,
        # What ``_show`` last set; every one of these starts hidden.
        "_rows_shown": False,
        "_cpu_sub_shown": False,
        "_rss_sub_shown": False,
    }
    with ui.element("section").classes("tml-resource-view") as card:
        with ui.element("div").classes("tml-system-head"):
            panel["context"] = ui.label(WAITING).classes("cmeta")
            with ui.element("div").classes("cmeta tml-system-window"):
                ui.icon("schedule", size="15px")
                panel["window"] = ui.label("")

        with ui.element("div").classes("tml-system-grid") as grid:
            panel["grid"] = grid
            for key, title, icon, color in _TRAINER_TILES:
                tile = ui.element("article").classes("glass tml-resource")
                panel["tile_els"][key] = tile
                with tile:
                    with ui.element("div").classes("tml-resource-title"):
                        ui.html(
                            theme.resource_icon(icon, color), sanitize=False
                        )
                        ui.label(title)
                    panel["tiles"][key] = ui.html(NA, sanitize=False).classes(
                        "tml-reading"
                    )

        details = ui.element("section").classes("glass tml-system-details")
    with details:
        # The charts can retain more history than the cards.
        with ui.element("div").classes("tml-system-head"):
            ui.label("History").classes("ctitle")
            panel["duration"] = ui.label("").classes("cmeta")

        for key, head, unit in (
            ("cpu", "CPU usage", "%"),
            ("rss", "Process memory", " GiB"),
        ):
            section, title = _section(head)
            panel[f"{key}_section"] = section
            panel[f"{key}_label"] = title
            with title:
                panel[f"{key}_tip"] = ui.tooltip("")
            with section:
                panel[f"{key}_sub"] = (
                    ui.label("").classes("cmeta").style("display:none;")
                )
                panel[f"{key}_chart"] = ui.echart(
                    charting.multi_line_options(unit)
                ).style("height:92px; width:100%;")

        # Hidden until more than one rank reports: one rank's details are
        # the tiles above.
        expansion, panel["rows_title"] = _section("Rank details", hidden=True)
        # Rank details can auto-open before the Trainer tab is first mounted.
        expansion.props[":model-value"] = (
            "window.traceMLNavigation.trainerRanks ?? false"
        )
        expansion.on(
            "update:model-value",
            js_handler="open => { window.traceMLNavigation.trainerRanks = open }",
        )
        panel["rows"] = expansion
        with expansion:
            panel["rows_html"] = ui.html("", sanitize=False).classes(
                "w-full overflow-x-auto"
            )
        panel["_was_open"] = False
        panel["_signature"] = None
    panel["card"] = card
    return panel


def _section(heading: str, *, hidden: bool = False) -> Tuple[Any, Any]:
    """Build a collapsible history or rank section with a local toggle."""
    element = (
        ui.element("q-expansion-item")
        .classes("w-full tml-exp")
        .props("dense dense-toggle")
        .style("margin-top:6px;" + (" display:none;" if hidden else ""))
    )
    with element.add_slot("header"):
        with (
            ui.row()
            .classes("w-full items-center no-wrap")
            .style("gap:6px; min-width:0;")
        ):
            title = ui.label(heading).classes(
                "tml-exp-title whitespace-nowrap"
            )
            ui.label("·").classes("cmeta")
            ui.element("span").classes("cmeta tml-exp-hint").props(
                "aria-hidden=true"
            )
    # The header slot replaces Quasar's label, which still names the toggle
    # for a screen reader ("Expand", "Collapse"); without it all three
    # headers would read as a bare "Expand".
    title.bind_text_to(element.props, "label")
    return element, title


def should_auto_open(*, prev_over: bool, over: bool) -> bool:
    """Open on the rising edge only.

    A reader who closes the rows must not be fought every tick while the
    condition that opened them persists.
    """
    return bool(over and not prev_over)


def header_context(payload: ProcessDashboardPayload) -> str:
    """Which trainer processes are reporting.

    A stale rank is not counted as reporting: the tiles exclude it, and a
    header that counted it would describe ranks the numbers do not cover.
    One rank has no rank details to carry that, so its line says it.
    """
    ranks = payload.ranks
    if not ranks:
        return WAITING
    if len(ranks) == 1:
        line = f"Rank {int(ranks[0].global_rank)} · Trainer process only"
        return line + (" · not reporting" if payload.coverage.stale else "")
    total = len(ranks)
    reporting = max(total - payload.coverage.stale, 0)
    lead = (
        f"{total} ranks reporting"
        if reporting == total
        else f"{reporting} of {total} ranks reporting"
    )
    return f"{lead} · one trainer process per rank"


def rolling_words(chart: Optional[RankChart]) -> str:
    """``rolling 30s averages`` for a whole-run graph, else nothing.

    A point on whole-run history is not a sample, and a reader comparing
    one with a tile needs to know that. The window is written the way the
    header writes its span, so one line never mixes "5m 17s" with "30 s".
    """
    if chart is None or not chart.is_retained:
        return ""
    window = chart.window_s
    if window is None or not math.isfinite(window) or window <= 0:
        return "rolling averages"
    return f"rolling {format_elapsed(window)} averages"


def header_duration(span: Optional[float], rolled: Optional[RankChart]) -> str:
    """The period the graphs cover, once, and what their points are.

    Nothing until a span has been observed: one sample spans no time,
    and the axis's one-second drawing floor is not an observation.
    """
    if span is None or span <= 0:
        return ""
    words = rolling_words(rolled)
    last = f"Last {format_elapsed(span)}"
    return f"{last} · {words}" if words else last


def rows_facts(payload: ProcessDashboardPayload) -> str:
    """What the rank details found: coverage and spread, if any.

    It states what was observed. Whether that is bad is the engine's call,
    so no word here classifies it.
    """
    coverage = payload.coverage
    # The table sits below history charts that can cover a longer period.
    parts = [f"{RECENT_WINDOW_S:g}s averages and peaks"]
    if coverage.stale and coverage.excluding_stale:
        parts.append(f"{coverage.stale} stale, excluded")
    elif coverage.stale:
        # Nothing is reporting, so nothing was excluded: the numbers above
        # are the last ones these ranks sent.
        parts.append("none reporting")
    if coverage.unknown:
        parts.append(f"{coverage.unknown} without a clock")
    if payload.reserved_imbalance_percent is not None:
        shown = format_percent(payload.reserved_imbalance_percent)
        parts.append(f"reserved imbalance {shown}%")
    return " · ".join(parts)


def _cell(text: str, colour: Optional[str] = None) -> str:
    if colour is None:
        return f"<td>{text}</td>"
    return f'<td style="color:{colour};font-weight:600">{text}</td>'


def rows_html(
    ranks: Sequence[RankSnapshot],
    chart: Optional[RankChart],
    *,
    gpu: bool = True,
    cpu_rank: Optional[int] = None,
    mem_rank: Optional[int] = None,
    facts: str = "",
) -> str:
    """Per-rank table: identity, CPU, memory, and how fresh it is.

    A rank that stopped is dimmed and kept. Dropping it would hide the one
    fact worth having when a job stalls, which is WHICH rank stopped.

    Each row uses the same recent average and independent peaks as the cards.
    CPU-only hosts omit the CUDA columns.

    Colour follows the graphs: ranks are not told apart by colour, and the
    rank each graph highlights is marked in that graph's colour.

    ``facts`` (see :func:`rows_facts`) is a caption above the table, in
    the same markup so no layout gap opens between the two.
    """
    trend = {
        trace.global_rank: trace.values
        for trace in (chart.traces if chart else ())
    }
    columns = ["rank"] + (["gpu"] if gpu else [])
    columns += ["node", "avg CPU", "peak RAM", "cpu trend"]
    if gpu:
        columns += ["peak CUDA allocated", "peak CUDA reserved"]
    columns.append("age")
    head = "<tr>" + "".join(f"<th>{name}</th>" for name in columns) + "</tr>"
    body = ""
    for rank in ranks:
        index = int(rank.global_rank)
        metrics = rank.metrics
        used, used_rest = format_gb_pair(
            metrics.ram_peak_bytes, rank.ram_total_bytes
        )
        capacity = metrics.cpu_avg_percent
        cpu_colour = theme.C_CPU if index == cpu_rank else None
        cells = [_cell(f"R{index}")]
        if gpu:
            cells.append(
                _cell(
                    f"G{int(rank.gpu_index)}"
                    if rank.gpu_index is not None
                    else NA
                )
            )
        cells.append(
            _cell(
                f"N{int(rank.node_rank)}" if rank.node_rank is not None else NA
            )
        )
        cells.append(
            _cell(
                (
                    f"{num(capacity, '{:.1f}')}%"
                    if capacity is not None
                    else NA
                ),
                cpu_colour,
            )
        )
        cells.append(
            _cell(
                f"{used} {used_rest}".rstrip(),
                theme.C_MEM if index == mem_rank else None,
            )
        )
        cells.append(
            _cell(
                charting.sparkline_svg(
                    trend.get(index, ()), cpu_colour or theme.MUTED
                )
            )
        )
        if gpu:
            for peak in (
                metrics.gpu_allocated_peak_bytes,
                metrics.gpu_reserved_peak_bytes,
            ):
                value, unit = format_gb_pair(peak, rank.gpu_total_bytes)
                cells.append(_cell(f"{value} {unit}".rstrip()))
        cells.append(_cell(format_age(rank.age_s)))
        row = '<tr class="tml-stale">' if rank.freshness == "stale" else "<tr>"
        body += row + "".join(cells) + "</tr>"
    table = f'<table class="tml-gpus">{head}{body}</table>'
    if not facts:
        return table
    caption = (
        '<div class="cmeta" style="padding:0 8px 4px">'
        f"{html.escape(facts)}</div>"
    )
    return caption + table


def _rank_series(
    chart: RankChart,
    anchor: float,
    scale: float,
    *,
    accent: str,
    highlight: Optional[int],
) -> List[Dict[str, Any]]:
    """One line per rank, x in seconds before the shared anchor.

    The highlighted rank is drawn in the graph's colour and on top; every
    other rank is a thin muted line. With ``highlight`` ``None`` (one rank,
    or no rank selected) every line is drawn in the graph's colour, so the
    CPU and memory graphs stay distinguishable.

    The highlighted rank is the LAST series, because ECharts paints later
    series over earlier ones. ``z`` and the opacity are set on every
    series, never only on the ones that differ: when the series count is
    unchanged NiceGUI merges new options into the old by index, so a key
    set on one tick outlives the rank it was set for. A ``z`` left behind
    by an earlier highlight painted muted ranks over the accent line.
    """
    # A line through one point draws nothing, and the first ticks of every
    # run are exactly that. Show the markers until there is a second
    # sample to join them.
    sparse = any(len(trace.timestamps) < 2 for trace in chart.traces)
    series = []
    for trace in sorted(
        chart.traces, key=lambda t: int(t.global_rank) == highlight
    ):
        rank = int(trace.global_rank)
        lead = highlight is None or rank == highlight
        line = charting.line_series(
            f"Rank {rank}",
            accent if lead else theme.MUTED,
            [
                [stamp - anchor, value / scale]
                for stamp, value in zip(trace.timestamps, trace.values)
            ],
            width=2.0 if lead else 1.0,
        )
        line["z"] = 3 if lead else 2
        line["lineStyle"]["opacity"] = 1.0 if lead else 0.55
        if sparse:
            line["showSymbol"] = True
            line["symbolSize"] = 4
        series.append(line)
    return series


def _draw_chart(
    element: Any,
    *,
    chart: Optional[RankChart],
    aligned: Optional[Tuple[float, float]],
    scale: float,
    bounds_of: Any,
    accent: str,
    highlight: Optional[int],
    unit: str,
    hover: Optional[str] = None,
) -> Optional[Tuple[str, str]]:
    """Draw whichever history the payload carried.

    Returns the y tick formatter and the widest label it writes, so the
    caller can give both graphs the same label room; ``None`` when there
    was nothing to draw. The caller sends the chart.
    """
    if chart is None or not chart.traces or aligned is None:
        element.options["series"] = []
        return None

    anchor, span = aligned
    element.options["series"] = _rank_series(
        chart, anchor, scale, accent=accent, highlight=highlight
    )
    charting.apply_span_axis(element.options, span, anchor)

    # The values, never the peaks. `peaks` are the rolling maxima and
    # nothing draws them; fitting the axis to those put its floor above
    # the drawn line, which clipped the early samples and understated the
    # very drift this chart exists to show. The same holds for the total
    # across ranks: it is not drawn, so it does not size the axis.
    flat = [value / scale for trace in chart.traces for value in trace.values]
    bounds = bounds_of(flat)
    axis = element.options["yAxis"]
    if isinstance(bounds, tuple):
        low, high, tick = bounds
        formatter = charting.value_axis_formatter(tick, unit)
        widest = charting.value_axis_label(high, tick, unit)
        axis["min"] = low
        axis["max"] = high
        axis["interval"] = tick
    else:
        formatter = charting.unit_axis_formatter(unit)
        widest = charting.unit_axis_label(bounds, unit)
        # Zero to the ceiling in two equal steps (0 / 15 / 30). With only
        # the ceiling set, ECharts picked its own step and drew 0 / 20 / 30.
        axis["min"] = 0
        axis["max"] = bounds
        axis["interval"] = bounds / 2.0
    tooltip = element.options["tooltip"]
    tooltip[":valueFormatter"] = f"v=>(v==null?'—':({hover or formatter})(v))"
    return formatter, widest


def _memory_bounds(values: Sequence[Any]) -> Tuple[float, float, float]:
    return charting.drift_axis_bounds(values, min_span=_MEMORY_MIN_SPAN_GB)


def _chart_signature(
    payload: ProcessDashboardPayload,
) -> Tuple[Any, ...]:
    """What must change before the charts are worth re-sending.

    The UI timer ticks faster than telemetry arrives, and a full options
    dict per tick is pure websocket traffic. The highlighted ranks are
    part of it because they decide each line's colour.
    """
    chart = payload.cpu_capacity_chart
    return (
        payload.window_len,
        payload.coverage.total,
        payload.coverage.stale,
        payload.cpu_highlight_rank,
        payload.ram_highlight_rank,
        tuple(
            trace.timestamps[-1] if trace.timestamps else None
            for trace in (chart.traces if chart else ())
        ),
    )


def _drawn(payload: ProcessDashboardPayload) -> List[RankChart]:
    return [
        chart
        for chart in (payload.cpu_capacity_chart, payload.rss_chart)
        if chart is not None and chart.traces
    ]


def _rolled(payload: ProcessDashboardPayload) -> Optional[RankChart]:
    """The rolling window every drawn graph shares, if they share one.

    Each metric picks its history from its own run statistics, so for a
    tick one graph can draw whole-run averages while the other still draws
    samples, or the two can average over different windows. The header
    then names no window, and each whole-run graph names its own.
    """
    drawn = _drawn(payload)
    if not drawn or not all(chart.is_retained for chart in drawn):
        return None
    if len({chart.window_s for chart in drawn}) != 1:
        return None
    return drawn[0]


def _show(panel: Dict[str, Any], key: str, shown: bool) -> None:
    """Show or hide one element, touching it only when that changes."""
    flag = f"_{key}_shown"
    if panel.get(flag) == shown:
        return
    panel[flag] = shown
    panel[key].style(f"display:{'block' if shown else 'none'};")


def _update_tiles(
    panel: Dict[str, Any], data: ProcessDashboardPayload, *, many: bool
) -> None:
    # Keep placeholders until the first reading establishes GPU availability.
    show_cuda = not data.has_data or data.gpu_available
    if panel["_gpu_tiles"] != show_cuda:
        panel["_gpu_tiles"] = show_cuda
        panel["grid"].classes(
            replace=(
                "tml-system-grid" if show_cuda else "tml-system-grid tml-two"
            )
        )
        for key in ("alloc", "reserved"):
            panel["tile_els"][key].style(
                f"display:{'block' if show_cuda else 'none'};"
            )

    metrics = data.metrics
    cpu = metrics.cpu_avg_percent
    caption = "Average per rank" if many else "Average"
    panel["tiles"]["cpu"].content = (
        theme.resource_value(f"{cpu:.1f}", "%", caption)
        if cpu is not None
        else NA
    )
    for key, peak in (
        ("rss", metrics.ram_peak_bytes),
        ("alloc", metrics.gpu_allocated_peak_bytes),
        ("reserved", metrics.gpu_reserved_peak_bytes),
    ):
        panel["tiles"][key].content = (
            theme.resource_value(*format_gb_pair(peak, None), "Peak")
            if peak is not None
            else NA
        )


def update_process_section(panel: Dict[str, Any], data: Any) -> None:
    """Fill the block from one Process payload."""
    if not isinstance(data, ProcessDashboardPayload):
        return

    signature = _chart_signature(data)
    changed = signature != panel.get("_signature")
    panel["_signature"] = signature

    count = len(data.ranks)
    many = count > 1
    only = int(data.ranks[0].global_rank) if count == 1 else None
    cpu_rank = data.cpu_highlight_rank
    mem_rank = data.ram_highlight_rank
    rolled = _rolled(data)

    # Whole seconds, rounded up: the header and the leftmost tick then name
    # the same span, and no sample falls off the left edge.
    aligned = charting.shared_span(
        data.cpu_capacity_chart.traces if data.cpu_capacity_chart else (),
        data.rss_chart.traces if data.rss_chart else (),
    )
    if aligned is not None:
        aligned = (aligned[0], float(math.ceil(aligned[1])))

    panel["window"].text = (
        f"Last {RECENT_WINDOW_S:g} seconds" if data.ranks else ""
    )
    panel["context"].text = header_context(data)
    panel["duration"].text = header_duration(
        aligned[1] if aligned is not None else None, rolled
    )

    _update_tiles(panel, data, many=many)

    if changed:
        drawn = (
            (
                panel["cpu_chart"],
                _draw_chart(
                    panel["cpu_chart"],
                    chart=data.cpu_capacity_chart,
                    aligned=aligned,
                    scale=1.0,
                    bounds_of=charting.capacity_axis_max,
                    accent=theme.C_CPU,
                    highlight=cpu_rank if many else None,
                    unit="%",
                    hover=_CPU_HOVER,
                ),
            ),
            (
                panel["rss_chart"],
                _draw_chart(
                    panel["rss_chart"],
                    chart=data.rss_chart,
                    aligned=aligned,
                    scale=float(1024**3),
                    bounds_of=_memory_bounds,
                    accent=theme.C_MEM,
                    highlight=mem_rank if many else None,
                    unit=" GiB",
                ),
            ),
        )
        # One label width for both graphs, so their plots start at the
        # same x and a vertical read across the pair is one moment.
        width = max(
            (len(axis[1]) for _el, axis in drawn if axis is not None),
            default=0,
        )
        for element, axis in drawn:
            if axis is not None:
                element.options["yAxis"]["axisLabel"][":formatter"] = (
                    charting.pad_tick_labels(axis[0], width)
                )
            element.update()

    if many:
        panel["cpu_label"].text = "CPU usage by rank"
        panel["rss_label"].text = "Process memory by rank"
        cpu_sub = (
            f"Rank {cpu_rank} highlighted" if cpu_rank is not None else ""
        )
        rss_sub = (
            f"Rank {mem_rank} highlighted" if mem_rank is not None else ""
        )
        panel["cpu_tip"].text = _CPU_TOOLTIP_MANY
        panel["rss_tip"].text = _MEMORY_TOOLTIP_MANY
    else:
        panel["cpu_label"].text = "CPU usage"
        panel["rss_label"].text = "Process memory"
        cpu_sub = (
            f"Rank {only} · share of host CPU" if only is not None else ""
        )
        rss_sub = (
            f"Rank {only} · physical RAM used" if only is not None else ""
        )
        panel["cpu_tip"].text = _CPU_TOOLTIP_ONE
        panel["rss_tip"].text = _MEMORY_TOOLTIP_ONE
    for key, sub, chart in (
        ("cpu", cpu_sub, data.cpu_capacity_chart),
        ("rss", rss_sub, data.rss_chart),
    ):
        # The header names a rolling window only when both graphs share
        # it; otherwise a whole-run graph names its own here.
        note = ""
        if rolled is None and chart is not None and chart.traces:
            note = rolling_words(chart)
        text = " · ".join(part for part in (sub, note) if part)
        panel[f"{key}_sub"].text = text
        _show(panel, f"{key}_sub", bool(text))

    _show(panel, "rows", many)
    panel["rows_title"].text = (
        f"Rank details ({count})" if many else "Rank details"
    )
    if should_auto_open(
        prev_over=bool(panel.get("_was_open")), over=data.rows_open
    ):
        panel["rows"].client.run_javascript(
            "window.traceMLNavigation.trainerRanks = true"
        )
    panel["_was_open"] = data.rows_open
    panel["rows_html"].content = rows_html(
        data.ranks,
        data.cpu_capacity_chart,
        gpu=data.gpu_available,
        cpu_rank=cpu_rank if many else only,
        mem_rank=mem_rank if many else only,
        facts=rows_facts(data),
    )
