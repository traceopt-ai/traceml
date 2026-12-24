# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Trainer process cards, selectable timelines, and per-rank details."""

from __future__ import annotations

import html
from typing import Any, Dict, Optional, Sequence, Tuple

from nicegui import ui

from traceml_ai.renderers.process.dashboard_models import (
    ProcessDashboardPayload,
    RankSnapshot,
)
from traceml_ai.renderers.shared.run_series import RECENT_WINDOW_S

from . import charting, theme
from .formatting import (
    NA,
    format_age,
    format_gb_pair,
    format_percent,
    num,
)
from .resource_chart import (
    build_metric_card,
    build_resource_chart,
    series_color,
    trainer_chart_options,
    update_resource_chart,
)

WAITING = "waiting for data"

_TRAINER_TILES = (
    ("cpu", "CPU usage", theme.CPU_ICON, "#3569ed"),
    ("rss", "Process RAM", theme.MEMORY_ICON, "#8854da"),
    ("alloc", "CUDA allocated", theme.GPU_ICON, "#0d9e91"),
    ("reserved", "CUDA reserved", theme.MEMORY_ICON, "#ed862b"),
)


def build_process_section() -> Dict[str, Any]:
    """Build the block once; ``update_process_section`` fills it per tick."""
    panel: Dict[str, Any] = {
        "tiles": {},
        "tile_els": {},
        "_gpu_tiles": True,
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
                tile, reading = build_metric_card(title, icon, color)
                tile.props[":aria-pressed"] = (
                    f"window.traceMLNavigation.trainerMetric === '{key}'"
                )
                tile.on(
                    "click",
                    js_handler=f"() => {{ window.traceMLNavigation.trainerMetric = '{key}' }}",
                )
                panel["tile_els"][key] = tile
                panel["tiles"][key] = reading

        details = ui.element("section").classes("glass tml-system-details")
    with details:
        # The browser keeps the latest options for every metric. Only the
        # selected chart mounts, including after the server exits.
        with ui.element("q-tab-panels") as charts:
            charts.props[":model-value"] = (
                "window.traceMLNavigation.trainerMetric"
            )
            for key, title, _, _ in _TRAINER_TILES:
                with ui.tab_panel(key):
                    with ui.element("div").classes("tml-system-head"):
                        ui.label(title).classes("ctitle")
                    build_resource_chart(panel, key, legend=True)

        expansion, panel["rows_title"] = _rank_details()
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

    def on_error() -> None:
        # Keep the last readings visible and retry even if the samples are unchanged.
        panel["context"].text = "Trainer process unavailable"
        panel.pop("_chart_samples", None)

    panel["on_error"] = on_error
    panel["card"] = card
    return panel


def _rank_details() -> Tuple[Any, Any]:
    """Build the collapsible, browser-local rank details header."""
    element = (
        ui.element("q-expansion-item")
        .classes("w-full tml-exp")
        .props("dense dense-toggle")
        .style("margin-top:6px;")
    )
    element.set_visibility(False)
    with element.add_slot("header"):
        with (
            ui.row()
            .classes("w-full items-center no-wrap")
            .style("gap:6px; min-width:0;")
        ):
            title = ui.label("Rank details").classes(
                "tml-exp-title whitespace-nowrap"
            )
            ui.label("·").classes("cmeta")
            ui.element("span").classes("cmeta tml-exp-hint").props(
                "aria-hidden=true"
            )
    # The custom header still needs a label for screen readers.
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


def rows_facts(payload: ProcessDashboardPayload) -> str:
    """What the rank details found: coverage and spread, if any.

    It states what was observed. Whether that is bad is the engine's call,
    so no word here classifies it.
    """
    coverage = payload.coverage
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

    ``facts`` (see :func:`rows_facts`) is a caption above the table, in
    the same markup so no layout gap opens between the two.
    """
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
                    [s.cpu_percent for s in rank.samples], series_color(index)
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
            panel["tile_els"][key].set_visibility(show_cuda)
        if not show_cuda:
            panel["grid"].client.run_javascript(
                "if (['alloc','reserved'].includes(window.traceMLNavigation.trainerMetric)) "
                "window.traceMLNavigation.trainerMetric = 'cpu'"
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

    count = len(data.ranks)
    many = count > 1
    panel["window"].text = (
        f"Last {RECENT_WINDOW_S:g} seconds" if data.ranks else ""
    )
    panel["context"].text = header_context(data)
    _update_tiles(panel, data, many=many)

    # Changes in rank age alone do not require new chart data.
    signature = tuple((rank.global_rank, rank.samples) for rank in data.ranks)
    if signature != panel.get("_chart_samples"):
        for key, _, _, color in _TRAINER_TILES:
            options = trainer_chart_options(key, data.ranks, color)
            update_resource_chart(
                panel, key, options, has_data=bool(data.ranks)
            )
        panel["_chart_samples"] = signature

    panel["rows"].set_visibility(many)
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
        gpu=data.gpu_available,
        cpu_rank=data.cpu_highlight_rank,
        mem_rank=data.ram_highlight_rank,
        facts=rows_facts(data),
    )
