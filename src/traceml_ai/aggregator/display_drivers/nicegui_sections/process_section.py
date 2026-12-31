# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Trainer process cards, selectable timelines, and rank summary."""

from __future__ import annotations

from time import time
from typing import Any, Dict

from nicegui import ui

from traceml_ai.renderers.process.dashboard_models import (
    ProcessDashboardPayload,
)
from traceml_ai.renderers.shared.run_series import RECENT_WINDOW_S

from . import theme
from .formatting import NA, format_age, format_gb_pair, num
from .resource_chart import (
    build_metric_card,
    build_resource_chart,
    series_color,
    trainer_chart_options,
    update_resource_chart,
)

WAITING = "waiting for data"

_TRAINER_TILES = (
    ("cpu", "Host CPU share", theme.CPU_ICON, "#3569ed"),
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

        with ui.element("section").classes("glass tml-system-details"):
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

        panel["rank_summary"] = ui.html("", sanitize=False).classes(
            "glass tml-device-summary"
        )
        panel["rank_summary"].set_visibility(False)

    def on_error() -> None:
        # Keep the last readings visible and retry even if the samples are unchanged.
        panel["context"].text = "Trainer process unavailable"
        panel.pop("_chart_samples", None)

    panel["on_error"] = on_error
    panel["card"] = card
    return panel


def header_context(payload: ProcessDashboardPayload) -> str:
    """Which trainer processes are reporting.

    A stale rank is not counted as reporting: the tiles exclude it, and a
    header that counted it would describe ranks the numbers do not cover.
    A single rank has no summary table, so its line carries the status.
    """
    ranks = payload.ranks
    if not ranks:
        return WAITING
    # A cached payload can age between database reads.
    if payload.fresh_until_s is not None and time() > payload.fresh_until_s:
        return "No recent samples · Showing last readings"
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


def _rank_summary(data: ProcessDashboardPayload) -> str:
    """Compare the same per-rank metrics regardless of the selected chart."""
    if len(data.ranks) < 2:
        return ""

    gpu = data.gpu_available
    columns = ["Rank", "Avg CPU", "Peak RAM"]
    if gpu:
        columns += [
            "Peak <span>CUDA </span>allocated",
            "Peak <span>CUDA </span>reserved",
        ]
    headers = "".join(f'<th scope="col">{label}</th>' for label in columns)

    rows = []
    for rank in data.ranks:
        index = rank.global_rank
        metrics = rank.metrics
        row, status = "<tr>", ""
        if rank.freshness == "stale":
            row = '<tr class="tml-stale">'
            status = f"<small>Stale · {format_age(rank.age_s)}</small>"
        elif rank.freshness == "unknown":
            status = "<small>No timestamp</small>"
        cells = [
            f'{row}<th scope="row" style="--trace:{series_color(index)}">'
            f"<span>Rank </span>{index}{status}</th>",
            f'<td>{num(metrics.cpu_avg_percent, "{:.1f}%")}</td>',
        ]
        memory = [(metrics.ram_peak_bytes, rank.ram_total_bytes)]
        if gpu:
            memory += [
                (metrics.gpu_allocated_peak_bytes, rank.gpu_total_bytes),
                (metrics.gpu_reserved_peak_bytes, rank.gpu_total_bytes),
            ]
        for peak, total in memory:
            value, unit = format_gb_pair(peak, total)
            cells.append(
                f"<td>{value} <small>{unit}</small></td>"
                if unit
                else f"<td>{NA}</td>"
            )
        rows.append("".join(cells) + "</tr>")

    return (
        '<table><caption class="ctitle">Rank summary</caption>'
        f'<thead><tr>{headers}</tr></thead><tbody>{"".join(rows)}</tbody></table>'
    )


def _update_tiles(
    panel: Dict[str, Any], data: ProcessDashboardPayload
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
    caption = "Average per rank" if len(data.ranks) > 1 else "Average"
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

    panel["window"].text = (
        f"Last {RECENT_WINDOW_S:g} seconds" if data.ranks else ""
    )
    panel["context"].text = header_context(data)
    _update_tiles(panel, data)

    # Changes in rank age alone do not require new chart data.
    signature = tuple((rank.global_rank, rank.samples) for rank in data.ranks)
    if signature != panel.get("_chart_samples"):
        for key, _, _, color in _TRAINER_TILES:
            options = trainer_chart_options(key, data.ranks, color)
            update_resource_chart(
                panel, key, options, has_data=bool(data.ranks)
            )
        panel["_chart_samples"] = signature

    summary = panel["rank_summary"]
    content = _rank_summary(data)
    summary.content = content
    summary.set_visibility(bool(content))
