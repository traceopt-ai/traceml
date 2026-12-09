# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""What the Step memory card puts on screen for a given payload.

The card's update path runs on every UI tick with the renderer's
``StepMemoryCombinedResult``. These tests drive that path with the real
payload types and the real card, without a browser.
"""

from __future__ import annotations

import re

import pytest

pytest.importorskip("nicegui")

from traceml_ai.aggregator.display_drivers.nicegui_sections.step_memory_section import (  # noqa: E402,E501
    build_step_memory_section,
    update_step_memory_section,
)
from traceml_ai.measurements.step_memory import (  # noqa: E402
    StepMemoryCombinedCoverage,
    StepMemoryCombinedMetric,
    StepMemoryCombinedSeries,
    StepMemoryCombinedSummary,
)
from traceml_ai.renderers.step_memory.schema import (  # noqa: E402
    StepMemoryCombinedResult,
)

GIB = float(1024**3)


def _metric(
    name: str = "peak_allocated",
    *,
    worst=(2.0 * GIB, 2.5 * GIB, 3.0 * GIB),
    median=(1.0 * GIB, 1.0 * GIB, 1.5 * GIB),
    world_size: int = 2,
) -> StepMemoryCombinedMetric:
    steps = list(range(10, 10 + len(worst)))
    return StepMemoryCombinedMetric(
        metric=name,
        device="cuda:0",
        series=StepMemoryCombinedSeries(
            steps=steps, median=list(median), worst=list(worst)
        ),
        summary=StepMemoryCombinedSummary(
            window_size=len(steps),
            steps_used=len(steps),
            median_peak=max(median),
            worst_peak=max(worst),
            worst_rank=1,
            skew_ratio=1.0,
            skew_pct=100.0,
        ),
        coverage=StepMemoryCombinedCoverage(
            expected_steps=len(steps),
            steps_used=len(steps),
            completed_step=steps[-1],
            world_size=world_size,
            ranks_present=world_size,
            incomplete=False,
        ),
    )


def _result(*metrics: StepMemoryCombinedMetric) -> StepMemoryCombinedResult:
    return StepMemoryCombinedResult(metrics=list(metrics), status_message="OK")


def _panel() -> dict:
    from nicegui import ui

    with ui.element("div"):
        return build_step_memory_section()


def test_a_multi_rank_run_draws_the_worst_rank_over_the_median() -> None:
    panel = _panel()
    update_step_memory_section(panel, _result(_metric(world_size=2)))

    series = panel["chart"].options["series"]
    assert panel["chart"].options["xAxis"]["data"] == ["10", "11", "12"]
    assert series[0]["name"] == "Worst"
    assert series[0]["data"] == [2.0, 2.5, 3.0]
    assert series[1]["data"] == [1.0, 1.0, 1.5]
    assert panel["win"].text == "3 aligned steps"
    # The tiles describe the worst rank, newest step first.
    assert panel["kpis"]["peak"].content.startswith("3.00")


def test_a_single_rank_run_draws_one_peak_line() -> None:
    """One rank is its own median; a second line would just overlap it."""
    panel = _panel()
    update_step_memory_section(panel, _result(_metric(world_size=1)))

    series = panel["chart"].options["series"]
    assert series[0]["name"] == "Peak"
    assert series[0]["data"] == [2.0, 2.5, 3.0]
    assert series[1]["data"] == []


@pytest.mark.parametrize(
    ("earlier", "recent", "count", "expected"),
    [
        (2.0, 2.2, 10, "+10.0%"),
        (2.0, 1.8, 10, "-10.0%"),
        (2.0, 2.0, 10, "+0.0%"),
        (2.0, 2.0, 9, "—"),
        (0.0, 1.0, 10, "—"),
    ],
)
def test_trend_tile_formats_values_and_unavailability(
    earlier, recent, count, expected
) -> None:
    panel = _panel()
    previous = [2.0 * GIB] * 8 + [2.2 * GIB] * 2
    update_step_memory_section(
        panel,
        _result(_metric(worst=previous, median=previous, world_size=1)),
    )

    values = [earlier * GIB] * (count - 2) + [recent * GIB] * 2
    update_step_memory_section(
        panel,
        _result(_metric(worst=values, median=values, world_size=1)),
    )

    text = re.sub(r"<[^>]+>", "", panel["kpis"]["trend"].content)
    assert text == expected


def test_a_cpu_only_run_says_step_memory_is_unavailable() -> None:
    """The renderer's no-GPU status becomes words, not an empty chart."""
    panel = _panel()
    update_step_memory_section(
        panel,
        StepMemoryCombinedResult(
            metrics=[],
            status_message=(
                "No GPU detected. Step memory uses torch-based GPU memory "
                "telemetry."
            ),
        ),
    )

    assert panel["win"].text == "no GPU"
    assert panel["hint"].text == (
        "No GPU present, so step memory is unavailable."
    )
    assert panel["chart"].options["series"][0]["data"] == []


def test_the_preferred_metric_wins_over_list_order() -> None:
    """The card shows allocated peaks even when reserved arrives first."""
    panel = _panel()
    reserved = _metric(
        "peak_reserved",
        worst=(5.0 * GIB, 5.0 * GIB, 5.0 * GIB),
        median=(4.0 * GIB, 4.0 * GIB, 4.0 * GIB),
    )
    update_step_memory_section(panel, _result(reserved, _metric()))

    assert panel["chart"].options["series"][0]["data"] == [2.0, 2.5, 3.0]
    assert panel["kpis"]["peak"].content.startswith("3.00")


_NO_GPU = "No GPU detected. Step memory uses torch-based GPU memory telemetry."


def _panel_in_cell() -> dict:
    """The card inside its dashboard cell, as the page hands it over."""
    from nicegui import ui

    with ui.element("div"):
        cell = ui.element("div")
        with cell:
            panel = build_step_memory_section()
    panel["container"] = cell
    return panel


def test_a_cpu_only_run_hides_the_card_cell() -> None:
    """With no GPU the card has nothing to show, so its cell leaves the row."""
    panel = _panel_in_cell()
    update_step_memory_section(
        panel, StepMemoryCombinedResult(metrics=[], status_message=_NO_GPU)
    )

    assert panel["container"].visible is False


def test_the_card_stays_while_it_waits_for_a_first_sample() -> None:
    """No GPU verdict yet, so the card keeps its place."""
    panel = _panel_in_cell()
    update_step_memory_section(
        panel,
        StepMemoryCombinedResult(
            metrics=[], status_message="No complete memory metrics available"
        ),
    )

    assert panel["container"].visible is True


def test_a_drawn_chart_keeps_the_card_after_a_no_gpu_status() -> None:
    """A chart already on screen is not taken away."""
    panel = _panel_in_cell()
    update_step_memory_section(panel, _result(_metric()))
    update_step_memory_section(
        panel, StepMemoryCombinedResult(metrics=[], status_message=_NO_GPU)
    )

    assert panel["container"].visible is True


def test_memory_data_brings_a_hidden_card_back() -> None:
    panel = _panel_in_cell()
    update_step_memory_section(
        panel, StepMemoryCombinedResult(metrics=[], status_message=_NO_GPU)
    )
    update_step_memory_section(panel, _result(_metric()))

    assert panel["container"].visible is True
    assert panel["win"].text == "3 aligned steps"
