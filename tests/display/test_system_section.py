# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""System overview, detailed charts and spread-triggered GPU details."""

from __future__ import annotations

import re
from dataclasses import replace

import pytest

pytest.importorskip("nicegui")

from traceml_ai.aggregator.display_drivers.nicegui_sections.system_section import (  # noqa: E402,E501
    CPU_DEFINITION,
    _select_gpu_metric,
    cpu_axis_max,
    disclosure_text,
    format_gb_pair,
    format_span,
    format_window,
    gpu_color,
    gpu_layout,
    odd_ones_out,
    overview_sparkline,
    rows_html,
    should_auto_open,
)
from traceml_ai.renderers.system.dashboard_models import (  # noqa: E402
    GpuDeviceMetrics,
    GpuRow,
    OverviewMetric,
    SystemOverview,
)

GIB = float(1024**3)


def test_span_reads_as_a_window_not_a_clock() -> None:
    assert format_span(200.0) == "last 3 min"
    assert format_span(238.0) == "last 4 min"
    assert format_span(50.0) == "last 50 s"
    assert format_span(0.0) == ""
    assert format_span(None) == ""


def test_levels_carry_their_denominator() -> None:
    assert format_gb_pair(6.31 * GIB, 16.1 * GIB) == ("6.3", "/ 16.1 GiB")
    assert format_gb_pair(9.0 * GIB, 200.0 * GIB) == ("9.0", "/ 200 GiB")
    assert format_gb_pair(None, 16.1 * GIB) == ("n/a", "")
    # Changed deliberately: sub-gigabyte values keep useful precision.
    assert format_gb_pair(0.47 * GIB, None) == ("0.47", "GiB")


def test_disclosure_text_states_the_range_and_no_verdict() -> None:
    """The header reads the GPUs out, it does not judge them.

    Calling a GPU "idle" needs a threshold, and the one this layer used
    (20 %) disagreed with the diagnosis engine's low band (30 %), which is
    the surface inventing vocabulary the engine owns. The range says the
    same thing to a person without either.
    """

    def g(idx, util):
        return GpuRow(gpu_idx=idx, util_p50=util, util_now=util)

    def roll(gpus):
        """The range now arrives on the payload; the card only formats it."""
        values = [x.util_p50 for x in gpus if x.util_p50 is not None]
        return as_rollups(
            {"util_range": (min(values), max(values)) if values else None}
        )

    one_busy = [g(0, 100), g(1, 0), g(2, 0), g(3, 0)]
    all_busy = [g(i, 99) for i in range(4)]
    ramp = [g(0, 100), g(1, 60), g(2, 55), g(3, 40)]

    assert disclosure_text(one_busy, roll(one_busy), is_open=True) == (
        "4 GPUs · util 0 to 100% · click to close"
    )
    assert disclosure_text(one_busy, roll(one_busy), is_open=False) == (
        "4 GPUs · util 0 to 100% · click to open"
    )
    assert disclosure_text(ramp, roll(ramp), is_open=True) == (
        "4 GPUs · util 40 to 100% · click to close"
    )
    assert disclosure_text(all_busy, roll(all_busy), is_open=False) == (
        "4 GPUs · util 99 to 99% · click to open"
    )
    # One GPU has no range to speak of, and no rows worth naming.
    assert (
        disclosure_text([g(0, 99)], roll([g(0, 99)]), is_open=False)
        == "1 GPU · click to open"
    )
    assert disclosure_text([], as_rollups({}), is_open=False) == ""
    # No word anywhere claims a verdict the engine owns.
    for text in (
        disclosure_text(one_busy, roll(one_busy), is_open=True),
        disclosure_text(all_busy, roll(all_busy), is_open=False),
    ):
        for word in ("idle", "busy", "alike", "uneven", "low", "healthy"):
            assert word not in text


def test_rows_open_on_the_rising_edge_only() -> None:
    # Crossing the bar opens the rows once; staying above it does not
    # reopen rows the user closed; dropping below never closes them.
    assert should_auto_open(prev_over=False, over=True) is True
    assert should_auto_open(prev_over=True, over=True) is False
    assert should_auto_open(prev_over=True, over=False) is False
    assert should_auto_open(prev_over=False, over=False) is False


def test_cpu_axis_halves_to_whole_percents() -> None:
    assert cpu_axis_max([2.0, 2.4]) == 4.0
    assert cpu_axis_max([8.0, 9.0]) == 20.0
    assert cpu_axis_max([95.0]) == 100.0
    assert cpu_axis_max([]) == 4.0


def test_overview_sparkline_uses_sample_times_and_leaves_gaps() -> None:
    svg = overview_sparkline((0, 1, 2, 4), (0, 5, None, 10), "cpu")
    assert "L25.0," in svg
    assert "M100.0," in svg
    assert overview_sparkline((0,), (None,), "cpu") == ""
    assert "M50," in overview_sparkline((0,), (0,), "cpu")


def test_overview_sparkline_keeps_small_changes_in_proportion() -> None:
    svg = overview_sparkline((0, 1), (99, 99.1), "util", min_span=5)
    # A tenth of a percentage point should move the line less than one pixel.
    start, end = re.findall(r"[ML][\d.]+,([\d.]+)", svg)[-2:]
    assert 0 < float(start) - float(end) < 1


def as_payload(raw: dict):
    """The dict fixtures below, as the typed payload the card now takes.

    The fixtures stay mappings because they are more readable that way and
    because they describe the SHAPE the compute layer produces. The models
    own the adaptation, so this is the same path production takes.
    """
    from traceml_ai.renderers.system.dashboard_models import (
        SystemDashboardPayload,
        SystemRollups,
        SystemSeries,
    )

    return SystemDashboardPayload(
        window_len=raw.get("window_len", 0),
        gpu_available=bool(raw.get("gpu_available")),
        rollups=SystemRollups.from_dict(raw.get("rollups") or {}),
        series=SystemSeries.from_dict(raw.get("series") or {}),
        overview=raw.get("overview"),
        gpu_devices=raw.get("gpu_devices", ()),
    )


def _ctx(raw: dict):
    """One ctx mapping, typed."""
    from traceml_ai.renderers.system.dashboard_models import RunContext

    return RunContext(system_node=raw.get("system_node"))


def as_rollups(raw: dict):
    """One rollups mapping, typed."""
    from traceml_ai.renderers.system.dashboard_models import SystemRollups

    return SystemRollups.from_dict(raw)


def _gpus():
    return [
        {
            "gpu_idx": 0,
            "util_now": 100.0,
            "util_p50": 100.0,
            "mem_used": 6.67 * GIB,
            "mem_total": 16.1 * GIB,
            "temp": 54.0,
            "power": 68.0,
            "power_limit": 70.0,
            "reported": True,
        },
        {
            "gpu_idx": 1,
            "util_now": 0.0,
            "util_p50": 0.0,
            "mem_used": 0.47 * GIB,
            "mem_total": 16.1 * GIB,
            "temp": 41.0,
            "power": 33.0,
            "power_limit": 70.0,
            "reported": True,
        },
    ]


def test_rows_table_reads_per_gpu_and_tints_only_the_busy_row() -> None:
    series = [
        {"gpu_idx": 0, "values": [66.0, 68.0]},
        {"gpu_idx": 1, "values": [33.0, 33.0]},
    ]
    html = rows_html(
        as_rollups({"gpus": _gpus()}).gpus,
        series,
        as_rollups({"rows_over": True, "odd_gpus": [0]}),
    )
    assert "gpu0" in html and "gpu1" in html
    assert "6.67 / 16.1" in html and "0.47 / 16.1" in html
    assert "68 / 70" in html and "33 / 70" in html
    assert "<polyline" in html
    # One tinted row (the busy one) when the spread is over the bar...
    assert html.count("tml-mark") == 1
    assert (
        f'class="tml-mark"><td><span style="color:{gpu_color(0)}">■</span> gpu0'
        in html
    )
    # ...and none when every GPU reads the same.
    calm = rows_html(
        as_rollups({"gpus": _gpus()}).gpus,
        series,
        as_rollups({"rows_over": False}),
    )
    assert "tml-mark" not in calm
    # No verdict words anywhere on the block.
    for word in ("Hot", "Warm", "HIGH", "verdict"):
        assert word not in html


def test_tint_marks_the_odd_ones_out() -> None:
    """The card reads the marked set; the rule itself lives in compute.

    These cases moved with it and are asserted unchanged against
    `_odd_gpus` in tests/display/test_system_section_characterization.py.
    What is checked here is that the card marks what it is handed and
    invents nothing.
    """
    assert odd_ones_out(as_rollups({"odd_gpus": [0]})) == {0}
    assert odd_ones_out(as_rollups({"odd_gpus": [3]})) == {3}
    assert odd_ones_out(as_rollups({"odd_gpus": [0, 2]})) == {0, 2}
    assert odd_ones_out(as_rollups({"odd_gpus": []})) == set()
    assert odd_ones_out(as_rollups({})) == set()


def test_rows_table_shows_absence_not_zero() -> None:
    gpus = _gpus()
    gpus[1].update(
        {
            "util_now": None,
            "mem_used": None,
            "mem_total": None,
            "temp": None,
            "power": None,
            "power_limit": None,
        }
    )
    html = rows_html(as_rollups({"gpus": gpus}).gpus, [], as_rollups({}))
    assert "gpu1" in html
    assert "n/a" in html
    assert "0 / 0" not in html


def test_retained_cpu_chart_uses_its_own_clock() -> None:
    from nicegui import ui

    from traceml_ai.aggregator.display_drivers.nicegui_sections.system_section import (  # noqa: E501
        build_system_section,
        update_system_section,
    )

    base = 1_755_000_000.0
    cpu_t = [base + 60.0 * i for i in range(40)]
    with ui.element("div"):
        panel = build_system_section()
    payload = {
        "window_len": 2,
        "gpu_available": True,
        "rollups": {
            "cpu": {"now": 30.0, "p50": 32.0, "p95": 44.0},
        },
        "series": {
            "x_time": [
                "2026-08-21T10:00:00+00:00",
                "2026-08-21T10:03:20+00:00",
            ],
            "cpu": [30.0, 31.0],
            "cpu_run_mode": "retained",
            "cpu_run": {
                "t": cpu_t,
                "avg": [30.0] * 40,
                "max": [44.0] * 40,
                "span_s": cpu_t[-1] - cpu_t[0],
                "window_s": 120.0,
            },
        },
    }
    update_system_section(panel, as_payload(payload))
    cpu_axis = panel["cpu_chart"].options["xAxis"]
    assert (cpu_axis["min"], cpu_axis["max"]) == (cpu_t[0] - cpu_t[-1], 0)
    assert panel["cpu_label"].text == (
        "cpu utilization · recent history · rolling 2 min"
    )
    # The value beside the whole-run chart is still the recent window's
    # median (32, not the newest 30), so its label names that window.
    assert panel["cpu_value"].text == "32%"
    assert panel["cpu_value_name"].text == "median · last 3 min"
    assert panel["cpu_value_tip"].text.startswith(
        "Median of the samples in the last 3 min."
    )
    assert panel["cpu_value_tip"].text.endswith(CPU_DEFINITION)
    assert panel["cpu_label_tip"].text.startswith("Available history, ")
    assert "Each point averages the previous 2 min." in (
        panel["cpu_label_tip"].text
    )
    assert panel["cpu_label_tip"].text.endswith(CPU_DEFINITION)
    assert "min," not in panel["cpu_label"].text

    # A span or window that formats empty drops its clause instead of
    # leaving "Available history, ." or "the previous ." behind.
    payload["series"]["cpu_run"] = dict(
        payload["series"]["cpu_run"], span_s=0.0, window_s=0.0
    )
    update_system_section(panel, as_payload(payload))
    assert panel["cpu_label"].text == "cpu utilization · recent history"
    assert panel["cpu_label_tip"].text == CPU_DEFINITION


def test_section_builds_and_updates_without_a_browser() -> None:
    from nicegui import ui

    from traceml_ai.aggregator.display_drivers.nicegui_sections.system_section import (  # noqa: E501
        build_system_section,
        update_system_section,
    )

    with ui.element("div"):
        panel = build_system_section()
    payload = {
        "overview": SystemOverview(
            window_s=60,
            timestamps=(0, 2),
            gpu_util=OverviewMetric(25, (50, 0)),
            gpu_memory=OverviewMetric(
                6.67 * GIB, (6.67 * GIB, 5 * GIB), 16.1 * GIB
            ),
            cpu=OverviewMetric(8.5, (8, 9)),
            ram=OverviewMetric(9 * GIB, (8 * GIB, 9 * GIB), 200 * GIB),
        ),
        "window_len": 2,
        "gpu_available": True,
        "rollups": {
            "cpu": {"now": 9.0, "p50": 8.0, "p95": 12.0},
            "gpu_delta": {"now": 0.0, "p95": 100.0},
            # The computer decides both of these now, so a hand-built
            # payload has to carry its answers rather than let the card
            # re-derive them from the rows.
            "rows_over": True,
            "util_range": (0.0, 100.0),
            "gpu_power": {"now": 68.0, "p50": 67.0, "limit": 70.0},
            "gpus": _gpus(),
            "ctx": {"gpu_count": 4},
        },
        "series": {
            "x_time": [
                "2026-08-21T10:00:00+00:00",
                "2026-08-21T10:03:20+00:00",
            ],
            "cpu": [8.0, 9.0],
            "gpu_power": [
                {"gpu_idx": 0, "values": [66.0, 68.0]},
                {"gpu_idx": 1, "values": [33.0, 33.0]},
            ],
        },
    }
    update_system_section(panel, as_payload(payload))
    assert panel["window"].text == "Last 60 seconds"
    assert "25.0" in panel["tiles"]["util"].content
    assert "6.7" in panel["tiles"]["mem"].content
    assert "16.1" in panel["tiles"]["mem"].content
    assert "8.5" in panel["tiles"]["cpu"].content
    assert "200 GiB" in panel["tiles"]["ram"].content
    assert all("<svg" in tile.content for tile in panel["tiles"].values())
    assert panel["points"]["mem"].text == "Highest usage across GPUs"
    # The window median (8), labelled as one, not the newest sample (9).
    assert panel["cpu_value"].text == "8%"
    assert panel["cpu_value_name"].text == "median"
    assert panel["cpu_value_tip"].text == (
        "Median of the samples in the chart window, the last 3 min. "
        + CPU_DEFINITION
    )
    assert panel["rows"].value is True  # spread 100 crossed the bar
    assert (
        panel["rows_hint"].text == "2 GPUs · util 0 to 100% · click to close"
    )
    assert panel["cpu_label"].text == "cpu utilization · last 3 min"
    assert panel["cpu_label_tip"].text == CPU_DEFINITION
    assert panel["cpu_chart"].options["xAxis"]["axisLabel"]["show"] is True
    assert (
        "getHours"
        in panel["cpu_chart"].options["xAxis"]["axisLabel"][":formatter"]
    )
    assert ":formatter" in (
        panel["cpu_chart"].options["tooltip"]["axisPointer"]["label"]
    )
    assert panel["gpu_window"].text == panel["window"].text
    assert "6.7" in panel["gpu_readings"]["mem"].content
    assert "tml-fill-gpu-mem" in panel["gpu_readings"]["mem"].content

    # The user closes the rows; the next identical tick must neither
    # reopen them nor describe them as expanded, and must not re-send
    # the charts.
    panel["rows"].value = False
    sent = []
    panel["cpu_chart"].update = lambda: sent.append("cpu")
    panel["gpu_chart"].update = lambda: sent.append("gpu")
    update_system_section(panel, as_payload(payload))
    assert panel["rows"].value is False
    assert panel["rows_hint"].text == "2 GPUs · util 0 to 100% · click to open"
    assert sent == []

    later = dict(payload)
    later["series"] = dict(payload["series"], cpu=[8.0, 10.0])
    update_system_section(panel, as_payload(later))
    assert set(sent) == {"cpu"}

    # Missing utilization does not hide a measured memory peak.
    no_util = replace(
        payload["overview"], gpu_util=OverviewMetric(None, (None, None))
    )
    update_system_section(panel, as_payload(dict(later, overview=no_util)))
    assert panel["tiles"]["util"].content == "n/a"
    assert "6.7" in panel["tiles"]["mem"].content

    # An idle GPU still reports. Recovery clears the note on the next tick.
    sample = as_payload(later)
    idle = tuple(
        GpuRow(gpu_idx=i, reported=True, util_now=0.0) for i in range(4)
    )
    partial = (idle[0],) + tuple(GpuRow(gpu_idx=i) for i in range(1, 4))
    for gpus, note in (
        (partial, "Latest sample: 1/4 GPUs reporting"),
        (idle, ""),
    ):
        rollups = replace(sample.rollups, gpus=gpus)
        update_system_section(panel, replace(sample, rollups=rollups))
        assert panel["note"].text == note

    # A failed latest tick leaves earlier readings in the 60-second window.
    zeroed = dict(later)
    zeroed["rollups"] = dict(
        later["rollups"], gpus=[{"gpu_idx": 0, "reported": False}]
    )
    update_system_section(panel, as_payload(zeroed))
    assert "GPU sample unreported" in panel["note"].text
    assert "25.0" in panel["tiles"]["util"].content

    # CPU-only hosts hide both GPU views.
    update_system_section(panel, as_payload(_cpu_only_payload()))
    assert panel["gpu_layout"] == "cpu_only"
    for key in ("util", "mem"):
        assert _display(panel["tile_els"][key]) == "none"
        assert "n/a" not in panel["tiles"][key].content
    assert "25.8" in panel["tiles"]["ram"].content
    assert _display(panel["tile_els"]["ram"]) != "none"
    for key in ("gpu_container", "rows", "rows_placeholder"):
        assert _display(panel[key]) == "none", key
    assert "no GPU" not in panel["rows_placeholder"].text


def test_header_names_the_node_when_others_were_dropped() -> None:
    from traceml_ai.aggregator.display_drivers.nicegui_sections.system_section import (  # noqa: E501
        node_scope_text,
    )

    assert node_scope_text(as_rollups({}).ctx) == ""
    one = {"hostname": "a", "node_rank": 0, "nodes_in_window": 1}
    two = {"hostname": "a", "node_rank": 0, "nodes_in_window": 2}
    assert node_scope_text(_ctx({"system_node": one})) == ""
    assert node_scope_text(_ctx({"system_node": two})) == "node 0 of 2"
    # Only the System payload's own facts are read: a strip-style
    # node_count on the dict changes nothing.
    assert node_scope_text(_ctx({"system_node": one, "node_count": 2})) == ""


def test_rolling_window_is_spelled_out_not_named() -> None:
    """A whole-run point smooths a stretch of the run; say how long it is.

    "rolling 2 min" needs no glossary; "per slice" made a reader ask what a
    slice was, and disjoint slices did not smooth a fast oscillation anyway.
    """
    from traceml_ai.renderers.shared.run_series import (
        DEFAULT_RUN_SERIES_POLICY,
    )

    window_for = DEFAULT_RUN_SERIES_POLICY.window_for

    assert format_window(window_for(96 * 60)) == "2 min"  # 96-min run
    assert format_window(window_for(178 * 60)) == "5 min"  # 3-hour
    assert format_window(window_for(23 * 60)) == "30 s"
    assert format_window(window_for(4 * 60)) == "30 s"  # the floor
    assert format_window(window_for(48 * 3600)) == "5 min"  # the cap
    assert format_window(0.0) == ""


def test_a_small_real_reading_is_not_printed_as_zero() -> None:
    """Sub-gigabyte levels retain useful precision, matching Process."""
    from traceml_ai.aggregator.display_drivers.nicegui_sections import (
        system_section,
    )

    assert system_section.format_gb_pair(27 * 1024**2, 16.1 * GIB)[0] == "0.03"
    assert system_section.format_gb_pair(0.5 * GIB, 16.1 * GIB)[0] == "0.50"
    # At and above a gigabyte the extra digit is noise, so one decimal.
    assert system_section.format_gb_pair(6.3 * GIB, 16.1 * GIB)[0] == "6.3"
    # Absence remains distinct from every measured value.
    assert system_section.format_gb_pair(None, 16.1 * GIB)[0] == "n/a"


def test_tiles_abstain_when_the_payload_carries_no_measurement() -> None:
    """Devices can report their capacity without any usable readings."""
    from nicegui import ui

    from traceml_ai.aggregator.display_drivers.nicegui_sections.system_section import (  # noqa: E501
        build_system_section,
        update_system_section,
    )

    with ui.element("div"):
        panel = build_system_section()
    missing = OverviewMetric(None, (None,))
    payload = {
        "overview": SystemOverview(
            60, (0,), missing, missing, missing, missing
        ),
        "window_len": 20,
        "gpu_available": True,
        "rollups": {
            "cpu": {"now": None, "p50": None, "p95": None},
            "gpu_delta": {"now": None, "p95": None},
            "gpu_power": {
                "now": None,
                "p50": None,
                "limit": None,
                "floor": None,
            },
            "gpus": [
                {
                    "gpu_idx": i,
                    "mem_total": 16.1 * GIB,
                    "power_limit": 70.0,
                    "reported": True,
                }
                for i in range(4)
            ],
            "ctx": {"gpu_count": 4},
        },
        "series": {"x_time": [], "cpu": []},
    }

    update_system_section(panel, as_payload(payload))

    assert all(tile.content == "n/a" for tile in panel["tiles"].values())
    # Not "0%", which is what a measured idle host reads, and no "median"
    # label left standing beside a value that is not there.
    assert panel["cpu_value"].text == ""
    assert panel["cpu_value_name"].text == ""


def test_a_widened_bucket_reads_as_hours_not_a_big_minute_count() -> None:
    assert format_window(120.0) == "2 min"
    assert format_window(719.0) == "12 min"
    assert format_window(1440.0) == "24 min"
    assert format_window(3600.0) == "1 h"
    assert format_window(5040.0) == "1 h 24 min"
    assert format_window(7200.0) == "2 h"
    # Unchanged below a minute, and still empty for nothing.
    assert format_window(30.0) == "30 s"
    assert format_window(0.0) == ""
    # The hours branch converts to an integer, which raises on a
    # non-finite value where the old format string produced "nan min".
    # A card formatter has to degrade rather than take the section down.
    assert format_window(float("nan")) == ""
    assert format_window(float("inf")) == ""
    assert format_window(-5.0) == ""


def test_the_card_says_when_its_numbers_are_held_over() -> None:
    """The stale marker has a consumer now.

    The compute layer's one error boundary serves the last good payload
    and writes why onto `SystemRollups.status`. Nothing rendered it, so a
    reader saw a frozen card indistinguishable from a live one: the
    payload said STALE and the tiles printed the held-over numbers as
    current. Propagating read failures without this would have made that
    worse, not better, which is why both land together.
    """
    from nicegui import ui

    from traceml_ai.aggregator.display_drivers.nicegui_sections.system_section import (  # noqa: E501
        build_system_section,
        update_system_section,
    )

    with ui.element("div"):
        panel = build_system_section()
    payload = {
        "window_len": 20,
        "gpu_available": False,
        "rollups": {
            "cpu": {"now": 42.0, "p50": 42.0, "p95": 42.0},
            "status": "STALE (exception: OperationalError)",
            "ctx": {"gpu_count": 0},
        },
        "series": {"x_time": [], "cpu": []},
    }

    update_system_section(panel, as_payload(payload))

    assert "STALE (exception: OperationalError)" in panel["note"].text


def test_a_healthy_card_carries_no_stale_marker() -> None:
    """The marker appears only when the payload carries one."""
    from nicegui import ui

    from traceml_ai.aggregator.display_drivers.nicegui_sections.system_section import (  # noqa: E501
        build_system_section,
        update_system_section,
    )

    with ui.element("div"):
        panel = build_system_section()
    payload = {
        "window_len": 20,
        "gpu_available": False,
        "rollups": {
            "cpu": {"now": 42.0, "p50": 42.0, "p95": 42.0},
            "ctx": {"gpu_count": 0},
        },
        "series": {"x_time": [], "cpu": []},
    }

    update_system_section(panel, as_payload(payload))

    assert "STALE" not in panel["note"].text


def _liveness_payload(state: str, age_s: float) -> dict:
    return {
        "window_len": 20,
        "gpu_available": False,
        "rollups": {
            "cpu": {"now": 42.0, "p50": 42.0, "p95": 42.0},
            "node_liveness": {"state": state, "age_s": age_s},
            "ctx": {"gpu_count": 0},
        },
        "series": {"x_time": [], "cpu": []},
    }


def test_the_card_says_when_the_machine_stopped_reporting() -> None:
    """The liveness answer has a consumer.

    Adopting a freshness rule without rendering it would ship a decision
    nothing reads, which is the same shape as the stale marker that sat
    unread on the payload until it was wired up. A reader looking at a
    tile should not have to check a different part of the page to learn
    the number is old.
    """
    from nicegui import ui

    from traceml_ai.aggregator.display_drivers.nicegui_sections.system_section import (  # noqa: E501
        build_system_section,
        update_system_section,
    )

    with ui.element("div"):
        panel = build_system_section()
    update_system_section(panel, as_payload(_liveness_payload("stale", 47.0)))

    note = panel["note"].text
    assert "not reporting" in note
    # The age is stated, so "old" is a duration rather than a mood.
    assert "47" in note


def test_a_live_machine_gets_no_liveness_note() -> None:
    """The note appears only when there is something to say."""
    from nicegui import ui

    from traceml_ai.aggregator.display_drivers.nicegui_sections.system_section import (  # noqa: E501
        build_system_section,
        update_system_section,
    )

    with ui.element("div"):
        panel = build_system_section()
    update_system_section(panel, as_payload(_liveness_payload("fresh", 1.0)))

    assert "not reporting" not in panel["note"].text


def _display(element) -> str:
    """The CSS display an element was last given, '' if never set."""
    return element._style.get("display", "")


def test_the_first_tick_waits_and_the_gpu_slots_come_back() -> None:
    from nicegui import ui

    from traceml_ai.aggregator.display_drivers.nicegui_sections.system_section import (
        build_system_section,
        update_system_section,
    )

    with ui.element("div"):
        panel = build_system_section()
    update_system_section(panel, as_payload({}))
    assert panel["gpu_layout"] == "waiting"
    assert panel["gpu_empty"].visible
    assert panel["gpu_empty"].text == "Waiting for data"
    assert _display(panel["rows"]) == "none"
    assert panel["rows_placeholder"].text == "GPU details"
    for key in ("util", "mem"):
        assert panel["tiles"][key].content == "n/a"
        assert _display(panel["tile_els"][key]) != "none"

    update_system_section(panel, as_payload(_gpu_payload(_gpus())))
    assert panel["gpu_layout"] == "gpu"
    assert panel["gpu_chart"].visible
    assert not panel["gpu_empty"].visible
    assert _display(panel["rows"]) != "none"
    assert _display(panel["rows_placeholder"]) == "none"


def test_a_payload_of_the_wrong_type_is_ignored() -> None:
    """Anything but a System payload leaves the card as it was."""
    from nicegui import ui

    from traceml_ai.aggregator.display_drivers.nicegui_sections.system_section import (  # noqa: E501
        build_system_section,
        update_system_section,
    )

    with ui.element("div"):
        panel = build_system_section()
    update_system_section(panel, None)
    update_system_section(panel, {"window_len": 2, "rollups": {}})

    assert panel["note"].text == "waiting for data"
    assert panel["tiles"]["ram"].content == "n/a"
    assert panel["_cpu_sig"] is None


def test_gpu_slots_fold_only_once_a_sample_says_there_is_no_gpu() -> None:
    """Three layouts, and the empty payload's default is not a reading.

    ``gpu_available`` is False on the payload before anything was read,
    so it can only mean "no GPU" once a sample has arrived.
    """
    assert gpu_layout(has_data=False, gpu_available=False) == "waiting"
    assert gpu_layout(has_data=True, gpu_available=False) == "cpu_only"
    assert gpu_layout(has_data=True, gpu_available=True) == "gpu"
    assert gpu_layout(has_data=False, gpu_available=True) == "gpu"
    # A sample said there is no GPU, so a later payload without data
    # keeps the fold. Any other card waits, as it did before.
    for previous, expected in (
        ("cpu_only", "cpu_only"),
        ("gpu", "waiting"),
        ("waiting", "waiting"),
    ):
        assert (
            gpu_layout(has_data=False, gpu_available=False, previous=previous)
            == expected
        ), previous
    # A sample always decides for itself.
    assert (
        gpu_layout(has_data=True, gpu_available=True, previous="cpu_only")
        == "gpu"
    )


def _visible_texts(root) -> list:
    """Every string on the card outside a subtree hidden with display:none.

    Tile values are HTML, so their markup is stripped to the words a
    reader sees.
    """
    texts = []
    for element in root.descendants():
        if any(
            node._style.get("display") == "none"
            for node in element.ancestors(include_self=True)
        ):
            continue
        for attr in ("text", "content"):
            value = getattr(element, attr, None)
            if isinstance(value, str) and value:
                texts.append(re.sub(r"<[^>]+>", "", value))
    return texts


def _cpu_only_payload(window_len: int = 20) -> dict:
    missing = OverviewMetric(None, (None, None))
    return {
        "overview": SystemOverview(
            window_s=60,
            timestamps=(0, 58),
            gpu_util=missing,
            gpu_memory=missing,
            cpu=OverviewMetric(42, (46, 38)),
            ram=OverviewMetric(8.4 * GIB, (8 * GIB, 8.4 * GIB), 25.8 * GIB),
        ),
        "window_len": window_len,
        "gpu_available": False,
        "rollups": {
            "cpu": {"now": 38.0, "p50": 42.0, "p95": 60.0},
            "gpu_power": {"now": None, "p50": None, "limit": None},
            "gpus": [],
            "ctx": {"gpu_count": 0},
        },
        "series": {
            "x_time": [
                "2026-08-21T10:00:00+00:00",
                "2026-08-21T10:00:58+00:00",
            ],
            "cpu": [46.0, 38.0],
            "gpu_power": [],
        },
    }


def test_a_cpu_only_card_shows_what_exists_and_no_absence() -> None:
    """CPU and RAM share the row when no GPUs are present."""
    from nicegui import ui

    from traceml_ai.aggregator.display_drivers.nicegui_sections.system_section import (  # noqa: E501
        build_system_section,
        update_system_section,
    )

    with ui.element("div") as root:
        panel = build_system_section()
    # A real run passes through the waiting layout before its first
    # sample arrives.
    update_system_section(panel, as_payload({}))
    assert panel["gpu_layout"] == "waiting"
    update_system_section(panel, as_payload(_cpu_only_payload()))

    assert panel["gpu_layout"] == "cpu_only"
    for key in ("util", "mem"):
        assert _display(panel["tile_els"][key]) == "none", key
    for key in ("gpu_container", "rows", "rows_placeholder"):
        assert _display(panel[key]) == "none", key

    shown = _visible_texts(root)
    joined = " | ".join(shown).lower()
    assert "gpu" not in joined, shown
    assert "n/a" not in joined, shown
    # The RAM tile is labelled for what it holds and reads compactly.
    assert "RAM usage" in shown
    assert "8.4/ 25.8 GiB" in shown
    assert "CPU usage" in shown
    assert "42.0%" in shown
    # The CPU chart keeps its heading and its labelled median, the label
    # directly before the value.
    assert "cpu utilization · last 58 s" in shown
    assert shown.index("median") + 1 == shown.index("42%")
    # Both tooltips wrap, each opening from its own edge of the card.
    for key, edge in (("cpu_label_tip", "left"), ("cpu_value_tip", "right")):
        props = panel[key].props
        assert props["max-width"] == "min(320px, 80vw)", key
        assert props[":offset"] == "[0, 14]", key
        assert props["anchor"] == f"bottom {edge}", key
        assert props["self"] == f"top {edge}", key


def test_a_cpu_only_card_stays_folded_when_its_reads_go_stale(
    tmp_path, monkeypatch
) -> None:
    """A read failure past the stale TTL keeps the GPU slots hidden."""
    from nicegui import ui

    from traceml_ai.aggregator.display_drivers.nicegui_sections.system_section import (  # noqa: E501
        build_system_section,
        update_system_section,
    )
    from traceml_ai.renderers.system.dashboard_compute import (
        SystemDashboardComputer,
    )

    _cpu_db(tmp_path / "run.db", [40.0, 42.0, 44.0])
    computer = SystemDashboardComputer(
        str(tmp_path / "run.db"), stale_ttl_s=0.0
    )
    with ui.element("div") as root:
        panel = build_system_section()
    update_system_section(panel, computer.compute())
    assert panel["gpu_layout"] == "cpu_only"

    monkeypatch.setattr(
        computer._db,
        "connect",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("locked")),
    )
    stale = computer.compute()
    assert stale.window_len == 0
    assert stale.rollups.status == "No fresh system data"
    update_system_section(panel, stale)

    assert panel["gpu_layout"] == "cpu_only"
    for key in ("util", "mem"):
        assert _display(panel["tile_els"][key]) == "none", key
        # Hidden and cleared, so no absence marker waits inside them.
        assert panel["tiles"][key].content == "", key
    for key in ("gpu_container", "rows", "rows_placeholder"):
        assert _display(panel[key]) == "none", key
    assert panel["rows_placeholder"].text == ""
    shown = _visible_texts(root)
    assert "gpu" not in " | ".join(shown).lower(), shown
    assert panel["tiles"]["cpu"].content == "n/a"
    assert panel["tiles"]["ram"].content == "n/a"
    assert "No fresh system data" in panel["note"].text


def test_a_measured_idle_host_reads_median_0_percent() -> None:
    """A median of 0.0 is a measurement, so it is printed and labelled."""
    from nicegui import ui

    from traceml_ai.aggregator.display_drivers.nicegui_sections.system_section import (  # noqa: E501
        build_system_section,
        update_system_section,
    )

    idle = _cpu_only_payload()
    idle["overview"] = replace(idle["overview"], cpu=OverviewMetric(0, (0, 0)))
    idle["rollups"] = dict(
        idle["rollups"], cpu={"now": 0.0, "p50": 0.0, "p95": 0.0}
    )
    with ui.element("div"):
        panel = build_system_section()
    update_system_section(panel, as_payload(idle))

    assert ">0.0<" in panel["tiles"]["cpu"].content
    assert panel["cpu_value"].text == "0%"
    assert panel["cpu_value_name"].text == "median"


def test_a_cpu_only_card_gets_its_gpu_slots_back_when_one_reports() -> None:
    """The fold is a layout state, not a one-way door."""
    from nicegui import ui

    from traceml_ai.aggregator.display_drivers.nicegui_sections.system_section import (  # noqa: E501
        build_system_section,
        update_system_section,
    )

    with ui.element("div"):
        panel = build_system_section()
    update_system_section(panel, as_payload(_cpu_only_payload()))
    gpu = _cpu_only_payload()
    gpu["overview"] = replace(
        gpu["overview"],
        gpu_util=OverviewMetric(99, (98, 100)),
        gpu_memory=OverviewMetric(6.3 * GIB, (6.3 * GIB, 5 * GIB), 16.1 * GIB),
    )
    gpu["gpu_available"] = True
    gpu["gpu_devices"] = _gpu_payload(_gpus())["gpu_devices"]
    gpu["rollups"] = dict(
        gpu["rollups"],
        gpu_power={"now": 66.0, "p50": 66.0, "limit": 70.0},
        gpus=_gpus(),
    )
    gpu["series"] = dict(
        gpu["series"], gpu_power=[{"gpu_idx": 0, "values": [66.0, 68.0]}]
    )
    update_system_section(panel, as_payload(gpu))

    assert panel["gpu_layout"] == "gpu"
    for key in ("util", "mem"):
        assert _display(panel["tile_els"][key]) != "none", key
        assert "<svg" in panel["tiles"][key].content, key
    assert _display(panel["gpu_container"]) != "none"
    assert panel["gpu_chart"].visible
    assert _display(panel["rows"]) != "none"
    assert not panel["gpu_empty"].visible
    assert _display(panel["rows_placeholder"]) == "none"


def _cpu_db(path, cpu_values) -> None:
    """A CPU-only host, one sample every 2 s, through the real writer."""
    from tests.sqlite_fixtures import (
        init_summary_schema,
        insert_system_sample,
        sqlite_database,
    )

    with sqlite_database(path, init_summary_schema) as conn:
        for seq, cpu in enumerate(cpu_values):
            insert_system_sample(
                conn,
                row_id=seq + 1,
                rank=0,
                ts=1000.0 + 2.0 * seq,
                gpu_available=False,
                gpu_count=0,
                seq=seq,
                cpu_percent=cpu,
                ram_used_bytes=8.4 * GIB,
                ram_total_bytes=25.8 * GIB,
            )


def test_the_cpu_value_is_the_median_of_the_samples_drawn(tmp_path) -> None:
    """The labelled median is the median of exactly the plotted window.

    Read through the real compute layer, because the claim spans both
    ends: the payload's p50 and the chart's points come from the same
    samples, and the label names the span those samples cover. The
    newest sample differs from the median on purpose, so a value that
    silently became the latest reading would fail here.
    """
    import statistics

    from nicegui import ui

    from traceml_ai.aggregator.display_drivers.nicegui_sections.system_section import (  # noqa: E501
        build_system_section,
        update_system_section,
    )
    from traceml_ai.renderers.system.dashboard_compute import (
        SystemDashboardComputer,
    )

    # 100 samples: exactly the dashboard window, so the chart is recent.
    # Each level repeats, so the two middle samples are equal and the
    # median is a whole number: rounding plays no part in the match.
    values = [20.0 + (seq * 7) % 33 for seq in range(100)]
    _cpu_db(tmp_path / "recent.db", values)
    payload = SystemDashboardComputer(str(tmp_path / "recent.db")).compute(
        window_n=100
    )
    assert payload.series.cpu_run_mode == "recent"
    with ui.element("div"):
        panel = build_system_section()
    update_system_section(panel, payload)

    drawn = [y for _x, y in panel["cpu_chart"].options["series"][0]["data"]]
    assert len(drawn) == 100
    median = statistics.median(drawn)
    assert median == int(median)
    assert panel["cpu_value"].text == f"{median:.0f}%"
    assert panel["cpu_value"].text != f"{drawn[-1]:.0f}%"
    assert panel["cpu_value_name"].text == "median"
    # 99 gaps of 2 s: the heading and the tooltip name the same window.
    assert panel["cpu_label"].text == "cpu utilization · last 3 min"
    assert "the last 3 min." in panel["cpu_value_tip"].text

    # A longer run switches the chart to whole-run history; the value
    # stays the median of the newest 100 samples and says so.
    longer = [20.0 + (seq * 7) % 33 for seq in range(160)]
    _cpu_db(tmp_path / "long.db", longer)
    payload = SystemDashboardComputer(str(tmp_path / "long.db")).compute(
        window_n=100
    )
    assert payload.series.cpu_run_mode == "retained"
    with ui.element("div"):
        panel = build_system_section()
    update_system_section(panel, payload)

    window = longer[-100:]
    assert statistics.median(window) == int(statistics.median(window))
    assert panel["cpu_value"].text == f"{statistics.median(window):.0f}%"
    assert panel["cpu_value"].text != f"{window[-1]:.0f}%"
    assert panel["cpu_value_name"].text == "median · last 3 min"


def _gpu_payload(gpus: list) -> dict:
    device = GpuDeviceMetrics(
        gpu_idx=0,
        utilization=OverviewMetric(50, (100, 0)),
        memory=OverviewMetric(3 * GIB, (2 * GIB, 3 * GIB), 16 * GIB),
        power=OverviewMetric(67, (66, 68)),
        temperature=OverviewMetric(60, (60, 55)),
    )
    host = OverviewMetric(None, (None, None))
    return {
        "overview": SystemOverview(
            window_s=60,
            timestamps=(1000, 1002),
            gpu_util=device.utilization,
            gpu_memory=device.memory,
            gpu_power=device.power,
            gpu_temperature=device.temperature,
            cpu=host,
            ram=host,
        ),
        "gpu_devices": tuple(
            replace(device, gpu_idx=g["gpu_idx"]) for g in gpus
        ),
        "window_len": 2,
        "gpu_available": True,
        "rollups": {
            "cpu": {"now": 9.0, "p50": 8.0},
            "gpu_power": {"now": 66.0, "p50": 66.0, "limit": 70.0},
            "gpus": gpus,
        },
        "series": {
            "x_time": [
                "2026-08-21T10:00:00+00:00",
                "2026-08-21T10:03:20+00:00",
            ],
            "cpu": [8.0, 9.0],
            "gpu_power": [
                {"gpu_idx": g["gpu_idx"], "values": [66.0, 68.0]} for g in gpus
            ],
        },
    }


def test_one_gpu_retains_temperature_in_gpu_details() -> None:
    from nicegui import ui

    from traceml_ai.aggregator.display_drivers.nicegui_sections.system_section import (  # noqa: E501
        build_system_section,
        update_system_section,
    )

    with ui.element("div"):
        panel = build_system_section()
    update_system_section(panel, as_payload(_gpu_payload(_gpus()[:1])))

    assert _display(panel["rows"]) != "none"
    assert "temp °C" in panel["rows_html"].content
    assert panel["points"]["mem"].text == "GPU memory used"
    assert "Average per GPU" not in panel["gpu_readings"]["util"].content
    assert len(panel["gpu_chart"].options["series"]) == 1


@pytest.mark.parametrize(
    "key,title,unit,values",
    [
        ("util", "GPU utilization", "%", [100, 0]),
        ("mem", "GPU memory", "GiB", [2, 3]),
        ("power", "GPU power", "W", [66, 68]),
        ("temp", "Temperature", "°C", [60, 55]),
    ],
)
def test_gpu_selection_updates_the_same_chart(key, title, unit, values):
    from nicegui import ui

    from traceml_ai.aggregator.display_drivers.nicegui_sections.system_section import (
        build_system_section,
        update_system_section,
    )

    with ui.element("div"):
        panel = build_system_section()
    chart = panel["gpu_chart"]
    update_system_section(panel, as_payload(_gpu_payload(_gpus())))
    _select_gpu_metric(panel, key)

    assert panel["gpu_title"].text == title
    assert panel["gpu_cards"][key].props["aria-pressed"] == "true"
    assert "Average per GPU" in panel["gpu_readings"]["util"].content
    assert "Peak" in panel["gpu_readings"]["mem"].content
    assert panel["gpu_limit"].text == (
        "70 W limit per GPU" if key == "power" else ""
    )
    assert chart.options["xAxis"]["min"] == -60
    assert unit in chart.options["tooltip"][":valueFormatter"]
    lines = chart.options["series"]
    assert [line["name"] for line in lines] == ["GPU 0", "GPU 1"]
    assert lines[0]["data"] == [[-2, values[0]], [0, values[1]]]
    assert lines[1]["lineStyle"]["color"] == gpu_color(1)


def test_gpu_chart_tracks_devices_even_when_the_overview_is_unchanged():
    from nicegui import ui

    from traceml_ai.aggregator.display_drivers.nicegui_sections.system_section import (
        build_system_section,
        update_system_section,
    )

    with ui.element("div"):
        panel = build_system_section()
    data = as_payload(_gpu_payload(_gpus()))
    first, second = data.gpu_devices
    missing = OverviewMetric(None, (None, None))
    gap = replace(first, power=OverviewMetric(66, (66, None)))
    quiet = replace(second, power=missing)
    partial = replace(
        data,
        overview=replace(data.overview, gpu_power=gap.power),
        gpu_devices=(gap, quiet),
    )
    update_system_section(panel, partial)
    _select_gpu_metric(panel, "power")
    chart = panel["gpu_chart"]
    line = chart.options["series"][0]
    assert line["data"] == [[-2, 66], [0, None]]
    assert line["showSymbol"]

    swapped = (replace(first, power=missing), replace(second, power=gap.power))
    update_system_section(panel, replace(partial, gpu_devices=swapped))
    assert chart.options["series"][1]["data"] == [[-2, 66], [0, None]]
    update_system_section(
        panel,
        replace(
            data,
            overview=replace(data.overview, gpu_power=missing),
            gpu_devices=(swapped[0], quiet),
        ),
    )
    assert panel["gpu_readings"]["power"].content == "n/a"
    assert not chart.visible and panel["gpu_empty"].text == "Not reported"
    assert chart.options["series"] == []
    update_system_section(panel, data)
    assert chart.visible and not panel["gpu_empty"].visible
    assert panel["gpu_metric"] == "power"


def _two_gpu_payload(*, rows_over: bool) -> dict:
    return {
        "window_len": 2,
        "gpu_available": True,
        "rollups": {
            "cpu": {"now": 9.0, "p50": 8.0, "p95": 12.0},
            "gpu_delta": {"now": 0.0, "p95": 5.0},
            "rows_over": rows_over,
            "util_range": (20.0, 30.0),
            "gpu_power": {"now": 68.0, "p50": 67.0, "limit": 70.0},
            "gpus": _gpus(),
            "ctx": {"gpu_count": 2},
        },
        "series": {
            "x_time": [
                "2026-08-21T10:00:00+00:00",
                "2026-08-21T10:03:20+00:00",
            ],
            "cpu": [8.0, 9.0],
            "gpu_power": [
                {"gpu_idx": 0, "values": [66.0, 68.0]},
                {"gpu_idx": 1, "values": [33.0, 33.0]},
            ],
        },
    }


def test_section_hint_reads_like_the_gpu_details_header() -> None:
    from traceml_ai.aggregator.display_drivers.nicegui_sections.system_section import (  # noqa: E501
        section_hint,
    )

    assert section_hint(False) == "click to open"
    assert section_hint(True) == "click to close"


def test_cpu_and_gpu_details_open_independently() -> None:
    from nicegui import ui

    from traceml_ai.aggregator.display_drivers.nicegui_sections.system_section import (  # noqa: E501
        build_system_section,
        update_system_section,
    )

    with ui.element("div"):
        panel = build_system_section()
    update_system_section(panel, as_payload(_two_gpu_payload(rows_over=False)))

    assert panel["cpu"].value is False
    assert panel["rows"].value is False
    assert panel["cpu_hint"].text == "click to open"
    panel["cpu"].value = True
    assert panel["cpu_hint"].text == "click to close"
    assert panel["rows"].value is False
    panel["rows"].value = True
    update_system_section(panel, as_payload(_two_gpu_payload(rows_over=False)))
    assert panel["cpu"].value is True
    assert panel["rows"].value is True


def test_gpu_details_header_follows_a_click_without_waiting_for_a_tick() -> (
    None
):
    from nicegui import ui

    from traceml_ai.aggregator.display_drivers.nicegui_sections.system_section import (  # noqa: E501
        build_system_section,
        update_system_section,
    )

    with ui.element("div"):
        panel = build_system_section()
    update_system_section(panel, as_payload(_two_gpu_payload(rows_over=False)))
    assert panel["rows_hint"].text == "2 GPUs · util 20 to 30% · click to open"

    panel["rows"].value = True
    assert (
        panel["rows_hint"].text == "2 GPUs · util 20 to 30% · click to close"
    )

    # The spread crossing the bar still opens it on its own.
    with ui.element("div"):
        spread = build_system_section()
    update_system_section(spread, as_payload(_two_gpu_payload(rows_over=True)))
    assert spread["rows"].value is True
    assert spread["cpu"].value is False
