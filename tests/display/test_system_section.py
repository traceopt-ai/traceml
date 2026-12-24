# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""System overview, resource charts and per-device summary."""

from __future__ import annotations

import re
from dataclasses import replace

import pytest

pytest.importorskip("nicegui")

from traceml_ai.aggregator.display_drivers.nicegui_sections.system_section import (  # noqa: E402,E501
    _select_gpu_metric,
    format_gb_pair,
    series_color,
    gpu_layout,
    overview_sparkline,
)
from traceml_ai.renderers.system.dashboard_models import (  # noqa: E402
    GpuDeviceMetrics,
    GpuRow,
    OverviewMetric,
    SystemOverview,
)

GIB = float(1024**3)


def test_levels_carry_their_denominator() -> None:
    assert format_gb_pair(6.31 * GIB, 16.1 * GIB) == ("6.3", "/ 16.1 GiB")
    assert format_gb_pair(9.0 * GIB, 200.0 * GIB) == ("9.0", "/ 200 GiB")
    assert format_gb_pair(None, 16.1 * GIB) == ("—", "")
    # Changed deliberately: sub-gigabyte values keep useful precision.
    assert format_gb_pair(0.47 * GIB, None) == ("0.47", "GiB")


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
    )

    return SystemDashboardPayload(
        window_len=raw.get("window_len", 0),
        gpu_available=bool(raw.get("gpu_available")),
        rollups=SystemRollups.from_dict(raw.get("rollups") or {}),
        overview=raw.get("overview"),
        gpu_devices=raw.get("gpu_devices", ()),
    )


def _ctx(raw: dict):
    """One ctx mapping, typed."""
    from traceml_ai.renderers.system.dashboard_models import RunContext

    return RunContext(system_node=raw.get("system_node"))


def _gpus():
    return [
        {"gpu_idx": idx, "power_limit": 70.0, "reported": True}
        for idx in range(2)
    ]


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
            "gpus": _gpus(),
            "ctx": {"gpu_count": 4},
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
    assert panel["host_window"].text == panel["window"].text
    assert panel["cpu_value"].text == "8.5% avg"
    assert panel["ram_value"].text == "9.0 / 200 GiB peak"
    for key in ("cpu", "ram"):
        options = panel[f"{key}_chart"].options
        assert options["series"][0]["data"] == [[-2, 8], [0, 9]]
        assert (options["xAxis"]["min"], options["xAxis"]["max"]) == (-60, 0)
        assert "getHours" in options["xAxis"]["axisLabel"][":formatter"]
        assert ":formatter" in options["tooltip"]["axisPointer"]["label"]
    assert panel["gpu_window"].text == panel["window"].text
    assert "6.7" in panel["gpu_readings"]["mem"].content
    assert "tml-fill-gpu-mem" in panel["gpu_readings"]["mem"].content

    # An identical tick should not resend the charts.
    sent = []
    panel["cpu_chart"].update = lambda: sent.append("cpu")
    panel["ram_chart"].update = lambda: sent.append("ram")
    panel["gpu_chart"].update = lambda: sent.append("gpu")
    update_system_section(panel, as_payload(payload))
    assert sent == []

    later = dict(payload)
    later["overview"] = replace(
        payload["overview"], cpu=OverviewMetric(9, (8, 10))
    )
    update_system_section(panel, as_payload(later))
    assert set(sent) == {"cpu"}

    # Missing utilization does not hide a measured memory peak.
    no_util = replace(
        payload["overview"], gpu_util=OverviewMetric(None, (None, None))
    )
    update_system_section(panel, as_payload(dict(later, overview=no_util)))
    assert panel["tiles"]["util"].content == "—"
    assert "6.7" in panel["tiles"]["mem"].content

    # An idle GPU still reports. Recovery clears the note on the next tick.
    sample = as_payload(later)
    idle = tuple(GpuRow(gpu_idx=i, reported=True) for i in range(4))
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
        assert "—" not in panel["tiles"][key].content
    assert "25.8" in panel["tiles"]["ram"].content
    assert _display(panel["tile_els"]["ram"]) != "none"
    assert _display(panel["gpu_container"]) == "none"
    assert not panel["device_summary"].visible


def test_header_names_the_node_when_others_were_dropped() -> None:
    from traceml_ai.aggregator.display_drivers.nicegui_sections.system_section import (  # noqa: E501
        node_scope_text,
    )

    assert node_scope_text(None) == ""
    one = {"hostname": "a", "node_rank": 0, "nodes_in_window": 1}
    two = {"hostname": "a", "node_rank": 0, "nodes_in_window": 2}
    assert node_scope_text(_ctx({"system_node": one})) == ""
    assert node_scope_text(_ctx({"system_node": two})) == "node 0 of 2"
    # Only the System payload's own facts are read: a strip-style
    # node_count on the dict changes nothing.
    assert node_scope_text(_ctx({"system_node": one, "node_count": 2})) == ""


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
    assert system_section.format_gb_pair(None, 16.1 * GIB)[0] == "—"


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
            "gpus": [
                {
                    "gpu_idx": i,
                    "power_limit": 70.0,
                    "reported": True,
                }
                for i in range(4)
            ],
            "ctx": {"gpu_count": 4},
        },
    }

    update_system_section(panel, as_payload(payload))

    assert all(tile.content == "—" for tile in panel["tiles"].values())
    assert panel["note"].text == ""
    for key in ("cpu", "ram"):
        assert panel[f"{key}_value"].text == "—"
        assert panel[f"{key}_empty"].text == "Not reported"
        assert not panel[f"{key}_chart"].visible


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
            "status": "STALE (exception: OperationalError)",
            "ctx": {"gpu_count": 0},
        },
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
            "ctx": {"gpu_count": 0},
        },
    }

    update_system_section(panel, as_payload(payload))

    assert "STALE" not in panel["note"].text


def _liveness_payload(state: str, age_s: float) -> dict:
    return {
        "window_len": 20,
        "gpu_available": False,
        "rollups": {
            "node_liveness": {"state": state, "age_s": age_s},
            "ctx": {"gpu_count": 0},
        },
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
    assert not panel["device_summary"].visible
    for key in ("util", "mem"):
        assert panel["tiles"][key].content == "—"
        assert _display(panel["tile_els"][key]) != "none"

    update_system_section(panel, as_payload(_gpu_payload(_gpus())))
    assert panel["gpu_layout"] == "gpu"
    assert panel["gpu_chart"].visible
    assert not panel["gpu_empty"].visible
    assert panel["device_summary"].visible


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
    assert panel["tiles"]["ram"].content == "—"
    assert "gpu_data" not in panel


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
            "gpus": [],
            "ctx": {"gpu_count": 0},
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
    assert _display(panel["gpu_container"]) == "none"
    assert not panel["device_summary"].visible

    shown = _visible_texts(root)
    joined = " | ".join(shown).lower()
    assert "gpu" not in joined, shown
    assert "—" not in joined, shown
    # The RAM tile is labelled for what it holds and reads compactly.
    assert "RAM usage" in shown
    assert "8.4/ 25.8 GiB" in shown
    assert "CPU usage" in shown
    assert "42.0%" in shown
    assert "42.0% avg" in shown
    assert "8.4 / 25.8 GiB peak" in shown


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
    assert _display(panel["gpu_container"]) == "none"
    assert not panel["device_summary"].visible
    shown = _visible_texts(root)
    assert "gpu" not in " | ".join(shown).lower(), shown
    assert panel["tiles"]["cpu"].content == "—"
    assert panel["tiles"]["ram"].content == "—"
    assert "No fresh system data" in panel["note"].text
    assert panel["host_note"].text == panel["note"].text
    for key in ("cpu", "ram"):
        assert not panel[f"{key}_chart"].visible
        assert panel[f"{key}_empty"].text == "Waiting for data"


def test_a_single_idle_sample_is_visible_even_when_ram_is_missing() -> None:
    from nicegui import ui

    from traceml_ai.aggregator.display_drivers.nicegui_sections.system_section import (  # noqa: E501
        build_system_section,
        update_system_section,
    )

    idle = _cpu_only_payload(window_len=1)
    idle["overview"] = replace(
        idle["overview"],
        timestamps=(1,),
        cpu=OverviewMetric(0, (0,)),
        ram=OverviewMetric(None, (None,)),
    )
    with ui.element("div"):
        panel = build_system_section()
    update_system_section(panel, as_payload(idle))

    assert ">0.0<" in panel["tiles"]["cpu"].content
    assert panel["cpu_value"].text == "0.0% avg"
    line = panel["cpu_chart"].options["series"][0]
    assert line["showSymbol"] and line["data"] == [[0, 0]]
    assert panel["ram_empty"].visible and not panel["ram_chart"].visible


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
    update_system_section(panel, as_payload(_gpu_payload(_gpus())))

    assert panel["gpu_layout"] == "gpu"
    for key in ("util", "mem"):
        assert _display(panel["tile_els"][key]) != "none", key
        assert "<svg" in panel["tiles"][key].content, key
    assert _display(panel["gpu_container"]) != "none"
    assert panel["gpu_chart"].visible
    assert panel["device_summary"].visible
    assert not panel["gpu_empty"].visible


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
            "gpus": gpus,
        },
    }


def test_one_gpu_keeps_the_cards_and_chart_without_a_device_summary() -> None:
    from nicegui import ui

    from traceml_ai.aggregator.display_drivers.nicegui_sections.system_section import (  # noqa: E501
        build_system_section,
        update_system_section,
    )

    with ui.element("div"):
        panel = build_system_section()
    update_system_section(panel, as_payload(_gpu_payload(_gpus()[:1])))

    assert not panel["device_summary"].visible
    assert "60" in panel["gpu_readings"]["temp"].content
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
    summary = panel["device_summary"].content
    _select_gpu_metric(panel, key)

    assert panel["device_summary"].content == summary
    assert panel["gpu_title"].text == title
    assert panel["gpu_cards"][key].props["aria-pressed"] == "true"
    assert "Average per GPU" in panel["gpu_readings"]["util"].content
    assert "Peak" in panel["gpu_readings"]["mem"].content
    assert panel["gpu_limit"].text == (
        "70 W limit per GPU" if key == "power" else ""
    )
    axis = chart.options["xAxis"]
    assert axis["min"] == -60
    assert "getHours" in axis["axisLabel"][":formatter"]
    assert unit in chart.options["tooltip"][":valueFormatter"]
    lines = chart.options["series"]
    assert [line["name"] for line in lines] == ["GPU 0", "GPU 1"]
    assert lines[0]["data"] == [[-2, values[0]], [0, values[1]]]
    assert lines[1]["lineStyle"]["color"] == series_color(1)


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
    summary = panel["device_summary"]
    assert summary.content.index("66 W") < summary.content.index("—")

    swapped = (replace(first, power=missing), replace(second, power=gap.power))
    update_system_section(panel, replace(partial, gpu_devices=swapped))
    assert chart.options["series"][1]["data"] == [[-2, 66], [0, None]]
    assert summary.content.index("—") < summary.content.index("66 W")
    update_system_section(
        panel,
        replace(
            data,
            overview=replace(data.overview, gpu_power=missing),
            gpu_devices=(swapped[0], quiet),
        ),
    )
    assert panel["gpu_readings"]["power"].content == "—"
    assert not chart.visible and panel["gpu_empty"].text == "Not reported"
    assert chart.options["series"] == []
    update_system_section(panel, data)
    assert chart.visible and not panel["gpu_empty"].visible
    assert panel["gpu_metric"] == "power"


def test_device_summary_uses_window_values_and_chart_colors() -> None:
    from nicegui import ui

    from traceml_ai.aggregator.display_drivers.nicegui_sections.system_section import (
        build_system_section,
        update_system_section,
    )

    with ui.element("div"):
        panel = build_system_section()
    data = as_payload(_gpu_payload(_gpus()))
    first, second = data.gpu_devices
    idle = replace(
        second,
        gpu_idx=3,
        utilization=OverviewMetric(0, (0, 0)),
        memory=OverviewMetric(0.03 * GIB, (0, 0.03 * GIB)),
    )
    update_system_section(panel, replace(data, gpu_devices=(first, idle)))

    summary = panel["device_summary"]
    assert summary.visible
    assert (
        series_color(0) in summary.content
        and series_color(3) in summary.content
    )
    assert re.findall(r"<td>(.*?)</td>", summary.content) == [
        "50.0%",
        "3.0 GiB",
        "67 W",
        "60 °C",
        "0.0%",
        "0.03 GiB",
        "67 W",
        "60 °C",
    ]

    missing = OverviewMetric(None, (None, None))
    silent = tuple(
        GpuDeviceMetrics(i, missing, missing, missing, missing) for i in (0, 1)
    )
    update_system_section(panel, replace(data, gpu_devices=silent))
    assert not summary.visible and not summary.content

    # A single measured zero is enough to bring the comparison back.
    zero = replace(silent[0], utilization=OverviewMetric(0, (0, 0)))
    update_system_section(panel, replace(data, gpu_devices=(zero, silent[1])))
    assert (
        summary.visible
        and "0.0%" in summary.content
        and "—" in summary.content
    )

    update_system_section(panel, as_payload(_gpu_payload(_gpus()[:1])))
    assert not summary.visible and not summary.content
