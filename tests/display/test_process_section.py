# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Trainer process resource cards, per-rank history and rank details."""

from __future__ import annotations

import html
import re
from dataclasses import replace
from unittest.mock import Mock

import pytest

pytest.importorskip("nicegui")

from traceml_ai.aggregator.display_drivers.nicegui_sections import (  # noqa: E402
    process_section,
)
from traceml_ai.renderers.process.dashboard_compute import (  # noqa: E402
    ProcessDashboardComputer,
)
from traceml_ai.renderers.process.dashboard_models import (  # noqa: E402
    ProcessDashboardPayload,
    RankCoverage,
    RankSnapshot,
    TrainerMetrics,
    TrainerSample,
)

GIB = float(1024**3)


@pytest.fixture
def panel(monkeypatch):
    section = process_section.build_process_section()
    # These synchronous tests have no live browser or event loop.
    monkeypatch.setattr(section["grid"].client, "run_javascript", Mock())
    yield section
    section["card"].delete()


def _shown(panel: dict) -> str:
    parts = [panel["window"].text, panel["context"].text]
    for key, tile in panel["tile_els"].items():
        if tile.visible:
            parts.append(panel["tiles"][key].content)
    if panel["rows"].visible:
        parts.extend([panel["rows_title"].text, panel["rows_html"].content])
    return "\n".join(parts)


def _rank(
    index: int,
    *,
    capacity: float = 25.0,
    rss: float = 2.0 * GIB,
    reserved: float = 6.0 * GIB,
    allocated: float = 4.0 * GIB,
    freshness: str = "fresh",
    age_s: float = 2.0,
) -> RankSnapshot:
    return RankSnapshot(
        global_rank=index,
        node_rank=0,
        gpu_index=index,
        samples=(
            TrainerSample(101 + index, capacity, rss, allocated, reserved),
            TrainerSample(103 + index, capacity, rss, allocated, reserved),
        ),
        metrics=TrainerMetrics(capacity, rss, allocated, reserved),
        ram_total_bytes=64.0 * GIB,
        gpu_reserved_p50_bytes=reserved,
        gpu_total_bytes=40.0 * GIB,
        age_s=age_s,
        freshness=freshness,
    )


def _payload(
    *,
    ranks=(0, 1),
    gpu: bool = True,
    imbalance=None,
    rows_open: bool = False,
    stale: int = 0,
    unknown: int = 0,
) -> ProcessDashboardPayload:
    snapshots = tuple(
        _rank(
            i,
            reserved=(6.0 * GIB if gpu else None),
            allocated=(4.0 * GIB if gpu else None),
        )
        for i in ranks
    )
    if not gpu:
        snapshots = tuple(
            replace(r, gpu_index=None, gpu_total_bytes=None) for r in snapshots
        )
    return ProcessDashboardPayload(
        window_len=3,
        ranks=snapshots,
        coverage=RankCoverage(
            total=len(snapshots),
            live=len(snapshots) - stale - unknown,
            stale=stale,
            unknown=unknown,
        ),
        metrics=TrainerMetrics(
            87.5, 2.5 * GIB, 6 * GIB if gpu else None, 7 * GIB if gpu else None
        ),
        cpu_highlight_rank=ranks[-1],
        ram_highlight_rank=ranks[0],
        reserved_imbalance_percent=imbalance,
        rows_open=rows_open,
    )


# --- the header ----------------------------------------------------------
def test_one_rank_names_its_trainer_process(panel):
    process_section.update_process_section(panel, _payload(ranks=(0,)))
    assert panel["context"].text == "Rank 0 · Trainer process only"


def test_many_ranks_show_the_reporting_count(panel):
    process_section.update_process_section(panel, _payload(ranks=(0, 1, 2)))
    assert panel["context"].text == (
        "3 ranks reporting · one trainer process per rank"
    )


def test_a_stale_rank_is_not_counted_as_reporting(panel):
    """The tiles exclude it, so the header must not claim it reports."""
    process_section.update_process_section(
        panel, _payload(ranks=(0, 1), stale=1)
    )
    assert panel["context"].text == (
        "1 of 2 ranks reporting · one trainer process per rank"
    )


def test_one_rank_that_stopped_says_so_in_the_header(panel):
    """One rank has no rank details, so the header carries the fact."""
    process_section.update_process_section(
        panel, _payload(ranks=(0,), stale=1)
    )
    assert panel["context"].text == (
        "Rank 0 · Trainer process only · not reporting"
    )


def test_before_any_data_the_header_waits(panel):
    """Nothing is known yet, so no rank and no window are named."""
    process_section.update_process_section(panel, ProcessDashboardPayload())
    assert panel["window"].text == ""
    assert panel["context"].text == "waiting for data"
    assert panel["cpu_empty"].text == "Waiting for data"


# --- the summary tiles ---------------------------------------------------
@pytest.mark.parametrize(
    "ranks, caption", [((0,), "Average"), ((0, 1), "Average per rank")]
)
def test_cards_report_recent_averages_and_peaks(panel, ranks, caption):
    process_section.update_process_section(panel, _payload(ranks=ranks))
    assert panel["window"].text == "Last 60 seconds"
    assert all(tile.visible for tile in panel["tile_els"].values())
    tiles = panel["tiles"]
    assert "87.5" in tiles["cpu"].content and "%" in tiles["cpu"].content
    assert caption in tiles["cpu"].content
    for key, value in (("rss", "2.5"), ("alloc", "6.0"), ("reserved", "7.0")):
        assert value in tiles[key].content
        assert "GiB" in tiles[key].content and "Peak" in tiles[key].content


def test_zero_is_visible_and_missing_readings_show_only_a_dash(panel):
    data = replace(_payload(), metrics=TrainerMetrics(0, None, 0, None))
    process_section.update_process_section(panel, data)
    assert "0.0" in panel["tiles"]["cpu"].content
    assert "0.0" in panel["tiles"]["alloc"].content
    assert panel["tiles"]["rss"].content == "—"
    assert panel["tiles"]["reserved"].content == "—"


# --- a CPU-only host -----------------------------------------------------
def test_an_empty_first_tick_keeps_the_four_tile_row(panel):
    """Before any rank reports, nothing is known about the GPU either way.

    The empty payload answers ``gpu_available`` with False only because it
    has no ranks to ask. Hiding the CUDA tiles there would make every GPU
    host's card jump when its first sample arrives.
    """
    process_section.update_process_section(panel, ProcessDashboardPayload())
    assert all(tile.visible for tile in panel["tile_els"].values())
    for key in ("reserved", "alloc"):
        assert panel["tiles"][key].content == "—"


def test_a_cpu_only_run_gives_the_two_summaries_the_whole_row(panel):
    process_section.update_process_section(panel, _payload(gpu=False))
    assert "tml-two" in panel["grid"].classes
    assert not panel["tile_els"]["reserved"].visible
    assert not panel["tile_els"]["alloc"].visible
    assert panel["tile_els"]["cpu"].visible
    assert panel["tile_els"]["rss"].visible


@pytest.mark.parametrize("ranks", [(0,), (0, 1)])
def test_a_cpu_only_run_says_nothing_about_a_gpu(panel, ranks):
    """A CPU-only run omits GPU fields from the tiles and rank details."""
    process_section.update_process_section(
        panel, _payload(ranks=ranks, gpu=False)
    )
    shown = _shown(panel)
    assert "—" not in shown
    assert "no GPU" not in shown
    assert "cuda" not in shown.lower()


def test_a_host_whose_gpu_reports_late_gets_its_tiles_back(panel):
    process_section.update_process_section(panel, _payload(gpu=False))
    process_section.update_process_section(panel, _payload())
    assert "tml-two" not in panel["grid"].classes
    assert all(tile.visible for tile in panel["tile_els"].values())


# --- the words the card must not use -------------------------------------
@pytest.mark.parametrize(
    "ranks,gpu", [((0,), True), ((0,), False), ((0, 1), True), ((0, 1), False)]
)
def test_the_card_uses_no_implementation_terms(panel, ranks, gpu):
    process_section.update_process_section(
        panel, _payload(ranks=ranks, gpu=gpu)
    )
    primary = _shown(panel)
    for term in ("RSS", "rss", "highest median", "capacity per rank"):
        assert term not in primary, term
    assert "Total" not in _shown(panel)


@pytest.mark.parametrize("gpu", [True, False])
def test_one_rank_carries_no_comparative_wording(panel, gpu):
    process_section.update_process_section(
        panel, _payload(ranks=(0,), gpu=gpu)
    )
    shown = _shown(panel).lower()
    for word in ("busiest", "highest", "per rank", "by rank", "least"):
        assert word not in shown, word


def test_a_payload_of_the_wrong_type_is_ignored(panel):
    process_section.update_process_section(panel, None)
    process_section.update_process_section(panel, {"ranks": []})
    assert panel["tiles"]["cpu"].content == "—"


def test_trainer_metrics_share_a_clock_and_stable_rank_colors(panel):
    process_section.update_process_section(panel, _payload())
    for key, value in (("cpu", 25), ("rss", 2), ("alloc", 4), ("reserved", 6)):
        card = panel["tile_els"][key]
        assert card.tag == "button"
        assert "trainerMetric" in card.props[":aria-pressed"]
        options = panel[f"{key}_chart"].options
        assert options["xAxis"]["min"] == -60
        first, second = options["series"]
        assert [first["name"], second["name"]] == ["Rank 0", "Rank 1"]
        assert first["data"] == [[-3, value], [-1, value]]
        assert second["data"] == [[-2, value], [0, value]]
        assert first["lineStyle"]["color"] != second["lineStyle"]["color"]
        assert panel[f"{key}_legend"].content == panel["cpu_legend"].content


def test_missing_cuda_samples_leave_gaps_and_empty_windows_clear_the_chart(
    panel,
):
    data = _payload(ranks=(0,))
    rank = replace(
        data.ranks[0],
        samples=(
            TrainerSample(100, 0, 0, 0, 0),
            TrainerSample(102, 0, 0, None, None),
        ),
    )
    process_section.update_process_section(panel, replace(data, ranks=(rank,)))
    chart = panel["alloc_chart"]
    (line,) = chart.options["series"]
    assert line["data"] == [[-2, 0], [0, None]]
    assert line["showSymbol"]
    process_section.update_process_section(panel, ProcessDashboardPayload())
    assert not chart.visible
    assert chart.options["series"] == []
    assert not panel["alloc_legend"].content


def test_a_temporary_error_does_not_replace_empty_chart_labels(panel):
    from traceml_ai.aggregator.display_drivers.nicegui import render_error

    data = ProcessDashboardPayload()
    process_section.update_process_section(panel, data)
    render_error(panel, "temporary failure")
    assert "unavailable" in panel["context"].text
    process_section.update_process_section(panel, data)
    assert panel["context"].text == process_section.WAITING
    assert panel["cpu_empty"].text == "Waiting for data"


def test_an_age_change_does_not_resend_the_charts(panel, monkeypatch):
    data = _payload(ranks=(0,))
    process_section.update_process_section(panel, data)
    update = Mock()
    monkeypatch.setattr(panel["cpu_chart"], "update", update)
    older = replace(data.ranks[0], age_s=10)
    process_section.update_process_section(
        panel, replace(data, ranks=(older,))
    )
    update.assert_not_called()
    # A new sample on the same rank must refresh the existing chart.
    latest = TrainerSample(105, 0, 0, None, None)
    rank = replace(older, samples=older.samples + (latest,))
    process_section.update_process_section(panel, replace(data, ranks=(rank,)))
    assert panel["cpu_chart"].options["series"][0]["data"][-1] == [0, 0]


# --- the rank details ----------------------------------------------------
def test_one_rank_hides_the_rank_details(panel):
    process_section.update_process_section(panel, _payload(ranks=(0,)))
    assert not panel["rows"].visible


def test_no_rank_yet_hides_the_rank_details(panel):
    process_section.update_process_section(panel, ProcessDashboardPayload())
    assert not panel["rows"].visible


def test_many_ranks_name_the_rank_details(panel):
    process_section.update_process_section(panel, _payload(ranks=(0, 1)))
    assert panel["rows"].visible
    assert panel["rows_title"].text == "Rank details (2)"


def test_the_rows_use_the_cards_own_words(panel):
    process_section.update_process_section(panel, _payload(ranks=(0, 1)))
    html = panel["rows_html"].content
    assert "<th>avg CPU</th>" in html
    assert "<th>peak RAM</th>" in html
    assert "cpu cap" not in html
    assert "<th>rss</th>" not in html
    # Written the way the tile writes it.
    assert "25.0%" in html


def test_every_rank_is_a_row_with_its_identity_and_its_memory(panel):
    process_section.update_process_section(panel, _payload(ranks=(0, 1)))
    html = panel["rows_html"].content
    assert "R0" in html and "R1" in html
    assert "G0" in html and "N0" in html
    assert html.index("peak CUDA allocated") < html.index("peak CUDA reserved")


def test_rank_details_use_cuda_peaks_even_when_the_median_differs():
    rank = replace(
        _rank(0, allocated=22 * GIB, reserved=30 * GIB),
        gpu_reserved_p50_bytes=5 * GIB,
    )
    html = process_section.rows_html((rank,))
    assert html.index("22.0 / 40.0 GiB") < html.index("30.0 / 40.0 GiB")


def test_a_stale_rank_is_dimmed_and_kept(panel):
    """Dropping it hides the one fact worth having when a job stalls."""
    payload = _payload()
    payload = ProcessDashboardPayload(
        **{
            **payload.__dict__,
            "ranks": (
                _rank(0),
                _rank(1, freshness="stale", age_s=900.0),
            ),
        }
    )
    process_section.update_process_section(panel, payload)
    html = panel["rows_html"].content
    assert 'class="tml-stale"' in html
    assert "R1" in html
    assert "15 min" in html


def _facts(panel: dict) -> str:
    """The caption above the rank table, or "" when there is none."""
    match = re.match(
        r'<div class="cmeta"[^>]*>(.*?)</div><table',
        panel["rows_html"].content,
    )
    return html.unescape(match.group(1)) if match else ""


def test_the_facts_state_coverage_without_classifying_it(panel):
    process_section.update_process_section(
        panel, _payload(ranks=(0, 1), stale=1, imbalance=22.0)
    )
    facts = _facts(panel)
    assert panel["rows_title"].text == "Rank details (2)"
    assert facts.endswith("1 stale, excluded · reserved imbalance 22%")
    for verdict in ("bad", "high", "warning", "critical", "unhealthy"):
        assert verdict not in facts.lower()


def test_the_rank_details_header_holds_only_its_title_and_hint(panel):
    """Facts appended to it wrapped the header onto a second line.

    The chevron then sat between the two lines, so they are a caption
    above the rank table instead.
    """
    process_section.update_process_section(
        panel, _payload(ranks=(0, 1, 2, 3), stale=1, unknown=1, imbalance=16)
    )
    assert _facts(panel).endswith(
        "1 stale, excluded · 1 without a clock · reserved imbalance 16%"
    )


def test_rank_details_name_the_recent_window(panel):
    process_section.update_process_section(panel, _payload())
    assert _facts(panel) == "60s averages and peaks"


def test_the_facts_say_when_no_rank_is_reporting(panel):
    """Every rank stale: nothing was excluded, so the facts must not say so.

    With no live rank the aggregates are the last numbers every rank sent,
    and "excluded" would tell the reader they were computed without them.
    """
    process_section.update_process_section(
        panel, _payload(ranks=(0, 1), stale=2)
    )
    facts = _facts(panel)
    assert facts.endswith("none reporting")
    assert "excluded" not in facts


def test_a_rank_without_a_clock_is_named_in_the_facts(panel):
    process_section.update_process_section(
        panel, _payload(ranks=(0, 1), unknown=1)
    )
    assert "1 without a clock" in _facts(panel)


def test_a_small_spread_is_not_rounded_away_to_zero(panel):
    """0.4% is a real reading; printing "0%" would say balanced."""
    process_section.update_process_section(panel, _payload(imbalance=0.4))
    assert "reserved imbalance <1%" in _facts(panel)


# --- the auto-open trigger ----------------------------------------------
def test_rank_details_auto_open_only_on_a_new_imbalance(panel):
    open_rows = panel["rows"].client.run_javascript
    for over in (False, True, True):
        process_section.update_process_section(panel, _payload(rows_open=over))
    open_rows.assert_called_once_with(
        "window.traceMLNavigation.trainerRanks = true"
    )
    process_section.update_process_section(panel, _payload(rows_open=False))
    process_section.update_process_section(panel, _payload(rows_open=True))
    assert open_rows.call_count == 2


def test_rank_details_toggle_locally_and_keep_an_accessible_label(panel):
    rows = panel["rows"]
    assert rows.tag == "q-expansion-item"
    assert "expand-icon-toggle" not in rows.props
    assert "trainerRanks" in rows.props[":model-value"]
    process_section.update_process_section(panel, _payload())
    assert rows.props["label"] == "Rank details (2)"


def test_the_card_never_decides_the_threshold_itself(panel):
    """The view holds no number it compares an imbalance against.

    A severity call in the view is the one thing this layer may not do, so
    a large spread with the engine silent must leave the rows shut.
    """
    process_section.update_process_section(
        panel, _payload(imbalance=99.0, rows_open=False)
    )
    panel["rows"].client.run_javascript.assert_not_called()


# --- the whole path ------------------------------------------------------
def test_the_card_renders_the_same_from_a_real_database(panel, tmp_path):
    """Database to screen, through the real compute layer.

    The unit tests above hand the card a constructed payload; this one
    proves the layer that builds it agrees, so a boundary change cannot
    pass both halves while breaking the join between them.

    The numbers assert the two deliberate meaning changes. The row holds
    6 GiB allocated inside 7 GiB reserved, and those are now two tiles
    reading 6.0 and 7.0 rather than one tile reading 6.0. CPU is 200% of a
    process on an 8-core host, which is 25% of the host's capacity, and the
    tile shows the capacity share rather than the raw number.
    """
    import sqlite3

    from traceml_ai.aggregator.sqlite_writers.process import init_schema

    path = tmp_path / "telemetry.db"
    conn = sqlite3.connect(path)
    init_schema(conn)
    for seq in (1, 2):
        conn.execute(
            "INSERT INTO process_samples (observed_timestamp_unix_ns, rank, global_rank, "
            "seq, timestamp_unix_ns, cpu_percent, cpu_logical_core_count, "
            "ram_used_bytes, ram_total_bytes, gpu_available, "
            "gpu_mem_used_bytes, gpu_mem_reserved_bytes, "
            "gpu_mem_total_bytes) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                int((1_700_000_000 + seq) * 1e9),
                0,
                0,
                seq,
                round((1_700_000_000.0 + seq) * 1_000_000_000),
                200.0,
                8,
                4.0 * GIB,
                16.0 * GIB,
                1,
                6.0 * GIB,
                7.0 * GIB,
                16.0 * GIB,
            ),
        )
    conn.commit()
    conn.close()

    payload = ProcessDashboardComputer(db_path=str(path)).compute()
    process_section.update_process_section(panel, payload)

    assert "25.0" in panel["tiles"]["cpu"].content
    assert "4.0" in panel["tiles"]["rss"].content
    assert "7.0" in panel["tiles"]["reserved"].content
    assert "6.0" in panel["tiles"]["alloc"].content
    assert "R0" in panel["rows_html"].content
    assert panel["context"].text == "Rank 0 · Trainer process only"
    assert "Peak" in panel["tiles"]["rss"].content


def test_every_class_the_card_emits_has_a_rule_behind_it():
    """The stale marker shipped once with no CSS rule to render it.

    The row carried `class="tml-stale"`, the stylesheet defined nothing for
    it, and a dead rank drew identically to a live one. Nothing in the
    markup or the payload could catch that, so the check is here: any class
    this module puts on screen must exist in the stylesheet.
    """
    from traceml_ai.aggregator.display_drivers.nicegui_sections import theme

    css = theme.head_html()
    ranks = (_rank(0), _rank(1, freshness="stale", age_s=900.0))
    html = process_section.rows_html(ranks, facts="1 stale, excluded")

    emitted = set(re.findall(r'class="([^"]+)"', html))
    for group in emitted:
        for name in group.split():
            assert f".{name}" in css, f"{name} has no CSS rule"


def test_the_allocated_tile_survives_a_teardown_step(panel):
    """The latest committed step may lack CUDA after teardown."""
    from traceml_ai.renderers.process.dashboard_models import (
        ProcessHistoryEntry,
    )

    payload = ProcessDashboardPayload(
        history=(
            ProcessHistoryEntry(
                seq=1,
                ts=1_700_000_001.0,
                cpu_percent_max=10.0,
                ram_used_bytes_max=1.0 * GIB,
                ram_total_bytes=64.0 * GIB,
                gpu=None,
            ),
        ),
        ranks=(_rank(0), _rank(1)),
        coverage=RankCoverage(total=2, live=2),
        gpu=None,
        metrics=TrainerMetrics(
            gpu_allocated_peak_bytes=4 * GIB, gpu_reserved_peak_bytes=6 * GIB
        ),
    )
    process_section.update_process_section(panel, payload)
    assert "4.0" in panel["tiles"]["alloc"].content
