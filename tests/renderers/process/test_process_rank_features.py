# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Per-rank facts, rollups, coverage and recent trainer samples.

The payload only: nothing here imports NiceGUI, so a failure points at the
computation rather than at a card.
"""

from __future__ import annotations

import pytest

from tests.renderers.process.conftest import GB
from traceml_ai.renderers.process.dashboard_compute import (
    ProcessDashboardComputer,
    _rank_metrics,
    _trainer_metrics,
)
from traceml_ai.renderers.process.dashboard_models import (
    ProcessDashboardPayload,
    RankSnapshot,
    TrainerMetrics,
    TrainerSample,
)


def payload(db, **kw):
    return ProcessDashboardComputer(db_path=db.path, **kw).compute()


def _run(
    db,
    *,
    ranks=4,
    samples=120,
    cadence_s=2.0,
    cores=8,
    hot_rank=None,
    dies=None,
):
    """A multi-rank run. ``hot_rank`` burns CPU; ``dies`` stops early."""
    for seq in range(1, samples + 1):
        for rank in range(ranks):
            if dies is not None and rank == dies[0] and seq > dies[1]:
                continue
            db.insert(
                observed_timestamp_unix_ns=int(
                    (1_700_000_000 + seq * cadence_s) * 1e9
                ),
                rank=rank,
                global_rank=rank,
                node_rank=0,
                seq=seq,
                timestamp_unix_ns=round(
                    (1_700_000_000.0 + seq * cadence_s) * 1_000_000_000
                ),
                cpu_percent=(700.0 if rank == hot_rank else 200.0),
                cpu_logical_core_count=cores,
                ram_used_bytes=(2.0 + rank * 0.5) * GB,
                ram_total_bytes=64.0 * GB,
                gpu_available=1,
                gpu_device_index=rank,
                gpu_mem_used_bytes=(4.0 + rank) * GB,
                gpu_mem_reserved_bytes=(6.0 + rank * 2) * GB,
                gpu_mem_total_bytes=40.0 * GB,
            )


def test_rank_metrics_keep_independent_peaks_through_teardown():
    samples = [
        TrainerSample(1, 10, 8, 12, 14),
        TrainerSample(2, 50, 6, 9, 18),
        TrainerSample(3, 0, 1, None, None),
    ]
    assert _rank_metrics(samples) == TrainerMetrics(
        cpu_avg_percent=20.0,
        ram_peak_bytes=8,
        gpu_allocated_peak_bytes=12,
        gpu_reserved_peak_bytes=18,
    )


def test_trainer_metrics_weight_ranks_equally_and_take_each_peak():
    ranks = [
        TrainerMetrics(10, 8, 12, 14),
        TrainerMetrics(20, 6, 9, 18),
        TrainerMetrics(),
    ]
    assert _trainer_metrics(ranks) == TrainerMetrics(15, 8, 12, 18)


def test_missing_readings_stay_distinct_from_zero_on_cpu_only_runs():
    zero = TrainerSample(1, 0, 0, None, None)
    missing = TrainerSample(2, None, None, None, None)
    assert _rank_metrics([zero, missing]) == TrainerMetrics(
        cpu_avg_percent=0, ram_peak_bytes=0
    )
    assert _rank_metrics([missing]) == TrainerMetrics()
    assert _trainer_metrics([]) == TrainerMetrics()


# --- per-rank history ----------------------------------------------------
def test_every_rank_appears_with_its_own_facts(process_db):
    _run(process_db, ranks=4, samples=30)
    out = payload(process_db, sampler_interval_s=2.0)
    assert [r.global_rank for r in out.ranks] == [0, 1, 2, 3]
    assert all(r.metrics.cpu_avg_percent is not None for r in out.ranks)


def test_cpu_is_normalized_against_the_core_count(process_db):
    """psutil sums CPU over cores, so a healthy 8-core rank reads 200%.

    Divided by its cores that is 25% of the host, which is bounded and
    comparable between ranks on different machines.
    """
    _run(process_db, ranks=1, samples=30, cores=8)
    rank = payload(process_db, sampler_interval_s=2.0).ranks[0]
    assert rank.metrics.cpu_avg_percent == pytest.approx(25.0)


def test_a_rank_that_stopped_is_kept_and_marked_stale(process_db):
    """Dropping it would forget the dead rank exactly when it matters."""
    _run(process_db, ranks=4, samples=200, dies=(3, 20))
    out = payload(process_db, sampler_interval_s=2.0)
    assert [r.global_rank for r in out.ranks] == [0, 1, 2, 3]
    dead = next(r for r in out.ranks if r.global_rank == 3)
    assert dead.freshness == "stale"
    assert dead.age_s is not None and dead.age_s > 0
    assert all(r.freshness == "fresh" for r in out.ranks if r.global_rank != 3)


def test_an_unknown_age_is_counted_apart_from_live_and_stale(process_db):
    """The three states stay three; none of them absorbs another.

    `FreshnessPolicy.state_of` answers fresh / stale / unknown, and an
    unknown age means a rank sent data with no usable observation clock. Our
    own writer cannot produce that (`observed_timestamp_unix_ns` is `INTEGER NOT NULL`),
    so this is a guard rather than a live path, and it is asserted here
    rather than through the database for exactly that reason.

    The rank still counts toward the aggregate: a clock problem is not
    evidence that a rank stopped working. It is counted in its own bucket
    so that "live" never quietly means "not proven dead".
    """
    computer = ProcessDashboardComputer(
        db_path=process_db.path, sampler_interval_s=2.0
    )
    ranks = (
        RankSnapshot(global_rank=0, freshness="fresh", age_s=1.0),
        RankSnapshot(global_rank=1, freshness="stale", age_s=900.0),
        RankSnapshot(global_rank=2, freshness="unknown", age_s=None),
    )

    coverage = computer._build_payload(ranks).coverage
    assert (coverage.total, coverage.live, coverage.stale) == (3, 1, 1)
    assert coverage.unknown == 1
    assert coverage.live + coverage.stale + coverage.unknown == coverage.total


def test_live_ranks_excludes_only_stale_ranks():
    out = ProcessDashboardPayload(
        ranks=(
            RankSnapshot(global_rank=0, freshness="fresh"),
            RankSnapshot(global_rank=1, freshness="stale"),
            RankSnapshot(global_rank=2, freshness="unknown"),
        )
    )

    assert [rank.global_rank for rank in out.live_ranks] == [0, 2]


def test_coverage_states_who_is_reporting(process_db):
    _run(process_db, ranks=4, samples=200, dies=(3, 20))
    coverage = payload(process_db, sampler_interval_s=2.0).coverage
    assert (coverage.total, coverage.live, coverage.stale) == (4, 3, 1)
    assert coverage.unknown == 0
    assert coverage.excluding_stale is True


def test_a_healthy_run_is_not_marked_as_excluding_anything(process_db):
    _run(process_db, ranks=4, samples=30)
    assert (
        payload(process_db, sampler_interval_s=2.0).coverage.excluding_stale
        is False
    )


# --- rollups -------------------------------------------------------------
def test_cards_average_cpu_and_take_independent_memory_peaks(process_db):
    _run(process_db, ranks=4, samples=30, hot_rank=2)
    out = payload(process_db, sampler_interval_s=2.0)
    assert out.metrics == TrainerMetrics(40.625, 3.5 * GB, 7 * GB, 12 * GB)
    assert out.cpu_highlight_rank == 2
    assert out.ram_highlight_rank == 3


def test_reserved_imbalance_is_a_spread_across_ranks(process_db):
    _run(process_db, ranks=4, samples=30)
    out = payload(process_db, sampler_interval_s=2.0)
    # reserved runs 6, 8, 10, 12 GB -> (12-6)/12
    assert out.reserved_imbalance_percent == pytest.approx(50.0)


def test_a_single_rank_has_no_imbalance_to_report(process_db):
    _run(process_db, ranks=1, samples=30)
    assert (
        payload(process_db, sampler_interval_s=2.0).reserved_imbalance_percent
        is None
    )


def test_aggregates_describe_the_live_ranks(process_db):
    """A dead rank keeps its row but does not drag a headline."""
    _run(process_db, ranks=4, samples=200, hot_rank=3, dies=(3, 20))
    out = payload(process_db, sampler_interval_s=2.0)
    assert out.metrics.cpu_avg_percent == 25.0
    assert out.metrics.ram_peak_bytes == 3 * GB
    assert out.cpu_highlight_rank != 3
    assert any(r.global_rank == 3 for r in out.ranks)


def test_timelines_use_the_same_recent_samples_as_the_cards(process_db):
    _run(process_db, ranks=4, samples=120)
    out = payload(process_db)
    for rank in out.ranks:
        assert len(rank.samples) == 31
        assert rank.samples[-1].timestamp - rank.samples[0].timestamp == 60
        assert rank.samples[-1] == TrainerSample(
            1_700_000_240,
            25,
            (2 + 0.5 * rank.global_rank) * GB,
            (4 + rank.global_rank) * GB,
            (6 + 2 * rank.global_rank) * GB,
        )
        assert rank.metrics == _rank_metrics(rank.samples)


# --- the older payload keeps working -------------------------------------
def test_the_fields_the_card_already_reads_are_unchanged(process_db):
    """PR 4 changes the card; this PR must not."""
    _run(process_db, ranks=2, samples=30)
    out = payload(process_db, sampler_interval_s=2.0)
    assert out.has_data is True
    assert out.window_len > 0
    assert out.gpu_available is True
    assert out.chart is not None and out.chart.ram_percent.values


# --- the rows auto-open trigger -----------------------------------------
def test_the_trigger_stays_armed_off_until_every_rank_has_allocated(
    process_db,
):
    """Ranks reach their first CUDA allocation seconds to minutes apart.

    An unarmed trigger reads that ordinary ramp as total imbalance, so the
    rows would fly open on the first ticks of a healthy run.
    """
    computer = ProcessDashboardComputer(
        db_path=process_db.path, sampler_interval_s=2.0
    )
    ramping = (
        RankSnapshot(global_rank=0, gpu_reserved_p50_bytes=8.0 * GB),
        RankSnapshot(global_rank=1, gpu_reserved_p50_bytes=None),
    )
    assert computer._rows_trigger(ramping, 99.0) is False


def test_the_trigger_fires_once_a_held_spread_is_large(process_db):
    computer = ProcessDashboardComputer(
        db_path=process_db.path, sampler_interval_s=2.0
    )
    held = (
        RankSnapshot(global_rank=0, gpu_reserved_p50_bytes=8.0 * GB),
        RankSnapshot(global_rank=1, gpu_reserved_p50_bytes=4.0 * GB),
    )
    assert computer._rows_trigger(held, 50.0) is True
    assert computer._rows_trigger(held, 1.0) is False
    assert computer._rows_trigger(held, None) is False


def test_a_spread_run_ships_the_trigger_on(process_db):
    """End to end. The shared fixture is deliberately uneven.

    Its ranks reserve 6, 8, 10 and 12 GB, a 50% spread, which is the case
    the rows exist to answer.
    """
    _run(process_db, ranks=4, samples=30)
    out = payload(process_db, sampler_interval_s=2.0)
    assert out.reserved_imbalance_percent == pytest.approx(50.0)
    assert out.rows_open is True


def test_an_even_run_leaves_the_rows_shut(process_db):
    """Every rank holding the same reserved bytes has nothing to show."""
    for seq in range(1, 31):
        for rank in range(4):
            process_db.insert(
                observed_timestamp_unix_ns=int(
                    (1_700_000_000 + seq * 2) * 1e9
                ),
                rank=rank,
                global_rank=rank,
                node_rank=0,
                seq=seq,
                timestamp_unix_ns=round(
                    (1_700_000_000.0 + seq * 2) * 1_000_000_000
                ),
                cpu_percent=200.0,
                cpu_logical_core_count=8,
                ram_used_bytes=2.0 * GB,
                ram_total_bytes=64.0 * GB,
                gpu_available=1,
                gpu_device_index=rank,
                gpu_mem_used_bytes=4.0 * GB,
                gpu_mem_reserved_bytes=6.0 * GB,
                gpu_mem_total_bytes=40.0 * GB,
            )

    out = payload(process_db, sampler_interval_s=2.0)
    assert out.reserved_imbalance_percent == pytest.approx(0.0)
    assert out.rows_open is False


# --- the one rule the section follows (review of #417) -------------------
def test_the_recent_window_is_a_duration_not_a_sample_count(process_db):
    """A hundred samples is a different span at every sampling rate.

    At a 2 s cadence it is over three minutes; at 0.5 s it is under one.
    A card that says "recent 60s" has to mean 60 seconds on both, or two
    runs cannot be compared and the label is not true of either.
    """
    from traceml_ai.renderers.shared.run_series import RECENT_WINDOW_S

    # 200 samples at 0.5 s: 100 s of history, of which 60 s is in window.
    for seq in range(1, 201):
        process_db.insert(
            observed_timestamp_unix_ns=int((1_700_000_000 + seq * 0.5) * 1e9),
            rank=0,
            global_rank=0,
            node_rank=0,
            seq=seq,
            timestamp_unix_ns=round(
                (1_700_000_000.0 + seq * 0.5) * 1_000_000_000
            ),
            cpu_percent=200.0,
            cpu_logical_core_count=8,
            ram_used_bytes=2.0 * GB,
            ram_total_bytes=64.0 * GB,
        )

    computer = ProcessDashboardComputer(
        db_path=process_db.path, sampler_interval_s=0.5
    )
    with computer._db.connect() as conn:
        newest = computer._db.newest_timestamp_unix_ns(conn)
        rows = computer._db.fetch_recent_rank_window(
            conn,
            window_s=RECENT_WINDOW_S,
            newest_timestamp_unix_ns=newest,
        )
    stamps = [r["timestamp_unix_ns"] for r in rows]
    span = (max(stamps) - min(stamps)) / 1_000_000_000
    assert span <= RECENT_WINDOW_S
    # A sample-count window would have taken all 200 rows, i.e. 100 s.
    assert len(rows) < 200
    assert span > RECENT_WINDOW_S / 2


def test_recent_ram_peak_excludes_old_samples_and_survives_teardown(
    process_db,
):
    for seq in range(1, 41):
        used = {1: 20.0, 25: 8.0, 40: 0.0}.get(seq, 3.0) * GB
        process_db.insert(
            observed_timestamp_unix_ns=int((1_700_000_000 + seq * 2) * 1e9),
            rank=0,
            global_rank=0,
            node_rank=0,
            seq=seq,
            timestamp_unix_ns=round(
                (1_700_000_000.0 + seq * 2) * 1_000_000_000
            ),
            cpu_percent=200.0,
            cpu_logical_core_count=8,
            ram_used_bytes=used,
            ram_total_bytes=64.0 * GB,
        )

    out = payload(process_db, sampler_interval_s=2.0)
    assert out.metrics.ram_peak_bytes == 8.0 * GB
    assert out.ranks[0].metrics.ram_peak_bytes == out.metrics.ram_peak_bytes


def test_cuda_peaks_can_come_from_different_ranks_and_samples(process_db):
    for seq in range(1, 21):
        for rank, reserved, alloc in (
            (0, 26.0, 24.0 if seq == 10 else 1.0),
            (1, 30.0 if seq == 15 else 2.0, 1.0),
        ):
            process_db.insert(
                observed_timestamp_unix_ns=int(
                    (1_700_000_000 + seq * 2) * 1e9
                ),
                rank=rank,
                global_rank=rank,
                node_rank=0,
                seq=seq,
                timestamp_unix_ns=round(
                    (1_700_000_000.0 + seq * 2) * 1_000_000_000
                ),
                cpu_percent=200.0,
                cpu_logical_core_count=8,
                ram_used_bytes=2.0 * GB,
                ram_total_bytes=64.0 * GB,
                gpu_available=1,
                gpu_device_index=rank,
                gpu_mem_used_bytes=alloc * GB,
                gpu_mem_reserved_bytes=reserved * GB,
                gpu_mem_total_bytes=40.0 * GB,
            )

    out = payload(process_db, sampler_interval_s=2.0)
    assert out.metrics.gpu_reserved_peak_bytes == 30 * GB
    assert out.metrics.gpu_allocated_peak_bytes == 24 * GB
    assert out.ranks[1].metrics.gpu_reserved_peak_bytes == 30 * GB
    assert out.ranks[1].gpu_reserved_p50_bytes == 2 * GB
