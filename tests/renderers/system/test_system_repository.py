# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""System sample reads and retained CPU history."""

from __future__ import annotations

import sqlite3

import pytest

from traceml_ai.renderers.shared.run_series import (
    DEFAULT_RUN_SERIES_POLICY,
    plan_run_series,
)
from traceml_ai.renderers.system.repository import SystemRepository


def _repo(path: str) -> SystemRepository:
    return SystemRepository(db_path=path)


def _cpu_run(repo, conn, hostname=None):
    """Plan and read one whole-run CPU series, as the computer does."""
    stats = repo.cpu_run_stats(conn, hostname=hostname)
    if stats is None:
        return None, []
    plan = plan_run_series(
        span_s=stats.span_s,
        sample_count=stats.sample_count,
        policy=DEFAULT_RUN_SERIES_POLICY,
    )
    if plan is None:
        return stats, []
    return stats, repo.fetch_cpu_run(conn, plan, hostname=hostname)


# --- the window ladder ---------------------------------------------------
def test_the_shared_ladder_is_the_ladder_system_had():
    """The five rungs that used to live in `common.choose_window_s`.

    Kept verbatim through the move, because this is the assertion that
    makes the consolidation a consolidation: if the shared policy chose
    different windows, every whole-run chart would change span and the
    label a card prints would change with it.
    """
    from traceml_ai.renderers.shared.run_series import (
        DEFAULT_RUN_SERIES_POLICY as policy,
    )

    assert policy.window_for(4 * 60) == 30.0  # the floor
    assert policy.window_for(23 * 60) == 30.0
    assert policy.window_for(96 * 60) == 120.0
    assert policy.window_for(178 * 60) == 300.0
    assert policy.window_for(48 * 3600) == 300.0  # the cap


def test_a_short_run_is_kept_off_the_expensive_query_by_the_mode(system_db):
    """The gate moved UP, out of the read and into the decision.

    The repository used to take `min_span_s` and return an empty result,
    which meant a short run still paid for two queries to be told no. The
    computer now asks `mode_for` first and only reads when the answer is
    `retained`, so the read is not reached at all.
    """
    path = system_db(ticks=10, cadence_s=2.0)  # 18 s span
    repo = _repo(path)
    with repo.connect() as conn:
        stats = repo.cpu_run_stats(conn)
    assert stats is not None
    assert stats.span_s == pytest.approx(18.0)
    assert DEFAULT_RUN_SERIES_POLICY.mode_for(stats.span_s, 60.0) == "recent"


def test_the_hysteresis_factor_now_has_one_owner(system_db):
    """The repository compares; the hysteresis lives above it.

    Corrected after reading the code rather than the issue summary. The
    1.2x factor that stops a chart flipping between views every tick
    already exists, as `_RUN_VIEW_FACTOR` in `dashboard_compute.py`, and is
    multiplied in before `min_span_s` arrives here. So the repository's own
    test is a bare comparison and that is correct.

    What 5b changes is ownership, not behaviour: `_RUN_VIEW_FACTOR` is a
    local copy of `RunSeriesPolicy.retained_factor`, which is the same
    1.2, and the decision moves to `policy.mode_for` in the compute layer
    where the rest of the planning now lives.
    """
    path = system_db(ticks=40, cadence_s=2.0)  # 78 s span
    repo = _repo(path)
    with repo.connect() as conn:
        stats = repo.cpu_run_stats(conn)
    assert stats is not None
    mode = DEFAULT_RUN_SERIES_POLICY.mode_for
    # 78 s of run against a 60 s window is 1.3x, past the 1.2x factor.
    assert mode(stats.span_s, 60.0) == "retained"
    assert mode(stats.span_s, 70.0) == "recent"


def test_fewer_than_two_samples_cannot_be_planned(system_db):
    path = system_db(ticks=1)
    repo = _repo(path)
    with repo.connect() as conn:
        _stats, rows = _cpu_run(repo, conn)
    assert rows == []


# --- the point budget ----------------------------------------------------
def test_the_whole_run_series_respects_the_120_point_cap(system_db):
    path = system_db(ticks=600, cadence_s=2.0)
    repo = _repo(path)
    with repo.connect() as conn:
        _stats, rows = _cpu_run(repo, conn)
    assert 2 < len(rows) <= 120


def test_eligible_points_under_the_cap_all_survive(system_db):
    """The stride is planned over the points that will be EMITTED.

    A 30 s window at a 2 s cadence excludes the first 14 samples, whose
    rolling window is incomplete. The remaining 116 fit under the cap, so
    none of them should be decimated away.
    """
    path = system_db(ticks=130, cadence_s=2.0)
    repo = _repo(path)
    with repo.connect() as conn:
        _stats, rows = _cpu_run(repo, conn)
    assert len(rows) == 116


def test_the_window_and_span_come_from_the_plan_and_the_stats(system_db):
    """Both used to be assembled inside the read; they are inputs now."""
    path = system_db(ticks=600, cadence_s=2.0)
    repo = _repo(path)
    with repo.connect() as conn:
        stats = repo.cpu_run_stats(conn)
    assert stats is not None
    plan = plan_run_series(
        span_s=stats.span_s,
        sample_count=stats.sample_count,
        policy=DEFAULT_RUN_SERIES_POLICY,
    )
    assert plan is not None
    assert plan.window_s == 30.0
    assert stats.span_s == pytest.approx(2.0 * 599)


# --- the rolling frame, which 5b changes ---------------------------------
def test_the_frame_measures_seconds_so_a_gap_does_not_widen_it(system_db):
    """The behaviour change this PR exists to make, asserted directly.

    A ROWS frame reaches a fixed number of ROWS back regardless of how much
    wall clock they span. Across a 60 s hole in a 2 s run it averaged in
    pre-gap values a 30 s window should never have seen, so the chart's own
    label stopped being true exactly when someone was reading it to find
    out what happened.

    `RunSeriesPlan.frame_clause` emits `RANGE BETWEEN window_s PRECEDING`
    on SQLite 3.28 and later, which counts seconds. The first sample after
    the gap now averages only what is genuinely within 30 s of it, which is
    itself.

    This test was written in the previous commit asserting the OPPOSITE,
    against untouched code, so the inversion here is the record of the
    change rather than a claim about it.
    """
    path = system_db(
        ticks=200,
        cadence_s=2.0,
        cpu=lambda seq: 90.0 if seq < 100 else 10.0,
        gaps={100: 60.0},
    )
    repo = _repo(path)
    with repo.connect() as conn:
        _stats, rows = _cpu_run(repo, conn)

    first_after_gap = next(
        avg for ts, avg, _mx in rows if ts >= 1000.0 + 260.0
    )
    assert first_after_gap == pytest.approx(10.0, abs=0.5)


# --- node scope ----------------------------------------------------------
def test_history_is_scoped_to_one_host(system_db):
    """System telemetry is per machine; a two-host window is not pooled."""
    path = system_db(
        ticks=200,
        cadence_s=2.0,
        cpu=lambda seq: 10.0,
        hostnames=("node-a", "node-b"),
    )
    repo = _repo(path)
    with repo.connect() as conn:
        _stats, rows = _cpu_run(repo, conn, hostname="node-a")
    assert rows
    assert max(r[2] for r in rows) == pytest.approx(10.0)


def test_the_newest_sample_carries_the_run_identity(system_db):
    path = system_db(ticks=5)
    repo = _repo(path)
    with repo.connect() as conn:
        row = repo.fetch_latest_system_sample(conn)
    assert row is not None
    assert row["hostname"] == "box"
    assert row["cpu_percent"] == 10.0


def test_the_recent_window_returns_at_most_what_was_asked_for(system_db):
    path = system_db(ticks=50)
    repo = _repo(path)
    with repo.connect() as conn:
        rows = repo.fetch_recent_system_samples(conn, 10)
    assert len(rows) == 10


class _FailingConnection:
    def execute(self, *_args, **_kwargs):
        raise sqlite3.OperationalError("query failed")


def test_the_old_sqlite_path_runs_and_falls_back(system_db, monkeypatch):
    """The degraded path is exercised, not just reasoned about.

    Below SQLite 3.25 the rolled read needs a window function it does not
    have, so the whole-run view is unavailable and the recent window
    stands in. On a modern engine that branch would never execute, so the
    capability flag is patched where the repository reads it.

    This replaces a pair of tests that asserted on the module's SOURCE
    TEXT. Those passed if a swallow came back as `except
    sqlite3.OperationalError`, and would have failed on any unrelated
    handler added later: a lint rule wearing a test's clothes. The
    behaviour is pinned by the raising tests above instead.
    """
    import traceml_ai.renderers.system.repository as repo_module

    path = system_db(ticks=40, cadence_s=2.0)
    repo = _repo(path)
    plan = plan_run_series(span_s=600.0, sample_count=300)
    assert plan is not None

    monkeypatch.setattr(repo_module, "HAS_WINDOW_FUNCTIONS", False)
    with repo.connect() as conn:
        # A real connection, so this is the capability check returning
        # early rather than an error being swallowed.
        assert repo.fetch_cpu_run(conn, plan=plan) == []


def test_an_old_engine_shows_the_recent_view_not_a_dead_card(
    tmp_path, monkeypatch
):
    """And the payload flips to the view it can actually draw.

    The early return is only correct because something consumes it. If
    the flip to "recent" were removed the card would show an empty
    whole-run chart, which is the outcome the capability check exists to
    avoid, and no test would have noticed.
    """
    import traceml_ai.renderers.system.repository as repo_module
    from tests.sqlite_fixtures import (
        init_summary_schema,
        insert_system_sample,
        sqlite_database,
    )
    from traceml_ai.renderers.system.dashboard_compute import (
        SystemDashboardComputer,
    )

    db = tmp_path / "old-engine.db"
    with sqlite_database(db, init_summary_schema) as conn:
        for seq in range(400):
            insert_system_sample(
                conn,
                row_id=seq + 1,
                rank=0,
                ts=1000.0 + 30.0 * seq,
                gpu_available=False,
                gpu_count=0,
                seq=seq,
                cpu_percent=42.0,
            )
        conn.commit()

    monkeypatch.setattr(repo_module, "HAS_WINDOW_FUNCTIONS", False)
    out = SystemDashboardComputer(str(db)).compute(window_n=100)

    assert out.series.cpu_run_mode == "recent"
    assert not out.series.cpu_run.t
    # Not a dead card: the window view still carries the numbers.
    assert out.rollups.cpu is not None
    assert out.rollups.cpu.p50 == 42.0


# --- NULL sample timestamps (#418) ---------------------------------------
def test_a_null_timestamp_row_is_not_a_sample(system_db):
    """`timestamp_unix_ns` is nullable, and a row without a clock is not usable.

    Reproduced before it was fixed: with 30 such rows the CPU read raised
    `TypeError` out of `float(r[0])`. It is masked below a threshold, which
    is why nothing caught it. SQLite sorts NULLs first and the read already
    drops the first `preceding_rows` as an incomplete window, so the crash
    only appears once the NULL count exceeds that prefix, and the prefix
    itself moves with the cadence.

    `TypeError` is not `sqlite3.Error`, so it escaped the reader's own
    handler and reached `compute()`, where the whole-run chart silently
    vanished and the card fell back to the recent view with no reason
    given.
    """
    path = system_db(ticks=200, cadence_s=2.0, null_ts_before=30)
    repo = _repo(path)
    with repo.connect() as conn:
        stats = repo.cpu_run_stats(conn)
        assert stats is not None
        # The count must describe rows that can be placed on a clock, or
        # the cadence derived from it is wrong for every one of them.
        assert stats.sample_count == 170
        _stats, rows = _cpu_run(repo, conn)
    assert rows
    assert all(ts is not None for ts, _a, _m in rows)


def test_one_unclocked_row_does_not_erase_the_whole_run_chart(system_db):
    """The costly half of #418, and the half the issue did not describe.

    The issue reported a crash, which needs more unclocked rows than the
    read's dropped prefix. The common case is one, and it never crashed:
    Coercing an unavailable source timestamp to zero turned a missing
    clock into epoch 1970, so the recent window appeared to span 54 years,
    the run could never outgrow it, and the whole-run chart silently
    vanished with the card falling back to the recent view.

    Silent and wrong is worse than loud and wrong, and one row is far more
    likely than thirty.
    """
    from traceml_ai.renderers.system.dashboard_compute import (
        SystemDashboardComputer,
    )

    path = system_db(ticks=200, cadence_s=2.0)
    with sqlite3.connect(path) as conn:
        conn.execute(
            "UPDATE system_samples SET timestamp_unix_ns = NULL "
            "WHERE seq = (SELECT MAX(seq) FROM system_samples)"
        )
    out = SystemDashboardComputer(path).compute(window_n=100)

    assert out.series.cpu_run_mode == "retained"
    assert len(out.series.cpu_run.t) > 2
    # And no drawn timestamp is the empty string the 1970 value formatted to.
    assert all(x for x in out.series.x_time)


def test_run_stats_sql_errors_propagate(system_db):
    """A database error is not an empty result.

    Swallowing it returns `None`, which the compute layer reads as "this
    host has no whole-run history", so its one error boundary never runs
    and the card draws an empty chart for a machine that is fine. The
    Process repository had exactly this removed in `bde1ca6`; this is the
    same rule on the other block.
    """
    repo = _repo(system_db(ticks=5))

    with pytest.raises(sqlite3.Error):
        repo.cpu_run_stats(_FailingConnection())


def test_an_old_sqlite_is_a_capability_decision_not_a_caught_error(
    system_db,
):
    """The whole-run CPU read degrades by CHECKING, not by catching.

    Its window function needs SQLite >= 3.25. Expressing that as an
    `except sqlite3.Error` also swallows every real failure, which is the
    defect above. The check is explicit and the shared module already
    states one such fact as `HAS_RANGE_FRAME`.

    On an engine that HAS the feature, an error must propagate like any
    other; the degraded path is for engines that lack it.
    """
    from traceml_ai.renderers.shared.run_series import (
        HAS_WINDOW_FUNCTIONS,
    )

    assert HAS_WINDOW_FUNCTIONS == (sqlite3.sqlite_version_info >= (3, 25, 0))

    repo = _repo(system_db(ticks=5))
    plan = plan_run_series(span_s=600.0, sample_count=300)
    assert plan is not None
    if HAS_WINDOW_FUNCTIONS:
        with pytest.raises(sqlite3.Error):
            repo.fetch_cpu_run(_FailingConnection(), plan=plan)
