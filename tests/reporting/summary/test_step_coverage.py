# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Tests for summaries requested through a specific step."""

import sqlite3

import pytest

from tests.sqlite_fixtures import (
    insert_step_memory_sample,
    insert_step_time_sample,
    insert_system_sample,
    summary_database,
)
from traceml_ai.aggregator.export.wandb_exporter import _MAX_RUNS
from traceml_ai.measurements.window import (
    read_step_coverage,
    resolve_analysis_window,
)
from traceml_ai.reporting.final import build_summary_payload
from traceml_ai.sdk.protocol import get_step_summary_json_path


def _database(tmp_path, last_steps):
    """Record steps 1..N for each rank in ``last_steps``."""
    db_path = tmp_path / "telemetry.db"
    row_id = 0
    with summary_database(db_path) as conn:
        for rank, last_step in last_steps.items():
            for step in range(1, last_step + 1):
                row_id += 1
                common = dict(
                    row_id=row_id,
                    rank=rank,
                    step=step,
                    ts=1000.0 + step,
                    world_size=2,
                )
                insert_step_time_sample(conn, traced_step_time=10.0, **common)
                insert_step_memory_sample(
                    conn, alloc=100.0, reserved=200.0, **common
                )
    return str(db_path)


def _coverage(db_path, step, **kwargs):
    payload = build_summary_payload(db_path, through_step=step, **kwargs)
    return payload, payload["step_coverage"]


def test_covered_step_is_complete_and_leaves_later_steps_out(tmp_path):
    db_path = _database(tmp_path, {0: 12, 1: 12})

    payload, coverage = _coverage(db_path, 10, expected_world_size=2)

    assert coverage == {
        "requested_step": 10,
        "complete": True,
        "included_start_step": 2,
        "included_end_step": 10,
        "expected_ranks": 2,
        "ranks": [
            {"global_rank": 0, "covered": True, "last_step": 10},
            {"global_rank": 1, "covered": True, "last_step": 10},
        ],
    }
    assert payload["analysis_window"]["end_step"] == 10
    sections = payload["analysis_window"]["sections"]
    assert sections["step_time"]["samples"] == 18
    assert sections["step_memory"]["samples"] == 18


def test_lagging_rank_makes_coverage_incomplete(tmp_path):
    db_path = _database(tmp_path, {0: 12, 1: 7})

    _, coverage = _coverage(db_path, 10, expected_world_size=2)

    assert coverage["complete"] is False
    assert coverage["included_end_step"] == 7
    assert coverage["ranks"] == [
        {"global_rank": 0, "covered": True, "last_step": 10},
        {"global_rank": 1, "covered": False, "last_step": 7},
    ]


# ``traceml serve`` expects one rank unless it is told the rank counts.
@pytest.mark.parametrize("expected_world_size", [None, 1, 2])
def test_silent_rank_is_listed_as_missing(tmp_path, expected_world_size):
    db_path = _database(tmp_path, {0: 12})

    _, coverage = _coverage(
        db_path, 10, expected_world_size=expected_world_size
    )

    assert coverage["complete"] is False
    assert coverage["included_end_step"] is None
    assert coverage["expected_ranks"] == 2
    assert coverage["ranks"][1] == {
        "global_rank": 1,
        "covered": False,
        "last_step": None,
    }


def test_launched_rank_count_wins_over_recorded_world_size(tmp_path):
    db_path = _database(tmp_path, {0: 12, 1: 12})

    _, coverage = _coverage(db_path, 10, expected_world_size=3)

    assert coverage["complete"] is False
    assert [rank["covered"] for rank in coverage["ranks"]] == [
        True,
        True,
        False,
    ]


@pytest.mark.parametrize("launched", [None, 2])
@pytest.mark.parametrize(
    "recorded, expected", [(_MAX_RUNS, _MAX_RUNS), (_MAX_RUNS + 1, 2)]
)
def test_absurd_recorded_world_size_is_ignored(
    tmp_path, recorded, expected, launched
):
    """One corrupt sample must not turn into a long list of missing ranks."""
    db_path = _database(tmp_path, {0: 12, 1: 12})
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE step_time_samples SET world_size = ? WHERE id = 1",
            (recorded,),
        )

    _, coverage = _coverage(db_path, 10, expected_world_size=launched)

    assert coverage["expected_ranks"] == expected
    assert len(coverage["ranks"]) == expected


def test_step_not_reached_yet_is_incomplete(tmp_path):
    db_path = _database(tmp_path, {0: 5, 1: 5})

    _, coverage = _coverage(db_path, 10, expected_world_size=2)

    assert coverage["complete"] is False
    assert coverage["included_end_step"] == 5


def test_periodic_data_alone_reports_no_covered_rank(tmp_path):
    db_path = tmp_path / "telemetry.db"
    with summary_database(db_path) as conn:
        insert_system_sample(
            conn, row_id=1, rank=0, ts=1.0, gpu_available=False, gpu_count=0
        )

    _, coverage = _coverage(str(db_path), 10, expected_world_size=1)

    assert coverage["complete"] is False
    assert coverage["included_end_step"] is None
    assert coverage["ranks"] == [
        {"global_rank": 0, "covered": False, "last_step": None}
    ]


def test_default_summary_has_no_step_coverage(tmp_path):
    payload = build_summary_payload(_database(tmp_path, {0: 5, 1: 5}))

    assert "step_coverage" not in payload
    assert payload["analysis_window"]["end_step"] == 5


def _add_system_samples(db_path, times):
    with summary_database(db_path) as conn:
        for row_id, ts in enumerate(times, start=1):
            insert_system_sample(
                conn,
                row_id=row_id,
                rank=0,
                ts=ts,
                gpu_available=False,
                gpu_count=0,
            )


@pytest.mark.parametrize(
    "last_steps, step, system_samples, step_samples",
    [
        # Nothing was recorded up to step 0, so nothing is eligible.
        ({0: 12, 1: 12}, 0, 0, 0),
        # Rank 1 is silent: stop at rank 0's step 10.
        ({0: 12}, 10, 10, 10),
        # No rank went past step 20: keep every periodic sample.
        ({0: 12}, 20, 12, 12),
    ],
)
def test_no_shared_step_still_leaves_later_data_out(
    tmp_path, last_steps, step, system_samples, step_samples
):
    db_path = _database(tmp_path, last_steps)
    _add_system_samples(db_path, [1000.0 + i for i in range(1, 13)])

    payload, coverage = _coverage(db_path, step, expected_world_size=2)

    assert coverage["complete"] is False
    sections = payload["analysis_window"]["sections"]
    assert sections["system"]["samples"] == system_samples
    assert sections["step_time"]["samples"] == step_samples
    assert sections["step_memory"]["samples"] == step_samples


def test_later_steps_stay_out_without_periodic_data(tmp_path):
    """Rank 1 is silent and no System or Process sample was recorded."""
    db_path = _database(tmp_path, {0: 12})

    payload, _ = _coverage(db_path, 10, expected_world_size=2)

    window = payload["step_time"]["global"]["window"]
    assert window["steps_analyzed"] == 10
    sections = payload["analysis_window"]["sections"]
    assert sections["step_time"]["samples"] == 10


def test_step_observations_do_not_depend_on_periodic_times(tmp_path):
    """The readers use steps 1-10, so the observations count them too."""
    db_path = _database(tmp_path, {0: 10})
    _add_system_samples(db_path, [1001.0, 1005.0])

    payload, _ = _coverage(db_path, 10, expected_world_size=2)

    sections = payload["analysis_window"]["sections"]
    assert sections["step_time"]["samples"] == 10
    assert sections["step_memory"]["samples"] == 10


def test_card_names_the_step_artifact(tmp_path):
    db_path = _database(tmp_path, {0: 12, 1: 12})

    payload, _ = _coverage(db_path, 10, session_root=str(tmp_path))

    assert get_step_summary_json_path(tmp_path, 10).name in payload["text"]
    assert "final_summary.json" not in payload["text"]


@pytest.mark.parametrize("profile", ["run", "watch"])
@pytest.mark.parametrize(
    "last_steps, launched, last_included, covered",
    [
        # No rank has reached step 10 yet.
        ({0: 5, 1: 5}, 2, "last included step 5", "0/2 ranks"),
        # Rank 1 lags behind.
        ({0: 12, 1: 7}, 2, "last included step 7", "1/2 ranks"),
        # Rank 1 is silent.
        ({0: 12}, 2, "no step shared by all expected ranks", "1/2 ranks"),
        # Step 10 is included, but a launched rank sent nothing.
        ({0: 12, 1: 12}, 3, "last included step 10", "2/3 ranks"),
    ],
)
def test_card_says_when_coverage_is_incomplete(
    tmp_path, last_steps, launched, last_included, covered, profile
):
    db_path = _database(tmp_path, last_steps)

    payload, _ = _coverage(
        db_path, 10, expected_world_size=launched, profile=profile
    )

    assert (
        f"Incomplete coverage: step 10 requested · {last_included} · "
        f"step 10 covered by {covered}"
    ) in payload["text"]


def test_card_has_no_coverage_notice_when_nothing_is_missing(tmp_path):
    db_path = _database(tmp_path, {0: 12, 1: 12})

    complete, _ = _coverage(db_path, 10, expected_world_size=2)
    default = build_summary_payload(db_path)

    assert "Incomplete coverage" not in complete["text"]
    assert "Incomplete coverage" not in default["text"]


def test_periodic_data_stops_at_the_first_rank_to_finish_the_step(tmp_path):
    """Rank 1 is slower: its step 10 falls after rank 0's step 12."""
    db_path = tmp_path / "telemetry.db"
    with summary_database(db_path) as conn:
        for row_id, (rank, step) in enumerate(
            [(rank, step) for rank in (0, 1) for step in range(1, 13)], start=1
        ):
            insert_step_time_sample(
                conn,
                row_id=row_id,
                rank=rank,
                step=step,
                ts=1000.0 + step * (rank + 1),
                world_size=3,
                traced_step_time=10.0,
            )
    _add_system_samples(db_path, [1000.0 + i for i in range(1, 25)])

    payload, coverage = _coverage(str(db_path), 10, expected_world_size=3)

    assert coverage["included_end_step"] is None
    window = payload["analysis_window"]
    assert window["sections"]["system"]["samples"] == 10
    assert window["end_time_unix_ns"] == 1_010_000_000_000


def test_periodic_data_needs_step_times_to_be_bounded(tmp_path):
    db_path = _database(tmp_path, {})
    _add_system_samples(db_path, [1001.0, 1002.0])

    bounded, _ = _coverage(db_path, 10, expected_world_size=1)
    unbounded = build_summary_payload(db_path)

    def samples(payload):
        return payload["analysis_window"]["sections"]["system"]["samples"]

    assert samples(bounded) == 0
    assert samples(unbounded) == 2


@pytest.mark.parametrize(
    "last_steps, step",
    [
        # Every recorded step is later than step 0.
        ({0: 12, 1: 12}, 0),
        # No step was recorded at all.
        ({}, 10),
    ],
)
def test_window_times_are_null_when_they_select_no_sample(
    tmp_path, last_steps, step
):
    db_path = _database(tmp_path, last_steps)
    _add_system_samples(db_path, [1001.0, 1002.0])

    payload, _ = _coverage(db_path, step, expected_world_size=2)

    # The System reader selects every sample when it gets no times.
    assert payload["system"]["metadata"]["samples"] == 0
    window = payload["analysis_window"]
    assert window["start_time_unix_ns"] is None
    assert window["end_time_unix_ns"] is None
    assert window["duration_s"] is None
    for section in ("system", "process", "step_time", "step_memory"):
        metadata = payload[section]["metadata"]
        assert metadata["analysis_start_time_unix_ns"] is None
        assert metadata["analysis_end_time_unix_ns"] is None


def test_failed_step_reads_are_reported(tmp_path, capsys):
    db_path = _database(tmp_path, {})
    _add_system_samples(db_path, [1001.0])
    with sqlite3.connect(db_path) as conn:
        conn.execute("DROP TABLE step_time_samples")
        window = resolve_analysis_window(conn, through_step=10)
        coverage = read_step_coverage(conn, window, through_step=10)

    assert coverage["complete"] is False
    err = capsys.readouterr().err
    assert "[TraceML] WARNING: could not read step times" in err
    assert "[TraceML] WARNING: could not read step coverage" in err
