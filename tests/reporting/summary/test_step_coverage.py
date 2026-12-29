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
from traceml_ai.reporting.final import build_summary_payload
from traceml_ai.sdk.protocol import get_step_summary_json_path


def _database(tmp_path, last_steps):
    """Record steps 1..N per rank, and one System sample per second."""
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
        for second in range(1, 13):
            insert_system_sample(
                conn,
                row_id=second,
                rank=0,
                ts=1000.0 + second,
                gpu_available=False,
                gpu_count=0,
            )
    return str(db_path)


def _coverage(db_path, step, **kwargs):
    payload = build_summary_payload(db_path, through_step=step, **kwargs)
    return payload, payload["step_coverage"]


@pytest.mark.parametrize(
    "last_steps, launched, complete, end_step, ranks, notice",
    [
        pytest.param(
            {0: 12, 1: 12}, 2, True, 10, [10, 10], None, id="complete"
        ),
        pytest.param(
            {0: 12, 1: 7},
            2,
            False,
            7,
            [10, 7],
            "last included step 7 · step 10 covered by 1/2 ranks",
            id="lagging-rank",
        ),
        pytest.param(
            {0: 5, 1: 5},
            2,
            False,
            5,
            [5, 5],
            "last included step 5 · step 10 covered by 0/2 ranks",
            id="not-reached-yet",
        ),
        # ``traceml serve`` expects one rank unless it is told the count.
        pytest.param(
            {0: 12},
            1,
            False,
            None,
            [10, None],
            "no step shared by all expected ranks · "
            "step 10 covered by 1/2 ranks",
            id="silent-rank",
        ),
        pytest.param(
            {0: 12, 1: 12},
            3,
            False,
            10,
            [10, 10, None],
            "last included step 10 · step 10 covered by 2/3 ranks",
            id="launched-rank-never-reported",
        ),
        pytest.param(
            {},
            1,
            False,
            None,
            [None],
            "no step shared by all expected ranks · "
            "step 10 covered by 0/1 rank",
            id="no-steps",
        ),
    ],
)
@pytest.mark.parametrize("profile", ["run", "watch"])
def test_coverage_through_step_10(
    tmp_path, last_steps, launched, complete, end_step, ranks, notice, profile
):
    payload, coverage = _coverage(
        _database(tmp_path, last_steps),
        10,
        expected_world_size=launched,
        profile=profile,
    )

    assert coverage == {
        "requested_step": 10,
        "complete": complete,
        "included_start_step": None if end_step is None else 2,
        "included_end_step": end_step,
        "expected_ranks": len(ranks),
        "ranks": [
            {"global_rank": rank, "covered": last == 10, "last_step": last}
            for rank, last in enumerate(ranks)
        ],
    }
    # Step 1 is left out as warm-up, and its end is where the window starts.
    steps = 0 if end_step is None else (end_step - 1) * 2
    window = payload["analysis_window"]
    assert {k: v["samples"] for k, v in window["sections"].items()} == {
        "system": end_step or 0,
        "process": 0,
        "step_time": steps,
        "step_memory": steps,
    }
    assert payload["system"]["metadata"]["samples"] == (end_step or 0)
    assert window["end_step"] == end_step
    if notice is None:
        assert "Incomplete coverage" not in payload["text"]
    else:
        assert (
            f"Incomplete coverage: step 10 requested · {notice}"
            in payload["text"]
        )


def test_report_without_a_shared_step_has_null_bounds(tmp_path):
    """Every recorded step is later than step 0, so no sample is included."""
    payload, _ = _coverage(_database(tmp_path, {0: 12, 1: 12}), 0)

    window = payload["analysis_window"]
    for name in ("start_time_unix_ns", "end_time_unix_ns", "duration_s"):
        assert window[name] is None
    for section in ("system", "process", "step_time", "step_memory"):
        assert window["sections"][section]["samples"] == 0
        metadata = payload[section]["metadata"]
        assert metadata["analysis_start_time_unix_ns"] is None
        assert metadata["analysis_end_time_unix_ns"] is None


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


def test_default_summary_is_unchanged(tmp_path):
    payload = build_summary_payload(_database(tmp_path, {0: 5, 1: 5}))

    assert "step_coverage" not in payload
    assert "Incomplete coverage" not in payload["text"]
    assert payload["analysis_window"]["end_step"] == 5


def test_card_names_the_step_artifact(tmp_path):
    db_path = _database(tmp_path, {0: 12, 1: 12})

    payload, _ = _coverage(db_path, 10, session_root=str(tmp_path))

    assert get_step_summary_json_path(tmp_path, 10).name in payload["text"]
    assert "final_summary.json" not in payload["text"]
