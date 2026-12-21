# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""System sample reads for the CLI and dashboard."""

from traceml_ai.renderers.system.repository import SystemRepository


def test_the_newest_sample_carries_the_run_identity(system_db):
    path = system_db(ticks=5)
    repo = SystemRepository(path)
    with repo.connect() as conn:
        row = repo.fetch_latest_system_sample(conn)
    assert row is not None
    assert row["hostname"] == "box"
    assert row["cpu_percent"] == 10.0


def test_the_recent_window_returns_at_most_what_was_asked_for(system_db):
    path = system_db(ticks=50)
    repo = SystemRepository(path)
    with repo.connect() as conn:
        rows = repo.fetch_recent_system_samples(conn, 10)
    assert len(rows) == 10


def test_host_window_excludes_unclocked_samples_and_respects_time_gaps(
    system_db,
):
    repo = SystemRepository(
        system_db(ticks=10, gaps={5: 65}, null_ts_before=3)
    )
    with repo.connect() as conn:
        recent = repo.fetch_recent_system_samples(conn, 10)
        window = repo.fetch_overview_samples(
            conn, node_rank=0, hostname="box", window_s=60
        )
    assert [row["seq"] for row in recent] == list(range(3, 10))
    assert [row["seq"] for row in window] == list(range(5, 10))
