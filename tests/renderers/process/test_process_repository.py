# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Process telemetry reads for the terminal and dashboard."""

from __future__ import annotations

import sqlite3

import pytest

from tests.renderers.process.conftest import GB
from traceml_ai.renderers.process.repository import ProcessRepository


@pytest.fixture
def repo(process_db):
    return ProcessRepository(db_path=process_db.path), process_db


def test_latest_seq_per_rank_reports_each_rank_independently(repo):
    repository, db = repo
    db.sample(seq=1, rank=0)
    db.sample(seq=2, rank=0)
    db.sample(seq=1, rank=1)
    with repository.connect() as conn:
        assert repository.fetch_latest_seq_per_rank(conn) == {0: 2, 1: 1}


def test_committed_seq_is_the_slowest_rank(repo):
    """The terminal snapshot follows the slowest rank's sampler sequence."""
    repository, db = repo
    db.sample(seq=1, rank=0)
    db.sample(seq=5, rank=0)
    db.sample(seq=2, rank=1)
    with repository.connect() as conn:
        assert repository.fetch_committed_seq(conn) == 2


def test_committed_seq_is_none_when_no_rank_has_reported(repo):
    repository, _db = repo
    with repository.connect() as conn:
        assert repository.fetch_committed_seq(conn) is None


def test_gpu_presence_keeps_one_flag_per_recent_sequence(repo):
    repository, db = repo
    db.sample(seq=1, rank=0)
    db.sample(seq=2, rank=0)
    db.sample(seq=2, rank=1, gpu_used=0, gpu_reserved=0, gpu_total=16 * GB)
    db.sample(seq=3, rank=0, gpu_used=GB, gpu_total=16 * GB)
    with repository.connect() as conn:
        flags = repository.fetch_gpu_presence_by_seq(
            conn, start_seq=1, end_seq=3, limit=2
        )
    assert flags == [True, False]


def test_rows_for_one_seq_come_back_ordered_by_rank(repo):
    repository, db = repo
    db.sample(seq=1, rank=2)
    db.sample(seq=1, rank=0)
    db.sample(seq=1, rank=1)
    with repository.connect() as conn:
        rows = repository.fetch_rows_for_seq_all_ranks(conn, seq=1)
    assert [int(r["rank"]) for r in rows] == [0, 1, 2]


def test_connect_yields_named_row_access(repo):
    repository, db = repo
    db.sample(seq=1, rank=0, cpu=42.0)
    with repository.connect() as conn:
        row = conn.execute(
            "SELECT cpu_percent FROM process_samples"
        ).fetchone()
    assert isinstance(row, sqlite3.Row)
    assert row["cpu_percent"] == pytest.approx(42.0)
