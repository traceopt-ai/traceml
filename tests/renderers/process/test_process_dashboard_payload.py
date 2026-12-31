# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Trainer visibility and recovery from failed database reads."""

from __future__ import annotations

from tests.renderers.process.conftest import GB
from traceml_ai.renderers.process.dashboard_compute import (
    ProcessDashboardComputer,
)


def test_empty_database_has_no_trainer_data(process_db):
    out = ProcessDashboardComputer(db_path=process_db.path).compute()
    assert not out.has_data
    assert not out.gpu_available


def test_cpu_only_run_has_data_without_gpu_tiles(process_db):
    process_db.sample(seq=1, rank=0)
    out = ProcessDashboardComputer(db_path=process_db.path).compute()
    assert out.has_data
    assert not out.gpu_available


def test_gpu_tiles_stay_visible_until_history_expires(process_db):
    computer = ProcessDashboardComputer(
        db_path=process_db.path, dashboard_max_rows=2
    )
    process_db.sample(
        seq=1, rank=0, ts=100, gpu_used=0, gpu_reserved=0, gpu_total=16 * GB
    )
    process_db.sample(seq=2, rank=0, ts=161)
    out = computer.compute()
    assert out.gpu_available
    assert out.metrics.gpu_allocated_peak_bytes is None

    process_db.sample(seq=3, rank=0, ts=162)
    assert not computer.compute().gpu_available


# --- degraded reads ------------------------------------------------------
def test_a_failed_read_reuses_the_last_good_payload(process_db, monkeypatch):
    computer = ProcessDashboardComputer(db_path=process_db.path)
    process_db.sample(seq=1, rank=0, cpu=33.0)
    good = computer.compute()
    assert good.has_data

    monkeypatch.setattr(
        computer._db,
        "connect",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("locked")),
    )
    assert computer.compute() == good


def test_the_last_good_payload_expires(process_db, monkeypatch):
    computer = ProcessDashboardComputer(
        db_path=process_db.path, stale_ttl_s=0.0
    )
    process_db.sample(seq=1, rank=0)
    assert computer.compute().has_data

    monkeypatch.setattr(
        computer._db,
        "connect",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("gone")),
    )
    after = computer.compute()
    assert after.has_data is False
    assert after.ranks == ()


def test_a_failure_before_any_good_read_returns_an_empty_payload(
    process_db, monkeypatch
):
    computer = ProcessDashboardComputer(db_path=process_db.path)
    monkeypatch.setattr(
        computer._db,
        "connect",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("gone")),
    )
    out = computer.compute()
    assert out.has_data is False
    assert not out.gpu_available
