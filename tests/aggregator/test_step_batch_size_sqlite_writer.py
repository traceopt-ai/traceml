# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sqlite3
import threading
import time
from queue import Queue

import pytest
import torch

from traceml_ai.aggregator.sqlite_writer import (
    SQLiteWriterConfig,
    SQLiteWriterSimple,
)
from traceml_ai.aggregator.sqlite_writers import (
    step_batch_size as projection,
)
from traceml_ai.aggregator.trace_aggregator import TraceMLAggregator
from traceml_ai.instrumentation import step_events
from traceml_ai.instrumentation.step_events import StepCapture
from traceml_ai.runtime.sender import SenderIdentity
from traceml_ai.runtime.settings import TraceMLSettings
from traceml_ai.runtime.state import configure_trace_recording
from traceml_ai.samplers.step_batch_size_sampler import StepBatchSizeSampler
from traceml_ai.telemetry.envelope import normalize_telemetry_envelope
from traceml_ai.transport.tcp_transport import TCPClient, TCPConfig, TCPServer
from traceml_ai.utils.batch_size import record_step_batch_size


@pytest.fixture
def isolated_batch_size_queue(monkeypatch):
    monkeypatch.delenv("TRACEML_DISABLED", raising=False)
    monkeypatch.setattr(
        step_events, "_STEP_BATCH_SIZE_QUEUE", Queue(maxsize=2048)
    )
    monkeypatch.setattr(step_events, "_ACTIVE_STEP_CAPTURE", StepCapture())
    configure_trace_recording()
    yield
    configure_trace_recording()


def test_step_batch_size_schema_indexes_and_timestamp_validation() -> None:
    timestamp_unix_ns = 1_700_000_000_000_000_001
    inputs = [
        {
            "seq": 1,
            "timestamp_unix_ns": timestamp_unix_ns,
            "step": 1,
            "batch_bytes": 1024,
            "n_batches": 2,
        },
        {
            "seq": True,
            "timestamp_unix_ns": True,
            "step": False,
            "batch_bytes": -1,
            "n_batches": True,
        },
        {"timestamp_unix_ns": 2**63, "batch_bytes": True},
        {},
    ]
    envelope = normalize_telemetry_envelope(
        {
            "meta": {"sampler": "StepBatchSizeSampler", "global_rank": 0},
            "body": {"tables": {"StepBatchSizeTable": inputs}},
        }
    )
    rows = projection.build_rows(envelope, observed_timestamp_unix_ns=1)

    with sqlite3.connect(":memory:") as conn:
        projection.init_schema(conn)
        projection.insert_rows(conn, rows)
        indexes = {
            str(row[1])
            for row in conn.execute(
                "PRAGMA index_list(step_batch_size_samples);"
            ).fetchall()
        }
        stored = conn.execute(
            "SELECT timestamp_unix_ns, seq, step, batch_bytes, n_batches "
            "FROM step_batch_size_samples ORDER BY id;"
        ).fetchall()

    assert "idx_step_batch_size_samples_global_rank_step_timestamp" in indexes
    assert len(indexes) == 4
    assert stored == [
        (timestamp_unix_ns, 1, 1, 1024, 2),
        (None, None, None, None, None),
        (None, None, None, None, None),
        (None, None, None, None, None),
    ]


def test_aggregator_sqlite_writer_persists_batch_size_for_all_ranks(
    isolated_batch_size_queue, tmp_path
) -> None:
    db_path = tmp_path / "telemetry.db"
    writer = SQLiteWriterSimple(
        SQLiteWriterConfig(path=str(db_path), flush_interval_sec=0.05)
    )
    writer.start()

    try:
        for rank in (0, 1):
            sampler = StepBatchSizeSampler()
            sampler.sender.identity = SenderIdentity(
                global_rank=rank,
                local_rank=rank,
                world_size=2,
                local_world_size=2,
                node_rank=0,
                hostname=f"host-{rank}",
                pid=1000 + rank,
            )

            # Simulate gradient accumulation: 2 micro-batches in step 1.
            capture = step_events.begin_step_capture()
            record_step_batch_size(
                torch.zeros((rank + 1, 4), dtype=torch.float32)
            )
            record_step_batch_size(
                torch.zeros((rank + 2, 4), dtype=torch.float32)
            )
            assert step_events.complete_step_capture(capture, 1)

            sampler.sample()
            payload = sampler.sender.collect_payload()
            assert payload is not None
            writer.ingest(payload)

        assert writer.force_flush(timeout_sec=5.0)
    finally:
        result = writer.finalize(timeout_sec=5.0)
        assert result.ok

    with sqlite3.connect(str(db_path)) as conn:
        rows = conn.execute(
            """
            SELECT rank, global_rank, local_rank, world_size, hostname,
                   step, batch_bytes, n_batches
            FROM step_batch_size_samples
            ORDER BY global_rank, step;
            """
        ).fetchall()

    assert rows == [
        (0, 0, 0, 2, "host-0", 1, (1 * 4 + 2 * 4) * 4, 2),
        (1, 1, 1, 2, "host-1", 1, (2 * 4 + 3 * 4) * 4, 2),
    ]


class _SilentLogger:
    def error(self, *args, **kwargs):
        return None

    def warning(self, *args, **kwargs):
        return None

    def exception(self, *args, **kwargs):
        return None


def test_tcp_aggregator_roundtrip_stores_batch_size_for_all_ranks(
    isolated_batch_size_queue, tmp_path
) -> None:
    db_path = tmp_path / "telemetry.db"
    tcp_server = TCPServer(TCPConfig(host="127.0.0.1", port=0))
    writer = SQLiteWriterSimple(
        SQLiteWriterConfig(path=str(db_path), flush_interval_sec=0.05)
    )
    agg = TraceMLAggregator.__new__(TraceMLAggregator)
    agg._logger = _SilentLogger()
    agg._stop_event = threading.Event()
    agg._settings = TraceMLSettings(
        mode="summary",
        logs_dir=str(tmp_path),
        session_id="run",
        history_enabled=True,
        db_path=str(db_path),
        expected_world_size=2,
    )
    agg._started = True
    agg._expected_world_size = 2
    agg._finished_ranks = {}
    agg._foreign_senders = {}
    agg._drain_lock = threading.Lock()
    agg._tcp_server = tcp_server
    agg._sqlite_writer = writer
    agg._export_worker = None

    tcp_server.start()
    writer.start()
    clients: list[TCPClient] = []
    try:
        for rank in (0, 1):
            client = TCPClient(
                TCPConfig(host="127.0.0.1", port=tcp_server.port)
            )
            clients.append(client)
            sampler = StepBatchSizeSampler()
            sampler.sender.sender = client
            sampler.sender.identity = SenderIdentity(
                global_rank=rank,
                local_rank=rank,
                world_size=2,
                local_world_size=2,
                node_rank=0,
                hostname=f"node-{rank}",
                pid=2000 + rank,
            )

            capture = step_events.begin_step_capture()
            record_step_batch_size(
                torch.zeros((rank + 1, 8), dtype=torch.float32)
            )
            assert step_events.complete_step_capture(capture, 1)

            sampler.sample()
            sampler.sender.flush()

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            agg._drain_tcp()
            if writer.stats()["enqueued"] >= 2:
                break
            time.sleep(0.01)

        assert writer.force_flush(timeout_sec=5.0)
    finally:
        for client in clients:
            client.close()
        tcp_server.stop()
        result = writer.finalize(timeout_sec=5.0)
        assert result.ok

    with sqlite3.connect(str(db_path)) as conn:
        rows = conn.execute(
            """
            SELECT global_rank, world_size, hostname, step, batch_bytes,
                   n_batches
            FROM step_batch_size_samples
            ORDER BY global_rank, step;
            """
        ).fetchall()

    assert rows == [
        (0, 2, "node-0", 1, 1 * 8 * 4, 1),
        (1, 2, "node-1", 1, 2 * 8 * 4, 1),
    ]
