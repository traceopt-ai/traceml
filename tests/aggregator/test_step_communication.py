# Copyright 2026 OptAI UG (haftungsbeschraenkt)
# SPDX-License-Identifier: Apache-2.0

"""SQLite and JSONL must agree even when step communication arrives late."""

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

from traceml_ai.runtime import state


def test_default_registry_excludes_communication():
    from traceml_ai.aggregator.export import parse_export_streams
    from traceml_ai.aggregator.sqlite_writer import _PROJECTION_WRITERS

    assert "step_communication" not in parse_export_streams("all")
    assert not any(
        w.accepts_sampler("StepCommunicationSampler")
        for w in _PROJECTION_WRITERS
    )


def test_internal_projections(tmp_path, monkeypatch):
    # Registries are built at import time. Avoid mutating other tests' registries.
    monkeypatch.setenv(
        "PYTHONPATH", str(Path(__file__).resolve().parents[2] / "src")
    )
    subprocess.run([sys.executable, __file__, str(tmp_path)], check=True)


def _check_projections(directory):
    state._COLLECTIVE_TIMING_ENABLED = True
    from traceml_ai.aggregator.export import parse_export_streams
    from traceml_ai.aggregator.export.json_exporter import JsonExporter
    from traceml_ai.aggregator.export.records import records_from_payload
    from traceml_ai.aggregator.sqlite_writer import (
        SQLiteWriterConfig,
        SQLiteWriterSimple,
    )

    samples = [
        {
            "step": 2,
            "timestamp_unix_ns": 200,
            "seq": 1,
            "communication_work_ms": 0.0,
            "collective_count": 0,
            "untimed_count": 0,
        },
        {
            "step": 1,
            "timestamp_unix_ns": 100,
            "seq": 2,
            "communication_work_ms": 2.5,
            "collective_count": 2,
            "untimed_count": 0,
        },
        {
            "step": 3,
            "timestamp_unix_ns": 300,
            "seq": 3,
            "communication_work_ms": None,
            "collective_count": 3,
            "untimed_count": 1,
        },
        {"step": "invalid"},
    ]
    payload = {
        "meta": {
            "sampler": "StepCommunicationSampler",
            "global_rank": 3,
            "local_rank": 1,
            "world_size": 4,
            "hostname": "host",
        },
        "body": {"tables": {"StepCommunicationTable": samples}},
    }
    path = directory / "history"
    writer = SQLiteWriterSimple(SQLiteWriterConfig(path=str(path)))
    writer.start()
    writer.ingest(payload)
    assert writer.finalize().ok
    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM step_communication_samples ORDER BY id"
        ).fetchall()
        assert not conn.execute("SELECT * FROM step_time_samples").fetchall()

    assert not records_from_payload(payload, streams=("step_time",)).records
    streams = parse_export_streams("all")
    batch = records_from_payload(payload, streams=streams)
    exporter = JsonExporter(directory, streams=streams)
    exporter.open()
    exporter.write(batch.records)
    exporter.close()
    lines = (directory / "step_communication.jsonl").read_text().splitlines()
    assert json.loads(lines[-1])["written_records"] == 3
    assert len(rows) == len(lines) - 1 == 3
    for row, line, expected in zip(rows, lines, samples):
        record = json.loads(line)
        assert "hostname" not in record
        assert row["hostname"] == "host"
        assert row["global_rank"] == 3 and row["local_rank"] == 1
        for key, value in expected.items():
            assert row[key] == record[key] == value

    # A late communication row follows the existing step retention boundary.
    with sqlite3.connect(path) as conn:
        conn.execute("""
            INSERT INTO step_time_samples
                (observed_timestamp_unix_ns, rank, step, timestamp_unix_ns, events_json)
            VALUES (1, 0, 1, 100, '{}')
        """)
        conn.execute("""
            INSERT INTO step_memory_samples (observed_timestamp_unix_ns, rank, step)
            VALUES (1, 0, 1)
        """)
        frontier = writer._prune_all_retained_rows(conn)
        assert frontier == (1, 100)
        assert conn.execute(
            "SELECT step FROM step_communication_samples ORDER BY step"
        ).fetchall() == [(2,), (3,)]
    writer._advance_retention_floor(frontier)
    late = writer._collect_projection_rows([payload])
    writer._drop_expired_projection_rows(late)
    assert writer._projection_row_count(late) == 2


if __name__ == "__main__":
    _check_projections(Path(sys.argv[1]))
