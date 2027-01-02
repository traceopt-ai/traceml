# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Typed export records mirror the SQLite projection rows."""

from __future__ import annotations

import dataclasses
import json
import re
import sqlite3
from pathlib import Path

import pytest

from traceml_ai.aggregator import sqlite_writer
from traceml_ai.aggregator.export import records as export_records
from traceml_ai.aggregator.export.json_exporter import JsonExporter
from traceml_ai.aggregator.export.records import (
    RECORD_TYPES,
    DataLoaderConfigRecord,
    ProcessRecord,
    RuntimeEnvironmentRecord,
    StdoutStderrRecord,
    StepMemoryRecord,
    StepTimeRecord,
    SystemGpuRecord,
    SystemRecord,
    records_from_payload,
)
from traceml_ai.aggregator.export.worker import ExportWorker
from traceml_ai.aggregator.sqlite_writers import (
    dataloader_config,
    process,
    runtime_environment,
    stdout_stderr,
    step_memory,
    step_time,
    system,
)
from traceml_ai.runtime.sender import SenderIdentity
from traceml_ai.telemetry.envelope import (
    build_telemetry_envelope,
    normalize_telemetry_envelope,
)

OBSERVED = 1_800_000_000_000_000_000
TS = 1_700_000_000_123_456_789
DOC = (
    Path(__file__).resolve().parents[2]
    / "docs"
    / "developer_guide"
    / "export-records.md"
)

FORWARD = "_traceml_internal:forward_time"
EVENTS = {
    FORWARD: {
        "cuda:0": {
            "is_gpu": True,
            "duration_ms": 9.0,
            "cpu_ms": 3.0,
            "gpu_ms": 9.0,
            "n_calls": 2,
        }
    }
}

# util %, mem used/total bytes, temperature C, power usage/limit W.
GPU = [50.0, 1.0e9, 8.0e9, 60.0, 100.0, 300.0]
SYSTEM_ROW = {
    "seq": 1,
    "timestamp_unix_ns": TS,
    "cpu": 12.5,
    "ram_used": 1.0e9,
    "ram_total": 2.0e9,
    "gpu_available": True,
    "gpu_count": 2,
    "gpus": [GPU, GPU],
}

IDENTITY = {
    "rank": 3,
    "global_rank": 3,
    "local_rank": 1,
    "world_size": 8,
    "local_world_size": 4,
    "node_rank": 1,
}

# (record, writer, sampler, table, row, expected record count)
CASES = [
    (
        StepTimeRecord,
        step_time,
        "StepTimeSampler",
        "StepTimeTable",
        {"seq": 3, "timestamp_unix_ns": TS, "step": 7, "events": EVENTS},
        1,
    ),
    (
        StepMemoryRecord,
        step_memory,
        "StepMemorySampler",
        "step_memory",
        {
            "seq": 3,
            "timestamp_unix_ns": TS,
            "device": "cuda:0",
            "step": 7,
            "peak_alloc": 1024.0,
            "peak_resv": 2048.0,
        },
        1,
    ),
    (SystemRecord, system, "SystemSampler", "SystemTable", SYSTEM_ROW, 1),
    (SystemGpuRecord, system, "SystemSampler", "SystemTable", SYSTEM_ROW, 2),
    (
        ProcessRecord,
        process,
        "ProcessSampler",
        "ProcessTable",
        {
            "seq": 1,
            "timestamp_unix_ns": TS,
            "cpu": 150.0,
            "cpu_cores": 8,
            "ram_used": 1.0e9,
            "ram_total": 2.0e9,
            "gpu_available": True,
            "gpu_count": 1,
            "gpu": {
                "device": 0,
                "mem_used": 1.0,
                "mem_reserved": 2.0,
                "mem_total": 3.0,
            },
        },
        1,
    ),
    (
        RuntimeEnvironmentRecord,
        runtime_environment,
        "RuntimeEnvironmentSampler",
        "RuntimeEnvironmentTable",
        {
            "seq": 1,
            "timestamp_unix_ns": TS,
            "topology": "single_node",
            "distributed_initialized": True,
            "distributed_backend": "nccl",
            "training_strategy": "ddp",
            "strategy_source": "torch",
            "strategy_confidence": "high",
        },
        1,
    ),
    (
        DataLoaderConfigRecord,
        dataloader_config,
        "DataLoaderConfigSampler",
        "DataLoaderConfigTable",
        {
            "seq": 0,
            "timestamp_unix_ns": TS,
            "step_at_capture": 1,
            "batch_size": 64,
            "num_workers": 2,
            "pin_memory": True,
            "persistent_workers": False,
            "prefetch_factor": 2,
            "sampler_type": "RandomSampler",
            "batch_sampler_type": "BatchSampler",
        },
        1,
    ),
    (
        StdoutStderrRecord,
        stdout_stderr,
        "Stdout/Stderr",
        "stdout_stderr",
        {"timestamp_unix_ns": TS, "line": "loss=1.0"},
        1,
    ),
]

# The public v1 contract: the serialized keys of ``to_dict()`` per stream.
# Written out by hand so a field change fails here even though the DDL and
# doc tests derive their expectation from the same dataclass.
IDENTITY_KEYS = (
    "global_rank",
    "local_rank",
    "world_size",
    "local_world_size",
    "node_rank",
    "hostname",
)
V1_KEYS = {
    "step_time": (
        "stream",
        "schema_version",
        "observed_timestamp_unix_ns",
        "rank",
        *IDENTITY_KEYS,
        "timestamp_unix_ns",
        "seq",
        "step",
        "events",
    ),
    "step_memory": (
        "stream",
        "schema_version",
        "observed_timestamp_unix_ns",
        "rank",
        *IDENTITY_KEYS,
        "timestamp_unix_ns",
        "seq",
        "device",
        "step",
        "peak_alloc_bytes",
        "peak_reserved_bytes",
    ),
    "system": (
        "stream",
        "schema_version",
        "observed_timestamp_unix_ns",
        *IDENTITY_KEYS,
        "timestamp_unix_ns",
        "seq",
        "cpu_percent",
        "ram_used_bytes",
        "ram_total_bytes",
        "gpu_available",
        "gpu_count",
    ),
    "system_gpu": (
        "stream",
        "schema_version",
        "observed_timestamp_unix_ns",
        *IDENTITY_KEYS,
        "timestamp_unix_ns",
        "seq",
        "gpu_idx",
        "util",
        "mem_used_bytes",
        "mem_total_bytes",
        "temperature_c",
        "power_usage_w",
        "power_limit_w",
    ),
    "process": (
        "stream",
        "schema_version",
        "observed_timestamp_unix_ns",
        "rank",
        *IDENTITY_KEYS,
        "timestamp_unix_ns",
        "seq",
        "cpu_percent",
        "cpu_logical_core_count",
        "ram_used_bytes",
        "ram_total_bytes",
        "gpu_available",
        "gpu_count",
        "gpu_device_index",
        "gpu_mem_used_bytes",
        "gpu_mem_reserved_bytes",
        "gpu_mem_total_bytes",
    ),
    "runtime_environment": (
        "stream",
        "schema_version",
        "observed_timestamp_unix_ns",
        "rank",
        *IDENTITY_KEYS,
        "pid",
        "timestamp_unix_ns",
        "seq",
        "topology",
        "distributed_initialized",
        "distributed_backend",
        "training_strategy",
        "strategy_source",
        "strategy_confidence",
    ),
    "dataloader_config": (
        "stream",
        "schema_version",
        "observed_timestamp_unix_ns",
        "rank",
        *IDENTITY_KEYS,
        "pid",
        "timestamp_unix_ns",
        "seq",
        "step_at_capture",
        "batch_size",
        "num_workers",
        "pin_memory",
        "persistent_workers",
        "prefetch_factor",
        "sampler_type",
        "batch_sampler_type",
    ),
    "stdout_stderr": (
        "stream",
        "schema_version",
        "observed_timestamp_unix_ns",
        "rank",
        "timestamp_unix_ns",
        "line",
    ),
}


def _payload(sampler: str, table: str, row: dict) -> dict:
    return build_telemetry_envelope(
        identity=SenderIdentity(
            global_rank=3,
            local_rank=1,
            world_size=8,
            local_world_size=4,
            node_rank=1,
            hostname="host-a",
            pid=4242,
        ),
        sampler_name=sampler,
        tables={table: [row]},
    )


def _ddl_columns(cls) -> list[str]:
    with sqlite3.connect(":memory:") as conn:
        writer = {c[0]: c[1] for c in CASES}[cls]
        writer.init_schema(conn)
        info = conn.execute(f"PRAGMA table_info({cls.TABLE});").fetchall()
    return [str(col[1]) for col in info if col[1] != "id"]


@pytest.mark.parametrize("case", CASES, ids=lambda c: c[0].STREAM)
def test_record_equals_writer_row(case):
    cls, writer, sampler, table, row, count = case
    payload = _payload(sampler, table, row)

    batch = records_from_payload(payload, observed_timestamp_unix_ns=OBSERVED)
    rows = writer.build_rows(
        envelope=normalize_telemetry_envelope(payload),
        observed_timestamp_unix_ns=OBSERVED,
    )[cls.TABLE]

    got = [r for r in batch.records if type(r) is cls]
    assert batch.skipped == 0
    assert len(got) == len(rows) == count
    for record, built in zip(got, rows):
        assert len(cls.COLUMNS) == len(built)
        expected = dict(zip(cls.COLUMNS, built))
        if cls is StepTimeRecord:
            expected["events"] = json.loads(built[-1])
            assert record.events == EVENTS
        assert record.to_dict() == {
            "stream": cls.STREAM,
            "schema_version": 1,
            **expected,
        }
        for name, value in IDENTITY.items():
            if name in expected:
                assert getattr(record, name) == value, name
        assert expected["observed_timestamp_unix_ns"] == OBSERVED
        assert expected["timestamp_unix_ns"] == TS


def test_step_time_without_integer_timestamp_is_none():
    payload = _payload(
        "StepTimeSampler",
        "StepTimeTable",
        {"seq": 1, "timestamp": 1.5, "step": 1, "events": {}},
    )

    (record,) = records_from_payload(payload).records

    assert record.timestamp_unix_ns is None
    assert record.to_dict()["timestamp_unix_ns"] is None
    assert record.events == {}


def _step_time_row(events_json):
    payload = _payload(*CASES[0][2:5])
    (row,) = step_time.build_rows(
        envelope=normalize_telemetry_envelope(payload),
        observed_timestamp_unix_ns=OBSERVED,
    )[StepTimeRecord.TABLE]
    return payload, row[:-1] + (events_json,)


def _step_payload(step: int) -> dict:
    return _payload(*CASES[0][2:4], dict(CASES[0][4], step=step))


def _serve_rows(monkeypatch, row):
    monkeypatch.setattr(
        step_time,
        "build_rows",
        lambda **_: {StepTimeRecord.TABLE: [row]},
    )


@pytest.mark.parametrize("text", [None, ""])
def test_step_time_absent_events_text_is_empty_map(text, monkeypatch):
    payload, row = _step_time_row(text)

    assert StepTimeRecord.from_row(row).events == {}
    assert StepTimeRecord.from_row(list(row)).events == {}
    _serve_rows(monkeypatch, row)
    batch = records_from_payload(payload)
    assert [r.events for r in batch.records] == [{}]
    assert batch.skipped == 0


@pytest.mark.parametrize("text", ["null", "[]"])
def test_step_time_non_object_events_text_is_skipped(text, monkeypatch):
    payload, row = _step_time_row(text)

    with pytest.raises(ValueError):
        StepTimeRecord.from_row(row)
    _serve_rows(monkeypatch, row)
    batch = records_from_payload(payload)
    assert batch.records == []
    assert batch.skipped == 1


def test_adversarial_items_are_skipped_not_raised():
    batch = records_from_payload(
        [None, 42, ["nested"], {"meta": {"sampler": None}}]
    )

    assert isinstance(batch, export_records.RecordBatch)
    assert batch.records == []
    assert batch.skipped == 4


def test_raising_writer_counts_once_and_loses_its_envelope(monkeypatch):
    build_rows = step_time.build_rows
    failing = _step_payload(7)
    failing["body"]["tables"]["StepTimeTable"].append(
        dict(CASES[0][4], step=8)
    )

    def boom_on_two_rows(**kwargs):
        if len(kwargs["envelope"].tables["StepTimeTable"]) == 2:
            raise RuntimeError("projection failed")
        return build_rows(**kwargs)

    monkeypatch.setattr(step_time, "build_rows", boom_on_two_rows)
    batch = records_from_payload([failing, _step_payload(9)])

    assert [r.step for r in batch.records] == [9]
    assert batch.skipped == 1


@pytest.mark.parametrize(
    "gpu, gpu_ms",
    [({"gpu_ms": 0.0}, 0.0), ({}, None)],
    ids=["measured_zero", "missing"],
)
def test_step_time_gpu_ms_keeps_zero_and_missing(gpu, gpu_ms):
    stats = {"is_gpu": True, "duration_ms": 0.0, "cpu_ms": 3.0, **gpu}
    payload = _payload(
        "StepTimeSampler",
        "StepTimeTable",
        dict(CASES[0][4], events={FORWARD: {"cuda:0": stats}}),
    )

    (record,) = records_from_payload(payload).records

    assert record.events[FORWARD]["cuda:0"]["gpu_ms"] == gpu_ms


def test_system_payload_yields_one_gpu_record_per_gpu():
    payload = _payload("SystemSampler", "SystemTable", SYSTEM_ROW)

    batch = records_from_payload(payload)

    assert [type(r) for r in batch.records] == [
        SystemRecord,
        SystemGpuRecord,
        SystemGpuRecord,
    ]
    assert [r.gpu_idx for r in batch.records[1:]] == [0, 1]
    assert batch.skipped == 0


@pytest.mark.parametrize(
    "cpu, cpu_percent",
    [({"cpu": 0.0}, 0.0), ({}, None)],
    ids=["measured_zero", "missing"],
)
def test_system_cpu_percent_keeps_zero_and_missing(cpu, cpu_percent):
    payload = _payload(
        "SystemSampler",
        "SystemTable",
        {"seq": 1, "timestamp_unix_ns": TS, **cpu},
    )

    (record,) = records_from_payload(payload).records

    assert type(record) is SystemRecord
    assert record.cpu_percent == cpu_percent
    assert record.to_dict()["cpu_percent"] == cpu_percent


def _only(cls, sampler: str, table: str, row: dict):
    """The single record of type ``cls`` built from one row."""
    batch = records_from_payload(_payload(sampler, table, row))
    (record,) = [r for r in batch.records if type(r) is cls]
    return record


# (record, sampler, table, field, raw key, base row)
INT_BOOLS = [
    (
        SystemRecord,
        "SystemSampler",
        "SystemTable",
        "gpu_available",
        "gpu_available",
        {"seq": 1, "timestamp_unix_ns": TS, "gpu_count": 0, "gpus": []},
    ),
    (
        ProcessRecord,
        "ProcessSampler",
        "ProcessTable",
        "gpu_available",
        "gpu_available",
        {"seq": 1, "timestamp_unix_ns": TS, "gpu_count": 0},
    ),
    (
        RuntimeEnvironmentRecord,
        "RuntimeEnvironmentSampler",
        "RuntimeEnvironmentTable",
        "distributed_initialized",
        "distributed_initialized",
        {"seq": 1, "timestamp_unix_ns": TS},
    ),
    (
        DataLoaderConfigRecord,
        "DataLoaderConfigSampler",
        "DataLoaderConfigTable",
        "pin_memory",
        "pin_memory",
        {"seq": 0, "timestamp_unix_ns": TS},
    ),
]


@pytest.mark.parametrize("raw, value", [(False, 0), (True, 1)])
@pytest.mark.parametrize("case", INT_BOOLS, ids=lambda c: c[0].STREAM)
def test_booleans_are_integer_zero_or_one(case, raw, value):
    cls, sampler, table, field, key, row = case
    record = _only(cls, sampler, table, dict(row, **{key: raw}))

    assert getattr(record, field) == value
    assert type(getattr(record, field)) is int
    text = json.dumps(record.to_dict())
    assert f'"{field}": {value}' in text
    assert "true" not in text and "false" not in text


@pytest.mark.parametrize("case", INT_BOOLS, ids=lambda c: c[0].STREAM)
def test_missing_boolean_is_none(case):
    cls, sampler, table, field, _, row = case

    assert getattr(_only(cls, sampler, table, row), field) is None


ZEROS = [
    (
        SystemGpuRecord,
        "SystemSampler",
        "SystemTable",
        # util %, mem used/total bytes, temperature C, power usage/limit W
        {"seq": 1, "gpus": [[0.0, 0.0, 8.0e9, 0.0, 0.0, 300.0]]},
        {
            "util": 0.0,
            "mem_used_bytes": 0.0,
            "temperature_c": 0.0,
            "power_usage_w": 0.0,
        },
    ),
    (
        ProcessRecord,
        "ProcessSampler",
        "ProcessTable",
        {
            "seq": 1,
            "cpu": 0.0,
            "ram_used": 0.0,
            "gpu": {
                "device": 0,
                "mem_used": 0.0,
                "mem_reserved": 0.0,
                "mem_total": 8.0e9,
            },
        },
        {
            "cpu_percent": 0.0,
            "ram_used_bytes": 0.0,
            "gpu_device_index": 0,
            "gpu_mem_used_bytes": 0.0,
            "gpu_mem_reserved_bytes": 0.0,
        },
    ),
    (
        StepMemoryRecord,
        "StepMemorySampler",
        "step_memory",
        # Integer zeros: the writer emits them as float 0.0.
        {"seq": 1, "step": 7, "peak_alloc": 0, "peak_resv": 0},
        {"peak_alloc_bytes": 0.0, "peak_reserved_bytes": 0.0},
    ),
]


@pytest.mark.parametrize("case", ZEROS, ids=lambda c: c[0].STREAM)
def test_measured_zeros_stay_zero(case):
    cls, sampler, table, row, expected = case
    record = _only(cls, sampler, table, dict(row, timestamp_unix_ns=TS))

    for field, value in expected.items():
        got = getattr(record, field)
        assert got == value and type(got) is type(value), field


def test_stdout_stderr_keeps_only_non_empty_lines():
    rows = [
        {"timestamp_unix_ns": TS, "line": line} for line in ["", "x", None]
    ]
    payload = _payload("Stdout/Stderr", "stdout_stderr", rows[0])
    payload["body"]["tables"]["stdout_stderr"].extend(rows[1:])

    batch = records_from_payload(payload)

    assert [(type(r), r.line) for r in batch.records] == [
        (StdoutStderrRecord, "x")
    ]
    assert batch.skipped == 0


def test_list_batch_yields_records_for_every_envelope():
    batch = records_from_payload(
        [_step_payload(7), _step_payload(8), "not an envelope"]
    )

    assert [(r.STREAM, r.step) for r in batch.records] == [
        ("step_time", 7),
        ("step_time", 8),
    ]
    assert batch.skipped == 1


def test_unknown_sampler_yields_nothing():
    batch = records_from_payload(
        _payload("OtherSampler", "StepTimeTable", CASES[0][4])
    )

    assert batch.records == []
    assert batch.skipped == 0


def test_export_writers_are_the_sqlite_projection_writers():
    assert export_records._WRITERS == tuple(sqlite_writer._PROJECTION_WRITERS)
    tables = set()
    with sqlite3.connect(":memory:") as conn:
        for writer in export_records._WRITERS:
            writer.init_schema(conn)
        for (name,) in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ):
            tables.add(name)
    tables.discard("sqlite_sequence")
    assert tables == {cls.TABLE for cls in RECORD_TYPES}


def test_writer_streams_match_the_tables_each_writer_creates():
    by_table = {cls.TABLE: cls.STREAM for cls in RECORD_TYPES}
    assert set(export_records._WRITER_STREAMS) == set(export_records._WRITERS)
    for writer, streams in export_records._WRITER_STREAMS.items():
        with sqlite3.connect(":memory:") as conn:
            writer.init_schema(conn)
            names = conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        created = {by_table[n] for (n,) in names if n != "sqlite_sequence"}
        assert set(streams) == created, writer.__name__


def test_to_dict_keys_are_the_v1_contract():
    assert {cls.STREAM for cls in RECORD_TYPES} == set(V1_KEYS)
    records = records_from_payload(
        [_payload(*case[2:5]) for case in CASES]
    ).records
    for cls in RECORD_TYPES:
        record = next(r for r in records if type(r) is cls)
        assert tuple(record.to_dict()) == V1_KEYS[cls.STREAM], cls.STREAM


def test_jsonl_run_writes_a_data_line_per_stream(tmp_path):
    worker = ExportWorker(JsonExporter(tmp_path), interval_sec=60.0)
    worker.start()
    worker.submit([_payload(*case[2:5]) for case in CASES[:-1]])
    worker.submit(_payload(*CASES[-1][2:5]))
    stats = worker.stop()

    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        f"{cls.STREAM}.jsonl" for cls in RECORD_TYPES
    )
    for cls in RECORD_TYPES:
        text = (tmp_path / f"{cls.STREAM}.jsonl").read_text()
        lines = [json.loads(line) for line in text.splitlines()]
        assert lines[-1]["closing"] is True, cls.STREAM
        assert len(lines) >= 2, cls.STREAM
        assert lines[0]["stream"] == cls.STREAM
        assert lines[-1]["written_records"] == len(lines) - 1
    assert stats.skipped_items == 0
    assert stats.exporter_failed is False


@pytest.mark.parametrize("cls", RECORD_TYPES, ids=lambda c: c.STREAM)
def test_columns_match_ddl(cls):
    fields = tuple(f.name for f in dataclasses.fields(cls))
    assert cls.COLUMNS == fields
    columns = [
        "events_json" if name == "events" else name for name in cls.COLUMNS
    ]
    assert columns == _ddl_columns(cls)


@pytest.mark.parametrize("cls", RECORD_TYPES, ids=lambda c: c.STREAM)
def test_doc_table_lists_record_fields(cls):
    text = DOC.read_text(encoding="utf-8")
    section = text.split(f"### {cls.__name__}\n", 1)[1].split("\n#", 1)[0]
    documented = re.findall(r"^\| `(\w+)` \|", section, flags=re.M)

    assert documented == [f.name for f in dataclasses.fields(cls)]
