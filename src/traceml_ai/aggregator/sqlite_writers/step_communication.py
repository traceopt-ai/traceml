# Copyright 2026 OptAI UG (haftungsbeschraenkt)
# SPDX-License-Identifier: Apache-2.0

"""Independent per-rank collective work, keyed to the launch step."""

from __future__ import annotations

import math
import sqlite3

from traceml_ai.telemetry.envelope import TelemetryEnvelope

SAMPLER_NAME = "StepCommunicationSampler"
TABLE = "step_communication_samples"


def accepts_sampler(sampler: str | None) -> bool:
    return sampler == SAMPLER_NAME


def init_schema(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS step_communication_samples (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            observed_timestamp_unix_ns INTEGER NOT NULL,
            rank INTEGER,
            global_rank INTEGER,
            local_rank INTEGER,
            world_size INTEGER,
            local_world_size INTEGER,
            node_rank INTEGER,
            hostname TEXT,
            timestamp_unix_ns INTEGER,
            seq INTEGER,
            step INTEGER NOT NULL,
            communication_work_ms REAL,
            collective_count INTEGER NOT NULL,
            untimed_count INTEGER NOT NULL
        )
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_step_communication_step_rank
        ON step_communication_samples(step, global_rank)
    """)


def _integer(value: object) -> int | None:
    return value if type(value) is int and -(2**63) <= value < 2**63 else None


def build_rows(
    envelope: TelemetryEnvelope, observed_timestamp_unix_ns: int
) -> dict[str, list[tuple]]:
    meta = envelope.meta
    samples = envelope.tables.get("StepCommunicationTable")
    rows = []
    if not accepts_sampler(meta.sampler) or not isinstance(samples, list):
        return {TABLE: rows}

    for sample in samples:
        if not isinstance(sample, dict):
            continue
        step = _integer(sample.get("step"))
        count = _integer(sample.get("collective_count"))
        missing = _integer(sample.get("untimed_count"))
        if (
            step is None
            or count is None
            or missing is None
            or not 0 <= missing <= count
        ):
            continue
        work = sample.get("communication_work_ms")
        if (
            missing
            or type(work) not in (int, float)
            or not 0 <= work < math.inf
        ):
            work = None
        rows.append(
            (
                observed_timestamp_unix_ns,
                meta.global_rank,
                meta.global_rank,
                meta.local_rank,
                meta.world_size,
                meta.local_world_size,
                meta.node_rank,
                meta.hostname,
                _integer(sample.get("timestamp_unix_ns")),
                _integer(sample.get("seq")),
                step,
                float(work) if work is not None else None,
                count,
                missing,
            )
        )
    return {TABLE: rows}


def insert_rows(
    conn: sqlite3.Connection, rows_by_table: dict[str, list[tuple]]
) -> None:
    rows = rows_by_table.get(TABLE)
    if rows:
        conn.executemany(
            """
            INSERT INTO step_communication_samples(
                observed_timestamp_unix_ns, rank, global_rank, local_rank,
                world_size, local_world_size, node_rank, hostname,
                timestamp_unix_ns, seq, step, communication_work_ms,
                collective_count, untimed_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
            rows,
        )
