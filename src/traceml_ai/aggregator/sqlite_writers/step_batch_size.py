# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""SQLite projection writer for StepBatchSizeSampler.

Projects TraceML StepBatchSizeSampler payloads into ``step_batch_size_samples``
with one row per (global rank, step).
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any, Dict, Optional

from traceml_ai.telemetry.envelope import TelemetryEnvelope, TelemetryMeta

SAMPLER_NAME = "StepBatchSizeSampler"


def _optional_int(value: Any) -> Optional[int]:
    """Best-effort integer coercion for telemetry identity fields."""
    try:
        return int(value) if value is not None else None
    except Exception:
        return None


def _strict_int(value: Any) -> Optional[int]:
    """Coerce integer payload fields while rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return int(value)


def _optional_str(value: Any) -> Optional[str]:
    """Best-effort string coercion for telemetry identity fields."""
    if value is None:
        return None
    try:
        return str(value)
    except Exception:
        return None


@dataclass(frozen=True)
class StepBatchSizePayloadIdentity:
    """Distributed identity stored with projected batch-size telemetry."""

    legacy_rank: Optional[int]
    global_rank: Optional[int]
    local_rank: Optional[int]
    world_size: Optional[int]
    local_world_size: Optional[int]
    node_rank: Optional[int]
    hostname: Optional[str]


def _payload_identity(meta: TelemetryMeta) -> StepBatchSizePayloadIdentity:
    """Return storage identity for one StepBatchSizeSampler payload."""
    global_rank = _optional_int(meta.global_rank)

    return StepBatchSizePayloadIdentity(
        legacy_rank=global_rank,
        global_rank=global_rank,
        local_rank=_optional_int(meta.local_rank),
        world_size=_optional_int(meta.world_size),
        local_world_size=_optional_int(meta.local_world_size),
        node_rank=_optional_int(meta.node_rank),
        hostname=_optional_str(meta.hostname),
    )


def _ensure_column(
    conn: sqlite3.Connection,
    *,
    table: str,
    column: str,
    definition: str,
) -> None:
    """Add one nullable projection column when upgrading an existing DB."""
    existing = {
        str(row[1])
        for row in conn.execute(f"PRAGMA table_info({table});").fetchall()
    }
    if column not in existing:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition};")


def accepts_sampler(sampler: Optional[str]) -> bool:
    """Return True if this projection writer handles the given sampler."""
    return sampler == SAMPLER_NAME


def init_schema(conn: sqlite3.Connection) -> None:
    """Create query-friendly projection table for StepBatchSizeSampler."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS step_batch_size_samples (
            id                          INTEGER PRIMARY KEY AUTOINCREMENT,
            observed_timestamp_unix_ns  INTEGER NOT NULL,
            rank                        INTEGER,
            global_rank                 INTEGER,
            local_rank                  INTEGER,
            world_size                  INTEGER,
            local_world_size            INTEGER,
            node_rank                   INTEGER,
            hostname                    TEXT,
            timestamp_unix_ns           INTEGER,
            seq                         INTEGER,
            step                        INTEGER,
            batch_bytes                 INTEGER,
            n_batches                   INTEGER
        );
        """)
    for column, definition in (
        ("global_rank", "INTEGER"),
        ("local_rank", "INTEGER"),
        ("world_size", "INTEGER"),
        ("local_world_size", "INTEGER"),
        ("node_rank", "INTEGER"),
        ("hostname", "TEXT"),
    ):
        _ensure_column(
            conn,
            table="step_batch_size_samples",
            column=column,
            definition=definition,
        )
    conn.execute("""
        CREATE INDEX IF NOT EXISTS
        idx_step_batch_size_samples_rank_step_timestamp
        ON step_batch_size_samples(rank, step, timestamp_unix_ns, id);
        """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_step_batch_size_samples_step_rank
        ON step_batch_size_samples(step, rank, id);
        """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS
        idx_step_batch_size_samples_global_rank_step_timestamp
        ON step_batch_size_samples(global_rank, step, timestamp_unix_ns, id);
        """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_step_batch_size_samples_step_global_rank
        ON step_batch_size_samples(step, global_rank, id);
        """)


def build_rows(
    envelope: TelemetryEnvelope,
    observed_timestamp_unix_ns: int,
) -> Dict[str, list[tuple]]:
    """Build SQLite projection rows from one StepBatchSizeSampler payload."""
    out: Dict[str, list[tuple]] = {
        "step_batch_size_samples": [],
    }

    if not accepts_sampler(envelope.meta.sampler):
        return out

    identity = _payload_identity(envelope.meta)

    tables = envelope.tables
    if not isinstance(tables, dict):
        return out

    for rows in tables.values():
        if not isinstance(rows, list):
            continue

        for row in rows:
            if not isinstance(row, dict):
                continue

            timestamp_unix_ns = row.get("timestamp_unix_ns")
            if not (
                type(timestamp_unix_ns) is int
                and -(2**63) <= timestamp_unix_ns < 2**63
            ):
                timestamp_unix_ns = None

            seq = _strict_int(row.get("seq"))
            step = _strict_int(row.get("step"))
            batch_bytes_raw = _strict_int(row.get("batch_bytes"))
            batch_bytes = (
                batch_bytes_raw
                if batch_bytes_raw is not None and batch_bytes_raw >= 0
                else None
            )
            n_batches_raw = _strict_int(row.get("n_batches"))
            n_batches = (
                n_batches_raw
                if n_batches_raw is not None and n_batches_raw >= 0
                else None
            )

            out["step_batch_size_samples"].append(
                (
                    observed_timestamp_unix_ns,
                    identity.legacy_rank,
                    identity.global_rank,
                    identity.local_rank,
                    identity.world_size,
                    identity.local_world_size,
                    identity.node_rank,
                    identity.hostname,
                    timestamp_unix_ns,
                    seq,
                    step,
                    batch_bytes,
                    n_batches,
                )
            )

    return out


def insert_rows(
    conn: sqlite3.Connection, rows_by_table: Dict[str, list[tuple]]
) -> None:
    """Insert batch-size projection rows into SQLite."""
    rows = rows_by_table.get("step_batch_size_samples", [])
    if rows:
        conn.executemany(
            """
            INSERT INTO step_batch_size_samples(
                observed_timestamp_unix_ns,
                rank,
                global_rank,
                local_rank,
                world_size,
                local_world_size,
                node_rank,
                hostname,
                timestamp_unix_ns,
                seq,
                step,
                batch_bytes,
                n_batches
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            rows,
        )
