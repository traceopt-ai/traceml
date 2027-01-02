# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""SQLite projection writer for DataLoaderConfigSampler.

The table stores a few small rank-scoped rows, one per distinct DataLoader
configuration. Like the runtime environment, it is excluded from retention
pruning because each row is sent only once.
"""

from __future__ import annotations

import sqlite3
from typing import Dict, Optional

from traceml_ai.aggregator.sqlite_writers.runtime_environment import (
    _optional_bool_int,
    _optional_int,
    _optional_str,
    _payload_identity,
)
from traceml_ai.telemetry.envelope import TelemetryEnvelope

SAMPLER_NAME = "DataLoaderConfigSampler"
TABLE_NAME = "DataLoaderConfigTable"


def accepts_sampler(sampler: Optional[str]) -> bool:
    """Return True if this projection writer handles the given sampler."""
    return sampler == SAMPLER_NAME


def init_schema(conn: sqlite3.Connection) -> None:
    """Create the query-friendly DataLoader configuration table."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS dataloader_config (
            id                         INTEGER PRIMARY KEY AUTOINCREMENT,
            observed_timestamp_unix_ns INTEGER NOT NULL,
            rank                       INTEGER,
            global_rank                INTEGER,
            local_rank                 INTEGER,
            world_size                 INTEGER,
            local_world_size           INTEGER,
            node_rank                  INTEGER,
            hostname                   TEXT,
            pid                        INTEGER,
            timestamp_unix_ns          INTEGER,
            seq                        INTEGER,
            step_at_capture            INTEGER,
            batch_size                 INTEGER,
            num_workers                INTEGER,
            pin_memory                 INTEGER,
            persistent_workers         INTEGER,
            prefetch_factor            INTEGER,
            sampler_type               TEXT,
            batch_sampler_type         TEXT
        );
        """)


def build_rows(
    envelope: TelemetryEnvelope,
    observed_timestamp_unix_ns: int,
) -> Dict[str, list[tuple]]:
    """Build SQLite rows from one decoded DataLoaderConfigSampler payload."""
    out: Dict[str, list[tuple]] = {"dataloader_config": []}

    if not accepts_sampler(envelope.meta.sampler):
        return out

    identity = _payload_identity(envelope.meta)
    tables = envelope.tables
    rows = tables.get(TABLE_NAME) if isinstance(tables, dict) else None
    if not isinstance(rows, list):
        return out
    for row in rows:
        if not isinstance(row, dict):
            continue
        out["dataloader_config"].append(
            (
                observed_timestamp_unix_ns,
                identity.legacy_rank,
                identity.global_rank,
                identity.local_rank,
                identity.world_size,
                identity.local_world_size,
                identity.node_rank,
                identity.hostname,
                identity.pid,
                _optional_int(row.get("timestamp_unix_ns")),
                _optional_int(row.get("seq")),
                _optional_int(row.get("step_at_capture")),
                _optional_int(row.get("batch_size")),
                _optional_int(row.get("num_workers")),
                _optional_bool_int(row.get("pin_memory")),
                _optional_bool_int(row.get("persistent_workers")),
                _optional_int(row.get("prefetch_factor")),
                _optional_str(row.get("sampler_type")),
                _optional_str(row.get("batch_sampler_type")),
            )
        )

    return out


def insert_rows(
    conn: sqlite3.Connection,
    rows_by_table: Dict[str, list[tuple]],
) -> None:
    """Insert DataLoader configuration projection rows into SQLite."""
    rows = rows_by_table.get("dataloader_config", [])
    if rows:
        conn.executemany(
            """
            INSERT INTO dataloader_config(
                observed_timestamp_unix_ns,
                rank,
                global_rank,
                local_rank,
                world_size,
                local_world_size,
                node_rank,
                hostname,
                pid,
                timestamp_unix_ns,
                seq,
                step_at_capture,
                batch_size,
                num_workers,
                pin_memory,
                persistent_workers,
                prefetch_factor,
                sampler_type,
                batch_sampler_type
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            rows,
        )
