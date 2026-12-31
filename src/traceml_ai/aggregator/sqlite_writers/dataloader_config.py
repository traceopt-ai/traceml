# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""SQLite projection writer for DataLoaderConfigSampler."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any, Dict, Optional

from traceml_ai.telemetry.envelope import TelemetryEnvelope, TelemetryMeta

SAMPLER_NAME = "DataLoaderConfigSampler"
TABLE_NAME = "DataLoaderConfigTable"


def _optional_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except Exception:
        return None


def _optional_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except Exception:
        return None


def _optional_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _optional_bool_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    return 1 if bool(value) else 0


@dataclass(frozen=True)
class DataLoaderConfigPayloadIdentity:
    """Rank and process identity columns stored with each row."""

    legacy_rank: Optional[int]
    global_rank: Optional[int]
    local_rank: Optional[int]
    world_size: Optional[int]
    local_world_size: Optional[int]
    node_rank: Optional[int]
    hostname: Optional[str]
    pid: Optional[int]


def _payload_identity(meta: TelemetryMeta) -> DataLoaderConfigPayloadIdentity:
    global_rank = _optional_int(meta.global_rank)
    return DataLoaderConfigPayloadIdentity(
        legacy_rank=global_rank,
        global_rank=global_rank,
        local_rank=_optional_int(meta.local_rank),
        world_size=_optional_int(meta.world_size),
        local_world_size=_optional_int(meta.local_world_size),
        node_rank=_optional_int(meta.node_rank),
        hostname=_optional_str(meta.hostname),
        pid=_optional_int(meta.pid),
    )


def accepts_sampler(sampler: Optional[str]) -> bool:
    """Return True if this projection writer handles the given sampler."""
    return sampler == SAMPLER_NAME


def init_schema(conn: sqlite3.Connection) -> None:
    """Create the query-friendly dataloader_config table."""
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
            loader_index               INTEGER,
            fingerprint                TEXT,
            step_at_capture            INTEGER,
            overflow_count             INTEGER,
            batch_size                 INTEGER,
            num_workers                INTEGER,
            pin_memory                 INTEGER,
            pin_memory_device          TEXT,
            persistent_workers         INTEGER,
            prefetch_factor            INTEGER,
            drop_last                  INTEGER,
            timeout                    REAL,
            multiprocessing_context    TEXT,
            sampler_type               TEXT,
            batch_sampler_type         TEXT,
            dataset_type               TEXT,
            dataset_len                INTEGER,
            is_iterable_dataset        INTEGER,
            custom_collate_fn          INTEGER,
            has_worker_init_fn         INTEGER
        );
        """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_dataloader_config_global_rank
        ON dataloader_config(global_rank, id);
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
    if not isinstance(tables, dict):
        return out

    rows = tables.get(TABLE_NAME)
    if not isinstance(rows, list):
        return out

    for row in rows:
        if not isinstance(row, dict):
            continue

        timestamp_unix_ns = row.get("timestamp_unix_ns")
        if not (
            type(timestamp_unix_ns) is int
            and -(2**63) <= timestamp_unix_ns < 2**63
        ):
            timestamp_unix_ns = None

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
                timestamp_unix_ns,
                _optional_int(row.get("seq")),
                _optional_int(row.get("loader_index")),
                _optional_str(row.get("fingerprint")),
                _optional_int(row.get("step_at_capture")),
                _optional_int(row.get("overflow_count")),
                _optional_int(row.get("batch_size")),
                _optional_int(row.get("num_workers")),
                _optional_bool_int(row.get("pin_memory")),
                _optional_str(row.get("pin_memory_device")),
                _optional_bool_int(row.get("persistent_workers")),
                _optional_int(row.get("prefetch_factor")),
                _optional_bool_int(row.get("drop_last")),
                _optional_float(row.get("timeout")),
                _optional_str(row.get("multiprocessing_context")),
                _optional_str(row.get("sampler_type")),
                _optional_str(row.get("batch_sampler_type")),
                _optional_str(row.get("dataset_type")),
                _optional_int(row.get("dataset_len")),
                _optional_bool_int(row.get("is_iterable_dataset")),
                _optional_bool_int(row.get("custom_collate_fn")),
                _optional_bool_int(row.get("has_worker_init_fn")),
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
                loader_index,
                fingerprint,
                step_at_capture,
                overflow_count,
                batch_size,
                num_workers,
                pin_memory,
                pin_memory_device,
                persistent_workers,
                prefetch_factor,
                drop_last,
                timeout,
                multiprocessing_context,
                sampler_type,
                batch_sampler_type,
                dataset_type,
                dataset_len,
                is_iterable_dataset,
                custom_collate_fn,
                has_worker_init_fn
            )
            VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?
            );
            """,
            rows,
        )
