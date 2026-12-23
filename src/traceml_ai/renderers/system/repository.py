# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""SQLite reads for CLI and dashboard system telemetry."""

import sqlite3
from typing import Any, Dict, List, Optional, Tuple

# A row without a clock cannot be placed on a chart or counted toward a
# cadence. `timestamp_unix_ns` is nullable in the writer's schema, so this is a
# real state, not a defensive check: every time-series read requires it.
_HAS_CLOCK_SQL = "timestamp_unix_ns IS NOT NULL"


class SystemRepository:
    """
    Shared SQLite access helper for system telemetry compute.

    This class centralizes all SQLite reads used by both CLI and dashboard
    compute layers. It keeps the implementation simple and avoids duplicating
    query logic across files.

    Parameters
    ----------
    db_path:
        Path to the SQLite database file.
    node_rank:
        Optional node-rank filter. System telemetry is node-level, so filtered
        reads are restricted to this distributed node identity.

    Notes
    -----
    One short-lived connection per public compute call is preferred here:
    it keeps thread behavior simple and avoids long-lived SQLite state.
    """

    def __init__(
        self,
        db_path: str,
        node_rank: Optional[int] = None,
    ) -> None:
        self._db_path = str(db_path)
        self._node_rank = node_rank

    def connect(self) -> sqlite3.Connection:
        """
        Open a short-lived SQLite read connection.
        """
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def node_rank_filter(self) -> tuple[str, tuple]:
        """
        Return SQL WHERE fragment and bound params for node-rank filtering.
        """
        if self._node_rank is None:
            return "", ()
        return "WHERE node_rank = ?", (int(self._node_rank),)

    def fetch_latest_system_sample(
        self,
        conn: sqlite3.Connection,
    ) -> Optional[sqlite3.Row]:
        """
        Fetch the latest system sample for the configured node filter.
        """
        where_sql, params = self.node_rank_filter()
        sql = f"""
            SELECT *
            FROM system_samples
            {where_sql}
            ORDER BY id DESC
            LIMIT 1;
        """
        return conn.execute(sql, params).fetchone()

    def fetch_recent_system_samples(
        self,
        conn: sqlite3.Connection,
        limit: int,
        hostname: Optional[str] = None,
    ) -> List[sqlite3.Row]:
        """
        Fetch the most recent system samples in ascending time order.

        The inner query limits the read size first, then the outer query
        restores ascending order for downstream time-series compute.
        ``hostname`` narrows the window to one node: system telemetry is
        per machine, and a window that interleaves two hosts is not a
        series of anything.
        """
        where_sql, params = self.node_rank_filter()
        bound: List[Any] = list(params)
        if hostname is not None:
            # IS, not =: a NULL hostname must round-trip as NULL.
            where_sql = (
                f"{where_sql} AND hostname IS ?"
                if where_sql
                else "WHERE hostname IS ?"
            )
            bound.append(str(hostname))
        sql = f"""
            SELECT *
            FROM (
                SELECT *
                FROM system_samples
                {where_sql}
                {'AND' if where_sql else 'WHERE'} {_HAS_CLOCK_SQL}
                ORDER BY id DESC
                LIMIT ?
            )
            ORDER BY id ASC;
        """
        return conn.execute(sql, (*bound, int(limit))).fetchall()

    def fetch_overview_samples(
        self,
        conn: sqlite3.Connection,
        *,
        node_rank: Optional[int],
        hostname: Optional[str],
        window_s: float,
    ) -> List[sqlite3.Row]:
        """Read one host's trailing window, anchored to its newest sample."""
        scope = (node_rank, hostname)
        return conn.execute(
            """
            SELECT global_rank, seq, timestamp_unix_ns, cpu_percent,
                   ram_used_bytes, ram_total_bytes
            FROM system_samples
            WHERE node_rank IS ? AND hostname IS ?
              AND timestamp_unix_ns >= (
                  SELECT MAX(timestamp_unix_ns) FROM system_samples
                  WHERE node_rank IS ? AND hostname IS ?
              ) - ?
            ORDER BY timestamp_unix_ns, id
            """,
            (*scope, *scope, round(window_s * 1_000_000_000)),
        ).fetchall()

    def fetch_gpu_rows_for_sample(
        self,
        conn: sqlite3.Connection,
        *,
        global_rank: Optional[int],
        seq: Optional[int],
    ) -> List[sqlite3.Row]:
        """
        Fetch GPU rows for one exact system sample.

        Sample identity is matched by (global_rank, seq), which is unique for
        multi-node jobs because `seq` is monotonic within each worker.
        """
        if seq is None:
            return []

        if global_rank is None:
            sql = """
                SELECT *
                FROM system_gpu_samples
                WHERE global_rank IS NULL
                  AND seq = ?
                ORDER BY gpu_idx ASC;
            """
            params = (int(seq),)
        else:
            sql = """
                SELECT *
                FROM system_gpu_samples
                WHERE global_rank = ?
                  AND seq = ?
                ORDER BY gpu_idx ASC;
            """
            params = (int(global_rank), int(seq))

        return conn.execute(sql, params).fetchall()

    def fetch_gpu_rows_for_samples(
        self,
        conn: sqlite3.Connection,
        sample_keys: List[Tuple[Optional[int], int]],
    ) -> List[sqlite3.Row]:
        """
        Bulk-fetch GPU rows for many samples.

        Parameters
        ----------
        sample_keys:
            List of (global_rank, seq) keys identifying system samples.

        Returns
        -------
        list[sqlite3.Row]
            Matching rows from `system_gpu_samples`.

        Notes
        -----
        Two bindings per key must fit SQLite's legacy 999-variable limit
        even when a minute contains hundreds of high-frequency samples.
        """
        batch_size = 999 // 2
        rows = []
        for i in range(0, len(sample_keys), batch_size):
            batch = sample_keys[i : i + batch_size]
            rows.extend(self._fetch_gpu_batch(conn, batch))
        return rows

    @staticmethod
    def _fetch_gpu_batch(
        conn: sqlite3.Connection,
        sample_keys: List[Tuple[Optional[int], int]],
    ) -> List[sqlite3.Row]:
        non_null_global_rank_keys = [
            (int(global_rank), int(seq))
            for global_rank, seq in sample_keys
            if global_rank is not None
        ]
        null_global_rank_seqs = [
            int(seq) for global_rank, seq in sample_keys if global_rank is None
        ]

        clauses: List[str] = []
        params: List[Any] = []

        if non_null_global_rank_keys:
            pair_clause = ",".join("(?, ?)" for _ in non_null_global_rank_keys)
            clauses.append(f"(global_rank, seq) IN ({pair_clause})")
            for global_rank, seq in non_null_global_rank_keys:
                params.extend([global_rank, seq])

        if null_global_rank_seqs:
            seq_clause = ",".join("?" for _ in null_global_rank_seqs)
            clauses.append(f"(global_rank IS NULL AND seq IN ({seq_clause}))")
            params.extend(null_global_rank_seqs)

        if not clauses:
            return []

        sql = f"""
            SELECT *
            FROM system_gpu_samples
            WHERE {" OR ".join(clauses)}
            ORDER BY seq ASC, gpu_idx ASC;
        """
        return conn.execute(sql, tuple(params)).fetchall()

    @staticmethod
    def group_gpu_rows_by_global_rank_seq(
        rows: List[sqlite3.Row],
    ) -> Dict[Tuple[Optional[int], int], List[sqlite3.Row]]:
        """
        Group GPU rows by (global_rank, seq) for fast per-sample lookup.

        This avoids repeated scans of the GPU row list during dashboard compute.
        """
        out: Dict[Tuple[Optional[int], int], List[sqlite3.Row]] = {}
        for row in rows:
            seq = row["seq"]
            if seq is None:
                continue
            key = (row["global_rank"], int(seq))
            out.setdefault(key, []).append(row)
        return out
