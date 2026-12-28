# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Build trainer cards and timelines from the same recent per-rank samples."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import replace
from typing import Any, Deque, List, Optional, Sequence, Tuple

from traceml_ai.renderers.shared.freshness import CachedPayloadTTL
from traceml_ai.renderers.shared.run_series import maximum, mean

from .dashboard_models import (
    ChartSeries,
    ChartTrace,
    GpuSnapshot,
    MetricRollup,
    ProcessDashboardPayload,
    ProcessHistoryEntry,
    RankCoverage,
    RankSnapshot,
    TrainerMetrics,
    TrainerSample,
)
from .reporting import RankClock
from .reporting import opt_float as _opt_float
from .reporting import read_rank_clock
from .repository import ProcessRepository

# Committed history only. Trainer cards use the recent time window.
DASHBOARD_WINDOW = 100


def percentile(values: Sequence[Optional[float]], p: float) -> float:
    """Linear-interpolated percentile over the values that exist.

    Missing samples are dropped rather than read as zero: a rank that did
    not report is not a rank reporting nothing.
    """
    clean = sorted(v for v in values if v is not None)
    if not clean:
        return 0.0
    k = (len(clean) - 1) * p / 100.0
    low = int(k)
    high = min(low + 1, len(clean) - 1)
    if low == high:
        return float(clean[low])
    return float(clean[low] * (high - k) + clean[high] * (k - low))


def _gpu_reported(row: Any) -> bool:
    """Whether one row carries a usable GPU reading.

    ``gpu_available`` alone is not enough: a rank reports it as true while
    torch is still coming up, before any capacity is known.
    """
    try:
        if not row["gpu_available"]:
            return False
        total = _opt_float(row["gpu_mem_total_bytes"])
        return total is not None and total > 0
    except (KeyError, IndexError, TypeError):
        return False


def _cpu_capacity_of(row: Any) -> Optional[float]:
    """CPU as a share of the host's cores, not a sum across them.

    ``psutil`` reports process CPU summed over cores, so a healthy
    four-core rank reads 291%. Divided by the core count the number is
    bounded and comparable between ranks on different machines.
    """
    used = _opt_float(row["cpu_percent"])
    cores = _opt_float(row["cpu_logical_core_count"])
    if used is None or cores is None or cores <= 0:
        return None
    return used / cores


def _rank_metrics(samples: Sequence[TrainerSample]) -> TrainerMetrics:
    """Summarize one rank's recent samples. CUDA peaks can occur separately."""
    return TrainerMetrics(
        cpu_avg_percent=mean(s.cpu_percent for s in samples),
        ram_peak_bytes=maximum(s.ram_bytes for s in samples),
        gpu_allocated_peak_bytes=maximum(s.allocated_bytes for s in samples),
        gpu_reserved_peak_bytes=maximum(s.reserved_bytes for s in samples),
    )


def _trainer_metrics(ranks: Sequence[TrainerMetrics]) -> TrainerMetrics:
    """Give each reporting rank equal CPU weight, even at different cadences."""
    return TrainerMetrics(
        cpu_avg_percent=mean(rank.cpu_avg_percent for rank in ranks),
        ram_peak_bytes=maximum(rank.ram_peak_bytes for rank in ranks),
        gpu_allocated_peak_bytes=maximum(
            rank.gpu_allocated_peak_bytes for rank in ranks
        ),
        gpu_reserved_peak_bytes=maximum(
            rank.gpu_reserved_peak_bytes for rank in ranks
        ),
    )


class ProcessDashboardComputer:
    """Advance the Process history and describe it.

    Parameters
    ----------
    db_path:
        Path to the SQLite database.
    dashboard_max_rows:
        Maximum retained rolling rows for UI history.
    stale_ttl_s:
        How long a cached payload may stand in for a failed read. This is
        a fallback for a broken READ, not a statement about whether the
        telemetry itself is current.
    """

    def __init__(
        self,
        db_path: str,
        dashboard_max_rows: int = 200,
        stale_ttl_s: Optional[float] = 30.0,
        sampler_interval_s: Optional[float] = None,
    ) -> None:
        self._db = ProcessRepository(db_path=db_path)
        # The configured cadence, used only until the ranks show their
        # real one. Freshness is then judged on what arrived.
        self._configured_interval_s = sampler_interval_s
        self._cache_ttl = CachedPayloadTTL(ttl_s=stale_ttl_s)
        self._dashboard_rollup: Deque[ProcessHistoryEntry] = deque(
            maxlen=max(1, int(dashboard_max_rows))
        )
        self._last_completed_seq: int = -1

        self._last_ok: Optional[ProcessDashboardPayload] = None
        self._last_ok_ts: float = 0.0
        self._stale_ttl_s: Optional[float] = (
            float(stale_ttl_s) if stale_ttl_s is not None else None
        )

    def compute(self) -> ProcessDashboardPayload:
        """Advance the history and return one payload for the card."""
        try:
            with self._db.connect() as conn:
                self._advance(conn)
                newest_timestamp_unix_ns = self._db.newest_timestamp_unix_ns(
                    conn
                )
                ranks = self._rank_snapshots(conn, newest_timestamp_unix_ns)
                out = self._build_payload(ranks)
        except Exception:
            return self._return_stale()

        self._last_ok = out
        self._last_ok_ts = time.time()
        return out

    # --- advancing -------------------------------------------------------
    def _advance(self, conn: Any) -> None:
        committed_upto = self._db.fetch_committed_seq(conn)
        if (
            committed_upto is None
            or committed_upto <= self._last_completed_seq
        ):
            return

        start_seq = self._last_completed_seq + 1
        end_seq = int(committed_upto)

        for row in self._db.fetch_seq_range_aggregates(
            conn, start_seq=start_seq, end_seq=end_seq
        ):
            self._dashboard_rollup.append(_entry_from_row(row))

        self._last_completed_seq = end_seq

    # --- per-rank facts --------------------------------------------------
    def _rank_snapshots(
        self,
        conn: Any,
        newest_timestamp_unix_ns: Optional[int],
    ) -> Tuple[RankSnapshot, ...]:
        """Every rank's own state, read on its own clock.

        The per-rank read and the freshness verdict live in
        ``reporting.read_rank_clock``, shared with the terminal so both
        surfaces judge a rank identically.
        """
        clock = read_rank_clock(
            self._db,
            conn,
            newest_timestamp_unix_ns=newest_timestamp_unix_ns,
            configured_interval_s=self._configured_interval_s,
        )
        return tuple(
            self._snapshot_for(
                rank_id,
                clock.by_rank.get(rank_id, []),
                clock.newest_by_rank[rank_id],
                clock=clock,
            )
            for rank_id in sorted(clock.newest_by_rank)
        )

    def _snapshot_for(
        self,
        rank_id: int,
        rows: List[Any],
        newest_row: Any,
        *,
        clock: RankClock,
    ) -> RankSnapshot:
        # A worker can restart and reset its sequence counter within the window.
        rows = sorted(
            rows, key=lambda r: _optional_int(r["timestamp_unix_ns"]) or 0
        )

        # Teardown can clear CUDA fields. Keep the last known device, leaving
        # gaps in the timeline wherever a sample has no usable reading.
        newest_gpu = None
        samples = []
        for row in rows:
            stamp = _optional_int(row["timestamp_unix_ns"])
            gpu = _gpu_reported(row)
            if gpu:
                newest_gpu = row
            samples.append(
                TrainerSample(
                    timestamp=stamp / 1e9 if stamp is not None else None,
                    cpu_percent=_cpu_capacity_of(row),
                    ram_bytes=_opt_float(row["ram_used_bytes"]),
                    allocated_bytes=(
                        _opt_float(row["gpu_mem_used_bytes"]) if gpu else None
                    ),
                    reserved_bytes=(
                        _opt_float(row["gpu_mem_reserved_bytes"])
                        if gpu
                        else None
                    ),
                )
            )

        reporting = clock.reporting_of(rank_id)

        return RankSnapshot(
            global_rank=rank_id,
            samples=tuple(samples),
            metrics=_rank_metrics(samples),
            ram_total_bytes=_opt_float(newest_row["ram_total_bytes"]),
            gpu_total_bytes=(
                _opt_float(newest_gpu["gpu_mem_total_bytes"])
                if newest_gpu is not None
                else None
            ),
            age_s=reporting.age_s,
            freshness=reporting.freshness,
        )

    # --- describing ------------------------------------------------------
    def _build_payload(
        self, ranks: Tuple[RankSnapshot, ...] = ()
    ) -> ProcessDashboardPayload:
        live = tuple(r for r in ranks if r.freshness == "fresh")
        stale = tuple(r for r in ranks if r.freshness == "stale")
        # Aggregates describe the ranks that are still reporting; a rank
        # that stopped is kept in `ranks` with its age so the card can say
        # it stopped, but it does not drag a headline with it. A rank whose
        # age is unknown stays in the aggregate: a missing timestamp is not
        # evidence that it died, and dropping it would discard a real
        # reading on the strength of a clock problem.
        reporting = tuple(r for r in ranks if r.freshness != "stale")
        aggregate_over = reporting or ranks
        coverage = RankCoverage(
            total=len(ranks),
            live=len(live),
            stale=len(stale),
            unknown=len(ranks) - len(live) - len(stale),
        )

        payload = ProcessDashboardPayload(
            ranks=ranks,
            coverage=coverage,
            metrics=_trainer_metrics([r.metrics for r in aggregate_over]),
        )

        window = tuple(self._dashboard_rollup)[-DASHBOARD_WINDOW:]
        if not window:
            return payload
        latest = window[-1]

        cpu_values = [e.cpu_percent_max for e in window]
        ram_values = [e.ram_used_bytes_max for e in window]
        gpu_values = [e.gpu.used_bytes for e in window if e.gpu is not None]

        return replace(
            payload,
            history=window,
            window_len=len(window),
            cpu=MetricRollup(
                now=cpu_values[-1],
                p50=percentile(cpu_values, 50),
                p95=percentile(cpu_values, 95),
            ),
            ram=MetricRollup(
                now=ram_values[-1],
                p95=percentile(ram_values, 95),
                total=latest.ram_total_bytes,
            ),
            gpu=(
                MetricRollup(
                    now=gpu_values[-1] if gpu_values else 0.0,
                    p95=percentile(gpu_values, 95) if gpu_values else 0.0,
                    total=(
                        latest.gpu.total_bytes
                        if latest.gpu is not None
                        else None
                    ),
                )
                if latest.gpu is not None
                else None
            ),
            gpu_used_imbalance_bytes=(
                latest.gpu.used_imbalance_bytes
                if latest.gpu is not None
                else None
            ),
            chart=_build_chart(window),
        )

    def _return_stale(self) -> ProcessDashboardPayload:
        """Reuse the last good payload while a read keeps failing.

        This is about the READ, not the run: it says the database could
        not be queried just now, never that the ranks are still healthy.
        """
        now = time.time()
        if self._last_ok is not None and self._cache_ttl.may_reuse(
            now - self._last_ok_ts
        ):
            return self._last_ok
        return ProcessDashboardPayload()


def _optional_int(value: Any) -> Optional[int]:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _entry_from_row(row: Any) -> ProcessHistoryEntry:
    """One aggregated row, typed.

    The GPU block is built only when the query found a candidate rank, so
    a CPU-only step carries ``None`` rather than a set of absent keys.
    """
    gpu: Optional[GpuSnapshot] = None
    if row["gpu_used"] is not None:
        gpu = GpuSnapshot(
            used_bytes=float(row["gpu_used"] or 0.0),
            total_bytes=float(row["gpu_total"] or 0.0),
            headroom_bytes=float(row["gpu_headroom"] or 0.0),
            rank=(
                int(row["gpu_rank"]) if row["gpu_rank"] is not None else None
            ),
            used_imbalance_bytes=(
                float(row["gpu_used_imbalance"])
                if row["gpu_used_imbalance"] is not None
                else 0.0
            ),
        )

    timestamp_unix_ns = _optional_int(row["timestamp_unix_ns"])
    return ProcessHistoryEntry(
        seq=int(row["seq"]),
        ts=(
            timestamp_unix_ns / 1_000_000_000
            if timestamp_unix_ns is not None
            else None
        ),
        cpu_percent_max=float(row["cpu_max"] or 0.0),
        ram_used_bytes_max=float(row["ram_used_max"] or 0.0),
        ram_total_bytes=float(row["ram_total"] or 0.0),
        gpu=gpu,
    )


def _build_chart(window: Sequence[ProcessHistoryEntry]) -> ChartSeries:
    """Both traces as a share of their own denominator.

    A share of capacity is what the metric means, so it is computed here.
    The axis, the colours and the tick labels are the card's business.
    """
    timestamps: Tuple[Optional[float], ...] = tuple(e.ts for e in window)

    ram_total = max(float(window[-1].ram_total_bytes or 0.0), 1.0)
    ram = ChartTrace(
        label="RAM",
        timestamps=timestamps,
        values=tuple(
            (e.ram_used_bytes_max / ram_total) * 100.0 for e in window
        ),
    )

    gpu_trace: Optional[ChartTrace] = None
    latest_gpu = window[-1].gpu
    if latest_gpu is not None and latest_gpu.total_bytes:
        gpu_total = max(float(latest_gpu.total_bytes), 1.0)
        stamps: List[Optional[float]] = []
        values: List[float] = []
        for entry in window:
            if entry.gpu is None:
                continue
            stamps.append(entry.ts)
            values.append((entry.gpu.used_bytes / gpu_total) * 100.0)
        gpu_trace = ChartTrace(
            label="GPU mem",
            timestamps=tuple(stamps),
            values=tuple(values),
        )

    return ChartSeries(ram_percent=ram, gpu_percent=gpu_trace)


__all__ = [
    "DASHBOARD_WINDOW",
    "ProcessDashboardComputer",
    "percentile",
]
