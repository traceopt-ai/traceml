# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Select the numeric interval analyzed by a final report."""

from __future__ import annotations

import sqlite3
import sys
from dataclasses import dataclass
from typing import Any, Optional

from traceml_ai.telemetry.retention import (
    DEFAULT_HISTORY_RETENTION_S,
    parse_history_retention,
)
from traceml_ai.utils.step_windows import (
    DEFAULT_WARMUP_STEPS,
    warmup_prefix_length,
)

# Largest world size step coverage takes from the samples. It lists every
# expected rank, so one corrupt value must not turn into a list of millions.
# The W&B exporter stops at the same number of ranks.
_MAX_RECORDED_WORLD_SIZE = 1024


@dataclass(frozen=True, slots=True)
class AnalysisWindow:
    """Step-derived time bounds shared by measured report sections."""

    retention_s: float
    anchor: Optional[str] = None
    start_time_unix_ns: Optional[int] = None
    end_time_unix_ns: Optional[int] = None
    start_step: Optional[int] = None
    end_step: Optional[int] = None
    warmup_steps_excluded: int = 0
    # True when the times only keep every System and Process sample out. The
    # readers need them, but they are not times to report.
    times_select_none: bool = False

    @property
    def duration_s(self) -> Optional[float]:
        if self.start_time_unix_ns is None or self.end_time_unix_ns is None:
            return None
        return max(0, self.end_time_unix_ns - self.start_time_unix_ns) / 1e9


def resolve_analysis_window(
    connection: sqlite3.Connection,
    *,
    retention_s: float = DEFAULT_HISTORY_RETENTION_S,
    warmup_steps: int = DEFAULT_WARMUP_STEPS,
    through_step: Optional[int] = None,
) -> AnalysisWindow:
    """Resolve one completed-step window, with a periodic-data fallback.

    Completed steps 1..``warmup_steps`` are left out, but the window always
    keeps at least one step. Completed steps are numbered from one, so these
    are the first steps of the process. When history retention has already
    removed them, or a resumed run set its counter past them, nothing is
    left out. The time bounds that System and Process use start at the end
    of the last left-out step, where the first kept step began, so with one
    step left out they are the same as without the exclusion.

    ``through_step`` drops later steps, so the window ends at the last step at
    or before it that every rank completed.
    """
    retention = parse_history_retention(retention_s)
    steps = _common_completed_steps(connection)
    if through_step is not None:
        steps = [item for item in steps if item[0] <= through_step]
    if steps:
        end_step, end_time_unix_ns = steps[-1]
        cutoff = end_time_unix_ns - round(retention * 1_000_000_000)
        selected = [item for item in steps if item[1] >= cutoff]
        start_time_unix_ns = selected[0][1]
        excluded = warmup_prefix_length(
            [step for step, _ in selected], warmup_steps=warmup_steps
        )
        if excluded:
            # The kept steps run from the end of the last left-out step.
            start_time_unix_ns = selected[excluded - 1][1]
        start_step = selected[excluded][0]
        return AnalysisWindow(
            retention_s=retention,
            anchor="step_time",
            start_time_unix_ns=start_time_unix_ns,
            end_time_unix_ns=end_time_unix_ns,
            start_step=start_step,
            end_step=end_step,
            warmup_steps_excluded=excluded,
        )

    bounds = _periodic_bounds(
        connection, retention_s=retention, through_step=through_step
    )
    if bounds is None:
        return AnalysisWindow(retention_s=retention, end_step=through_step)
    return AnalysisWindow(
        retention_s=retention,
        anchor="periodic_telemetry",
        start_time_unix_ns=bounds[0],
        end_time_unix_ns=bounds[1],
        # No shared step: still keep steps after the requested one out.
        end_step=through_step,
        times_select_none=bounds[2],
    )


def _common_completed_steps(
    connection: sqlite3.Connection,
) -> list[tuple[int, int]]:
    """Return completed-step source times in Unix nanoseconds."""
    try:
        rows = connection.execute("""
            WITH deduplicated AS (
                SELECT
                    COALESCE(global_rank, rank) AS rank_id,
                    world_size,
                    step,
                    timestamp_unix_ns,
                    ROW_NUMBER() OVER (
                        PARTITION BY COALESCE(global_rank, rank), step
                        ORDER BY id DESC
                    ) AS duplicate_row
                FROM step_time_samples
                WHERE COALESCE(global_rank, rank) IS NOT NULL
                  AND step IS NOT NULL
                  AND timestamp_unix_ns IS NOT NULL
                  AND events_json IS NOT NULL
                  AND events_json != ''
            ),
            rank_count AS (
                SELECT COALESCE(
                    MAX(CASE WHEN world_size > 0 THEN world_size END),
                    COUNT(DISTINCT rank_id)
                ) AS value
                FROM deduplicated
                WHERE duplicate_row = 1
            )
            SELECT step, MAX(timestamp_unix_ns)
            FROM deduplicated, rank_count
            WHERE duplicate_row = 1
            GROUP BY step
            HAVING COUNT(DISTINCT rank_id) = rank_count.value
            ORDER BY step ASC;
            """).fetchall()
    except sqlite3.Error:
        return []
    return [(int(row[0]), int(row[1])) for row in rows]


def read_step_coverage(
    connection: sqlite3.Connection,
    window: AnalysisWindow,
    *,
    through_step: int,
    expected_world_size: Optional[int] = None,
) -> dict[str, Any]:
    """
    Report which ranks completed ``through_step`` and which steps were used.

    ``expected_world_size`` is the launched rank count. ``traceml serve``
    assumes one rank when it is not told, so a larger world size recorded with
    the samples wins. The number of ranks seen stands in for a missing one.
    """
    try:
        rows = connection.execute(
            """
            SELECT
                COALESCE(global_rank, rank) AS rank_id,
                MAX(CASE WHEN world_size BETWEEN 1 AND ? THEN world_size END),
                MAX(CASE WHEN step <= ? THEN step END),
                MAX(step = ?)
            FROM step_time_samples
            WHERE COALESCE(global_rank, rank) IS NOT NULL
              AND step IS NOT NULL
              AND timestamp_unix_ns IS NOT NULL
              AND events_json IS NOT NULL
              AND events_json != ''
            GROUP BY rank_id
            ORDER BY rank_id;
            """,
            (_MAX_RECORDED_WORLD_SIZE, through_step, through_step),
        ).fetchall()
    except sqlite3.Error as exc:
        _report_read_failure("step coverage", exc)
        rows = []

    recorded = max((int(row[1]) for row in rows if row[1]), default=len(rows))
    expected = max(expected_world_size or 0, recorded)
    last_steps = {int(row[0]): row[2] for row in rows}
    covered = {int(row[0]) for row in rows if row[3]}
    ranks = sorted(set(range(expected)) | set(last_steps))
    has_steps = window.start_step is not None
    return {
        "requested_step": through_step,
        "complete": bool(ranks)
        and has_steps
        and window.end_step == through_step
        and covered.issuperset(ranks),
        "included_start_step": window.start_step if has_steps else None,
        "included_end_step": window.end_step if has_steps else None,
        "expected_ranks": expected,
        "ranks": [
            {
                "global_rank": rank,
                "covered": rank in covered,
                "last_step": last_steps.get(rank),
            }
            for rank in ranks
        ],
    }


def _report_read_failure(what: str, exc: Exception) -> None:
    """Name a failed read on stderr without ever raising."""
    try:
        print(
            f"[TraceML] WARNING: could not read {what} ({exc})",
            file=sys.stderr,
        )
    except Exception:
        pass


def _requested_step_bounds(
    connection: sqlite3.Connection,
    through_step: int,
) -> Optional[tuple[Optional[int], Optional[int]]]:
    """
    Return the times that bound periodic samples for a requested step.

    The end is the earliest time that a rank with a later step recorded
    finished its last step up to ``through_step``. A rank that finished
    earlier, with no later step recorded yet, can still have samples from after
    its own finish. The end is None while no rank has a later step recorded.
    The whole result is None when no such time is known.
    """
    try:
        rows = connection.execute(
            """
            SELECT
                MIN(CASE WHEN step <= ? THEN timestamp_unix_ns END),
                MAX(CASE WHEN step <= ? THEN timestamp_unix_ns END),
                MAX(step > ?)
            FROM step_time_samples
            WHERE COALESCE(global_rank, rank) IS NOT NULL
              AND step IS NOT NULL
              AND timestamp_unix_ns IS NOT NULL
            GROUP BY COALESCE(global_rank, rank);
            """,
            (through_step, through_step, through_step),
        ).fetchall()
    except sqlite3.Error as exc:
        _report_read_failure("step times", exc)
        return None
    ends = [row[1] for row in rows if row[2]]
    if not rows or None in ends:
        return None
    if not ends:
        return None, None
    return min(row[0] for row in rows if row[0] is not None), min(ends)


def _periodic_bounds(
    connection: sqlite3.Connection,
    *,
    retention_s: float,
    through_step: Optional[int] = None,
) -> Optional[tuple[int, int, bool]]:
    """
    Return up-to-retention bounds from available System/Process samples.

    With ``through_step``, later samples are left out. When the recorded
    steps cannot tell which samples are later, the bounds select none and the
    third value is True.
    """
    values: list[int] = []
    for table in ("system_samples", "process_samples"):
        try:
            row = connection.execute(
                f"SELECT MIN(timestamp_unix_ns), MAX(timestamp_unix_ns) FROM {table};"
            ).fetchone()
        except sqlite3.Error:
            continue
        if row and row[0] is not None and row[1] is not None:
            values.extend(row)
    if not values:
        return None
    end_time_unix_ns = max(values)
    if through_step is not None:
        step_bounds = _requested_step_bounds(connection, through_step)
        if step_bounds is None:
            before_samples = min(values) - 1
            return before_samples, before_samples, True
        first_step_ns, last_step_ns = step_bounds
        if first_step_ns is not None and last_step_ns is not None:
            values.append(first_step_ns)
            end_time_unix_ns = last_step_ns
    return (
        max(
            min(values), end_time_unix_ns - round(retention_s * 1_000_000_000)
        ),
        end_time_unix_ns,
        False,
    )


__all__ = [
    "AnalysisWindow",
    "read_step_coverage",
    "resolve_analysis_window",
]
