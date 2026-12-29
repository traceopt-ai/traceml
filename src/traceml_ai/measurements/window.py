# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Select the numeric interval analyzed by a final report."""

from __future__ import annotations

import sqlite3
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
    or before it that every rank completed. Without one, the window selects no
    samples and has no anchor.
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

    if through_step is not None:
        # Steps are numbered from one and times are Unix times, so zeros
        # select nothing. The readers take missing bounds as unbounded.
        return AnalysisWindow(
            retention_s=retention,
            start_time_unix_ns=0,
            end_time_unix_ns=0,
            start_step=0,
            end_step=0,
        )

    bounds = _periodic_bounds(connection, retention_s=retention)
    if bounds is None:
        return AnalysisWindow(retention_s=retention)
    return AnalysisWindow(
        retention_s=retention,
        anchor="periodic_telemetry",
        start_time_unix_ns=bounds[0],
        end_time_unix_ns=bounds[1],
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

    recorded = max((int(row[1]) for row in rows if row[1]), default=len(rows))
    expected = max(expected_world_size or 0, recorded)
    last_steps = {int(row[0]): row[2] for row in rows}
    covered = {int(row[0]) for row in rows if row[3]}
    ranks = sorted(set(range(expected)) | set(last_steps))
    has_steps = window.anchor == "step_time"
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


def _periodic_bounds(
    connection: sqlite3.Connection,
    *,
    retention_s: float,
) -> Optional[tuple[int, int]]:
    """Return up-to-retention bounds from available System/Process samples."""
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
    return (
        max(
            min(values), end_time_unix_ns - round(retention_s * 1_000_000_000)
        ),
        end_time_unix_ns,
    )


__all__ = [
    "AnalysisWindow",
    "read_step_coverage",
    "resolve_analysis_window",
]
