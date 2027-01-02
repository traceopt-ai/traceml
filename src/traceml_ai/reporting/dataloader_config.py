# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Read the ``dataloader_config`` block of the final summary."""

from __future__ import annotations

import sqlite3
from typing import Any, Dict, List, Optional


def _optional_bool(value: Optional[int]) -> Optional[bool]:
    return None if value is None else bool(value)


def read_dataloader_config(
    conn: sqlite3.Connection,
    *,
    through_step: Optional[int] = None,
) -> Dict[str, Any]:
    """Return each rank's training DataLoader configurations, fail-open.

    ``through_step`` leaves out configurations first used by later steps.
    """
    try:
        rows = conn.execute(
            """
            SELECT global_rank, seq, step_at_capture, batch_size, num_workers,
                   pin_memory, persistent_workers, prefetch_factor,
                   sampler_type, batch_sampler_type
            FROM dataloader_config
            WHERE global_rank IS NOT NULL
              AND (?1 IS NULL OR step_at_capture <= ?1)
            ORDER BY global_rank, id;
            """,
            (through_step,),
        ).fetchall()
    except sqlite3.Error:
        return {"status": "unavailable", "ranks": {}}

    ranks: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        ranks.setdefault(str(row[0]), []).append(
            {
                "loader_index": row[1],
                "step_at_capture": row[2],
                "batch_size": row[3],
                "num_workers": row[4],
                "pin_memory": _optional_bool(row[5]),
                "persistent_workers": _optional_bool(row[6]),
                "prefetch_factor": row[7],
                "sampler_type": row[8],
                "batch_sampler_type": row[9],
            }
        )
    return {"status": "captured" if ranks else "not_observed", "ranks": ranks}


__all__ = ["read_dataloader_config"]
