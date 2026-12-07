# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Small helpers for step-indexed telemetry windows."""

from __future__ import annotations

from typing import Mapping, Optional, Sequence

# Step 1 usually includes one-off initialization such as compilation or autotuning.
DEFAULT_WARMUP_STEPS = 1


def warmup_prefix_length(
    steps: Sequence[int],
    *,
    warmup_steps: int = DEFAULT_WARMUP_STEPS,
) -> int:
    """Count leading startup step IDs, retaining at least one observation.

    Steps must be sorted. Match actual IDs 1..N, not the first N retained
    observations, so pruned and resumed windows keep their steady-state data.
    """
    excluded = 0
    while excluded < len(steps) - 1 and 1 <= steps[excluded] <= warmup_steps:
        excluded += 1
    return excluded


def common_suffix_steps(
    per_rank_steps: Mapping[int, Mapping[int, object]],
    max_rows: Optional[int] = None,
) -> list[int]:
    """Return the latest step ids present for every observed rank."""
    if not per_rank_steps:
        return []

    step_sets: list[set[int]] = []
    for step_map in per_rank_steps.values():
        if not step_map:
            return []
        step_sets.append(set(int(step) for step in step_map.keys()))

    common = set.intersection(*step_sets) if step_sets else set()
    if not common:
        return []

    steps = sorted(common)
    if max_rows is None:
        return steps
    return steps[-max(1, int(max_rows)) :]


__all__ = [
    "DEFAULT_WARMUP_STEPS",
    "warmup_prefix_length",
    "common_suffix_steps",
]
