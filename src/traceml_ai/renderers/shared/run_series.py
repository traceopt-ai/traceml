# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Shared recent window and statistics for dashboard resource metrics."""

from __future__ import annotations

import math
from typing import Iterable, Optional

# System overview and per-rank Process metrics share a duration across cadences.
RECENT_WINDOW_S = 60.0


def finite(value: Optional[float]) -> Optional[float]:
    """A usable number, or ``None``.

    NaN and the infinities survive every ordinary guard: ``nan <= 0`` is
    False, so a corrupt sample walks past a positivity check and only fails
    later, at an ``int()`` that cannot convert it. The house convention is
    to reject them at the boundary, as `renderers/step_time/renderer.py`
    and `diagnostics/system/policy.py` already do.
    """
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def mean(values: Iterable[Optional[float]]) -> Optional[float]:
    """Average available readings, leaving an unreported metric unset."""
    measured = [v for v in values if v is not None]
    return sum(measured) / len(measured) if measured else None


def maximum(values: Iterable[Optional[float]]) -> Optional[float]:
    """Highest available reading, including a measured zero."""
    return max((v for v in values if v is not None), default=None)


__all__ = ["RECENT_WINDOW_S", "finite", "maximum", "mean"]
