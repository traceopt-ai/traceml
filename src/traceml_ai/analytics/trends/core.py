"""
Shared trend computation for TraceML metrics.

This module intentionally contains only generic time-series logic. Metric-
specific policies such as memory-creep thresholds should stay in the relevant
diagnostics module and consume the structured TrendEvidence returned here.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

from .schema import (
    DEFAULT_TREND_CONFIG,
    TrendBand,
    TrendComputationConfig,
    TrendEvidence,
)


def _finite_values(series: Sequence[float]) -> list[float]:
    out: list[float] = []
    for value in series:
        try:
            numeric = float(value)
        except Exception:
            continue
        if math.isfinite(numeric):
            out.append(numeric)
    return out


def _avg(values: Sequence[float]) -> float:
    return float(sum(values) / max(1, len(values)))


def _band_slice(
    values: Sequence[float],
    band: TrendBand,
    *,
    min_size: int = 1,
) -> list[float]:
    n = len(values)
    if n <= 0:
        return []

    start = int(math.floor(n * float(band.start_frac)))
    end = int(math.ceil(n * float(band.end_frac)))

    start = max(0, min(start, n - 1))
    end = max(start + 1, min(end, n))
    if end - start < min_size:
        end = min(n, start + min_size)
        start = max(0, end - min_size)
    return list(values[start:end])


def compute_trend_evidence(
    series: Sequence[float],
    *,
    config: TrendComputationConfig = DEFAULT_TREND_CONFIG,
) -> Optional[TrendEvidence]:
    """
    Compare earlier and recent averages in the caller's selected window.

    By default, each endpoint band covers 10% of finite observations, rounded
    up, with at least two observations per average. At the 10-point minimum,
    this compares the first two with the last two observations. The middle
    band retains its existing slicing for memory's direction checks.

    Window selection belongs to the caller; no warmup or history is trimmed
    here. This measures a band-to-band change, not continuous growth.
    """
    values = _finite_values(series)
    if len(values) < int(config.min_points):
        return None

    baseline_vals = _band_slice(values, config.bands.baseline, min_size=2)
    mid_vals = _band_slice(values, config.bands.mid)
    recent_vals = _band_slice(values, config.bands.recent, min_size=2)

    if not baseline_vals or not mid_vals or not recent_vals:
        return None

    baseline_avg = _avg(baseline_vals)
    mid_avg = _avg(mid_vals)
    recent_avg = _avg(recent_vals)

    delta_vs_baseline = recent_avg - baseline_avg
    delta_vs_mid = recent_avg - mid_avg

    pct_vs_baseline = (
        None
        if abs(baseline_avg) <= 1e-12
        else delta_vs_baseline / baseline_avg
    )
    pct_vs_mid = None if abs(mid_avg) <= 1e-12 else delta_vs_mid / mid_avg

    return TrendEvidence(
        points_used=len(values),
        baseline_avg=baseline_avg,
        mid_avg=mid_avg,
        recent_avg=recent_avg,
        delta_vs_baseline=delta_vs_baseline,
        delta_vs_mid=delta_vs_mid,
        delta_pct_vs_baseline=pct_vs_baseline,
        delta_pct_vs_mid=pct_vs_mid,
    )


def compute_trend_pct(
    series: Sequence[float],
    *,
    config: TrendComputationConfig = DEFAULT_TREND_CONFIG,
) -> Optional[float]:
    """
    Compatibility helper returning the canonical recent-vs-baseline percentage.
    """
    evidence = compute_trend_evidence(series, config=config)
    if evidence is None:
        return None
    return evidence.delta_pct_vs_baseline


def format_trend_pct(
    trend_pct: Optional[float],
    *,
    deadband_pct: float = DEFAULT_TREND_CONFIG.deadband_pct,
) -> str:
    """
    Format a trend ratio into a compact label.

    This remains renderer-friendly and backward-compatible with existing use.
    """
    if trend_pct is None:
        return "—"
    if abs(trend_pct) < float(deadband_pct):
        return f"~ {trend_pct * 100:+.1f}%"
    return f"{'↑' if trend_pct > 0 else '↓'} {trend_pct * 100:+.1f}%"
