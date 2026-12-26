# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""
Conservative trend heuristics for step-memory diagnostics.

This module focuses on low false positives:
- strong data sufficiency gates
- absolute + relative growth checks
- slope confirmation over long windows
- optional weak-recovery check (for fragmentation-like creep)

All functions never raise to callers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from traceml_ai.analytics.trends import TrendBand, compute_trend_evidence
from traceml_ai.diagnostics.common import apply_note_freshness
from traceml_ai.utils.formatting import fmt_mem_new

from .policy import StepMemoryDiagnosisThresholds


@dataclass(frozen=True)
class StepMemoryTrendHeuristics:
    """
    Conservative gates for creep detection.

    Notes
    -----
    - Thresholds are intentionally strict to reduce false positives.
    - Percent values are ratios (0.06 == 6%).
    """

    short_window: int = 100
    long_window: int = 400

    min_steps_for_creep: int = 800
    abs_delta_bytes_min: float = 512.0 * 1024.0 * 1024.0  # 512 MiB

    worst_trend_pct_min: float = 0.06
    median_trend_pct_min: float = 0.04

    worst_slope_pct_per_100_min: float = 0.015
    median_slope_pct_per_100_min: float = 0.010

    require_weak_recovery: bool = True
    weak_recovery_pullback_max: float = 0.02


DEFAULT_STEP_MEMORY_TREND_HEURISTICS = StepMemoryTrendHeuristics()


@dataclass(frozen=True)
class StepMemoryTrendEvidence:
    """
    Structured evidence for trend-based creep detection.
    """

    eligible: bool
    watch: bool
    confirmed: bool

    worst_trend_pct: Optional[float]
    median_trend_pct: Optional[float]

    worst_slope_pct_per_100: Optional[float]
    median_slope_pct_per_100: Optional[float]

    abs_delta_bytes: Optional[float]
    weak_recovery: Optional[bool]


@dataclass(frozen=True)
class StepMemoryWindowCreepEvidence:
    """
    Shared creep evidence for worst/median memory bands.

    The score is only a ranking signal between already-eligible metrics. The
    actual early/confirmed decisions come from the direction and absolute
    growth gates.
    """

    eligible: bool
    baseline_avg_bytes: Optional[float]
    mid_avg_bytes: Optional[float]
    recent_avg_bytes: Optional[float]
    overall_abs_delta_bytes: Optional[float]
    overall_worst_growth_pct: Optional[float]
    overall_median_growth_pct: Optional[float]
    trend_window_steps: Optional[int]
    avg_growth_bytes_per_step: Optional[float]
    early: bool
    confirmed: bool
    score: float
    observation_count: Optional[int] = None
    step_span: Optional[int] = None
    gap_count: Optional[int] = None


def evaluate_step_memory_creep(
    *,
    steps_used: int,
    worst_series_bytes: Sequence[float],
    median_series_bytes: Sequence[float],
    cfg: StepMemoryTrendHeuristics = DEFAULT_STEP_MEMORY_TREND_HEURISTICS,
) -> StepMemoryTrendEvidence:
    """
    Evaluate conservative creep signals from worst/median memory series.
    """
    try:
        worst = _as_non_negative_array(worst_series_bytes)
        median = _as_non_negative_array(median_series_bytes)

        long_n = max(2, int(cfg.long_window))
        short_n = max(1, min(int(cfg.short_window), long_n))

        enough_points = len(worst) >= long_n and len(median) >= long_n
        eligible = bool(
            enough_points and int(steps_used) >= int(cfg.min_steps_for_creep)
        )
        if not eligible:
            return StepMemoryTrendEvidence(
                eligible=False,
                watch=False,
                confirmed=False,
                worst_trend_pct=None,
                median_trend_pct=None,
                worst_slope_pct_per_100=None,
                median_slope_pct_per_100=None,
                abs_delta_bytes=None,
                weak_recovery=None,
            )

        worst_tail = worst[-long_n:]
        median_tail = median[-long_n:]

        worst_trend = _trend_pct(worst_tail, short_n=short_n)
        median_trend = _trend_pct(median_tail, short_n=short_n)

        worst_slope = _slope_pct_per_100(worst_tail)
        median_slope = _slope_pct_per_100(median_tail)

        abs_delta = float(worst_tail[-1] - worst_tail[0])

        weak_recovery = _weak_recovery(
            worst_tail, pullback_max=float(cfg.weak_recovery_pullback_max)
        )

        gate_abs = abs_delta >= float(cfg.abs_delta_bytes_min)
        gate_trend = (
            worst_trend is not None
            and median_trend is not None
            and worst_trend >= float(cfg.worst_trend_pct_min)
            and median_trend >= float(cfg.median_trend_pct_min)
        )
        gate_slope = (
            worst_slope is not None
            and median_slope is not None
            and worst_slope >= float(cfg.worst_slope_pct_per_100_min)
            and median_slope >= float(cfg.median_slope_pct_per_100_min)
        )

        if cfg.require_weak_recovery:
            gate_recovery = weak_recovery is True
        else:
            gate_recovery = True

        watch = bool(gate_abs and (gate_trend or gate_slope))
        confirmed = bool(
            gate_abs and gate_trend and gate_slope and gate_recovery
        )

        return StepMemoryTrendEvidence(
            eligible=True,
            watch=watch,
            confirmed=confirmed,
            worst_trend_pct=worst_trend,
            median_trend_pct=median_trend,
            worst_slope_pct_per_100=worst_slope,
            median_slope_pct_per_100=median_slope,
            abs_delta_bytes=abs_delta,
            weak_recovery=weak_recovery,
        )
    except Exception:
        return StepMemoryTrendEvidence(
            eligible=False,
            watch=False,
            confirmed=False,
            worst_trend_pct=None,
            median_trend_pct=None,
            worst_slope_pct_per_100=None,
            median_slope_pct_per_100=None,
            abs_delta_bytes=None,
            weak_recovery=None,
        )


def _band_slice_steps(values: Sequence[int], band: TrendBand) -> list[int]:
    """Slice step IDs with the exact index bounds used by trend bands."""
    n = len(values)
    if n <= 0:
        return []

    start = int(math.floor(n * float(band.start_frac)))
    end = int(math.ceil(n * float(band.end_frac)))

    start = max(0, min(start, n - 1))
    end = max(start + 1, min(end, n))
    return list(values[start:end])


def _aligned_trend_steps(
    steps: Optional[Sequence[int]],
    *,
    expected_len: int,
    thresholds: StepMemoryDiagnosisThresholds,
) -> Optional[list[int]]:
    """Validate strictly increasing step IDs and slice to the trend window."""
    if steps is None or len(steps) != expected_len:
        return None

    parsed: list[int] = []
    for raw in steps:
        if isinstance(raw, (bool, np.bool_)):
            return None
        if isinstance(raw, float) and not raw.is_integer():
            return None
        try:
            step = int(raw)
        except Exception:
            return None
        if parsed and step <= parsed[-1]:
            return None
        parsed.append(step)

    cfg = thresholds.trend
    if cfg.history_limit is not None and len(parsed) > int(cfg.history_limit):
        parsed = parsed[-int(cfg.history_limit) :]
    if len(parsed) < int(cfg.min_points):
        return None

    warmup_n = int(math.floor(len(parsed) * float(cfg.bands.warmup_frac)))
    stable_steps = parsed[warmup_n:] if warmup_n > 0 else parsed
    if len(stable_steps) < int(cfg.min_points):
        return None
    return stable_steps


def evaluate_step_memory_window_creep(
    *,
    worst_series_bytes: Sequence[float],
    median_series_bytes: Sequence[float],
    steps_used: int,
    thresholds: StepMemoryDiagnosisThresholds,
    steps: Optional[Sequence[int]] = None,
) -> StepMemoryWindowCreepEvidence:
    """
    Evaluate summary-window creep evidence for one memory metric.

    Both live and final-summary diagnosis use this helper so the direction
    gates and score formula cannot drift between paths.
    """
    if int(steps_used) < int(thresholds.min_steps_for_diag):
        return _empty_window_creep_evidence()

    worst = _as_non_negative_list(worst_series_bytes)
    median = _as_non_negative_list(median_series_bytes)

    worst_ev = compute_trend_evidence(worst, config=thresholds.trend)
    median_ev = compute_trend_evidence(median, config=thresholds.trend)
    if worst_ev is None or median_ev is None:
        return _empty_window_creep_evidence()

    abs_delta = float(worst_ev.delta_vs_baseline)
    worst_growth = worst_ev.delta_pct_vs_baseline
    median_growth = median_ev.delta_pct_vs_baseline

    direction_recent_mid = (
        worst_ev.delta_vs_mid > 0.0 and median_ev.delta_vs_mid > 0.0
    )
    direction_mid_base = (worst_ev.mid_avg > worst_ev.baseline_avg) and (
        median_ev.mid_avg > median_ev.baseline_avg
    )

    direction_ok = True
    if thresholds.require_recent_gt_mid:
        direction_ok = direction_ok and direction_recent_mid
    if thresholds.require_mid_ge_baseline:
        direction_ok = direction_ok and direction_mid_base

    early = bool(direction_ok and abs_delta > 0.0)
    confirmed = bool(
        direction_ok
        and abs_delta >= float(thresholds.creep_confirmed_delta_bytes)
    )

    score = (
        max(0.0, abs_delta)
        / max(1.0, float(thresholds.creep_score_delta_scale_bytes))
        + max(0.0, float(worst_growth or 0.0)) * 10.0
        + max(0.0, float(median_growth or 0.0)) * 6.0
    )

    stable_steps = _aligned_trend_steps(
        steps,
        expected_len=len(worst),
        thresholds=thresholds,
    )
    points_used = int(worst_ev.points_used)
    warmup_n = int(
        math.floor(points_used * float(thresholds.trend.bands.warmup_frac))
    )
    observation_count = max(0, points_used - warmup_n)
    step_span: Optional[int] = None
    gap_count: Optional[int] = None
    avg_growth_bytes_per_step: Optional[float] = None
    if stable_steps is not None:
        observation_count = len(stable_steps)
        step_span = int(stable_steps[-1] - stable_steps[0])
        gap_count = max(0, step_span + 1 - observation_count)
        baseline_steps = _band_slice_steps(
            stable_steps, thresholds.trend.bands.baseline
        )
        recent_steps = _band_slice_steps(
            stable_steps, thresholds.trend.bands.recent
        )
        if baseline_steps and recent_steps:
            baseline_center = sum(baseline_steps) / len(baseline_steps)
            recent_center = sum(recent_steps) / len(recent_steps)
            band_step_span = recent_center - baseline_center
            if band_step_span > 0.0:
                avg_growth_bytes_per_step = abs_delta / band_step_span

    return StepMemoryWindowCreepEvidence(
        eligible=True,
        baseline_avg_bytes=worst_ev.baseline_avg,
        mid_avg_bytes=worst_ev.mid_avg,
        recent_avg_bytes=worst_ev.recent_avg,
        overall_abs_delta_bytes=abs_delta,
        overall_worst_growth_pct=worst_growth,
        overall_median_growth_pct=median_growth,
        trend_window_steps=step_span,
        avg_growth_bytes_per_step=avg_growth_bytes_per_step,
        early=early,
        confirmed=confirmed,
        score=score,
        observation_count=observation_count,
        step_span=step_span,
        gap_count=gap_count,
    )


def format_step_memory_creep_note(
    *,
    metric: str,
    eligible: bool,
    early: bool,
    confirmed: bool,
    baseline_avg_bytes: Optional[float],
    recent_avg_bytes: Optional[float],
    overall_abs_delta_bytes: Optional[float],
    overall_worst_growth_pct: Optional[float],
    avg_growth_bytes_per_step: Optional[float],
    observation_count: Optional[int],
    step_span: Optional[int],
    gap_count: Optional[int],
    stale: bool = False,
) -> Optional[str]:
    """
    Format one canonical creep note from the triggering band evidence.

    Live CLI, dashboard, and final-summary diagnostics share this formatter so
    metric, trend bands, step-ID rate, observations/gaps, binary memory units,
    and freshness never drift across surfaces.
    """
    if not eligible or (not early and not confirmed):
        return None
    if overall_abs_delta_bytes is None or overall_abs_delta_bytes <= 0.0:
        return None

    metric_label = str(metric or "memory").replace("_", " ").strip()
    change_parts = [f"+{fmt_mem_new(abs(overall_abs_delta_bytes))}"]
    if overall_worst_growth_pct is not None:
        sign = "+" if overall_worst_growth_pct >= 0.0 else ""
        change_parts.append(f"{sign}{overall_worst_growth_pct * 100.0:.1f}%")
    if (
        avg_growth_bytes_per_step is not None
        and avg_growth_bytes_per_step > 0.0
    ):
        change_parts.append(f"~{fmt_mem_new(avg_growth_bytes_per_step)}/step")

    if baseline_avg_bytes is not None and recent_avg_bytes is not None:
        headline = (
            f"{metric_label}: {fmt_mem_new(baseline_avg_bytes)} -> "
            f"{fmt_mem_new(recent_avg_bytes)} ({', '.join(change_parts)})"
        )
    else:
        headline = f"{metric_label}: {', '.join(change_parts)}"

    if (
        observation_count is not None
        and step_span is not None
        and gap_count is not None
    ):
        span_noun = "step" if int(step_span) == 1 else "steps"
        gap_noun = "gap" if int(gap_count) == 1 else "gaps"
        window_part = (
            f"{int(observation_count)} obs, "
            f"span {int(step_span)} {span_noun}, "
            f"{int(gap_count)} {gap_noun}"
        )
        text = f"{headline}; {window_part}"
    elif observation_count is not None:
        text = f"{headline}; {int(observation_count)} obs, step span unknown"
    else:
        text = headline

    return apply_note_freshness(text, stale=stale)


def _empty_window_creep_evidence() -> StepMemoryWindowCreepEvidence:
    return StepMemoryWindowCreepEvidence(
        eligible=False,
        baseline_avg_bytes=None,
        mid_avg_bytes=None,
        recent_avg_bytes=None,
        overall_abs_delta_bytes=None,
        overall_worst_growth_pct=None,
        overall_median_growth_pct=None,
        trend_window_steps=None,
        avg_growth_bytes_per_step=None,
        early=False,
        confirmed=False,
        score=0.0,
        observation_count=None,
        step_span=None,
        gap_count=None,
    )


def _as_non_negative_array(values: Sequence[float]) -> np.ndarray:
    out = []
    for v in values:
        try:
            x = float(v)
        except Exception:
            x = 0.0
        if not np.isfinite(x):
            x = 0.0
        out.append(max(0.0, x))
    if not out:
        return np.asarray([], dtype=np.float64)
    return np.asarray(out, dtype=np.float64)


def _as_non_negative_list(values: Sequence[float]) -> list[float]:
    out = []
    for value in values:
        try:
            number = float(value)
        except Exception:
            number = 0.0
        if not np.isfinite(number):
            number = 0.0
        out.append(max(0.0, number))
    return out


def _trend_pct(arr: np.ndarray, *, short_n: int) -> Optional[float]:
    if arr.size < 2:
        return None
    n = arr.size
    short_n = max(1, min(int(short_n), n))
    short_avg = float(np.mean(arr[-short_n:]))
    long_avg = float(np.mean(arr))
    if long_avg <= 0.0:
        return None
    return (short_avg - long_avg) / long_avg


def _slope_pct_per_100(arr: np.ndarray) -> Optional[float]:
    if arr.size < 3:
        return None
    baseline = float(np.median(arr))
    if baseline <= 0.0:
        return None

    x = np.arange(arr.size, dtype=np.float64)
    try:
        slope, _ = np.polyfit(x, arr, deg=1)
    except Exception:
        return None
    return float((slope * 100.0) / baseline)


def _weak_recovery(arr: np.ndarray, *, pullback_max: float) -> Optional[bool]:
    if arr.size < 16:
        return None

    peak_idx = int(np.argmax(arr))
    if peak_idx >= arr.size - 4:
        return None

    peak = float(arr[peak_idx])
    if peak <= 0.0:
        return None

    post_min = float(np.min(arr[peak_idx:]))
    pullback = (peak - post_min) / peak
    return bool(pullback <= float(pullback_max))


__all__ = [
    "DEFAULT_STEP_MEMORY_TREND_HEURISTICS",
    "StepMemoryTrendEvidence",
    "StepMemoryTrendHeuristics",
    "StepMemoryWindowCreepEvidence",
    "evaluate_step_memory_creep",
    "evaluate_step_memory_window_creep",
    "format_step_memory_creep_note",
]
