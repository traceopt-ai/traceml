"""Prepared facts consumed by Step Time diagnosis rules.

The analyzer owns timing semantics and reusable statistics. This module adds
only diagnosis-specific interpretation, such as thresholded rank-straggler
evidence. It reads the typed :class:`StepTimeWindow` directly and never
reconstructs the historical rank/metric dictionary.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, Optional, Sequence

from traceml_ai.step_time.model import (
    StepTimeMetric,
    StepTimeRankFacts,
    StepTimeValues,
    StepTimeWindow,
)
from traceml_ai.utils.training_strategy import normalize_training_strategy

if TYPE_CHECKING:
    from .policy import DiagnosisThresholds


@dataclass(frozen=True)
class _RankStragglerPair:
    """Real culprit/victim ranks ordered by visible synchronization cost."""

    culprit_rank: int
    victim_rank: int
    culprit_value_ms: float
    victim_value_ms: float
    cost_ms: float


@dataclass(frozen=True)
class _RankStragglerEvidence:
    """Thresholded distributed-rank evidence shared by the rule set.

    The rank fields are ``None`` when no single rank carries enough of the
    summed gap, or when the named pair's window averages do not point the
    same way as the finding; the finding then names no rank.
    """

    kind: str
    status: str
    component: str
    metric: str
    phase: str
    score: float
    culprit_rank: Optional[int]
    victim_rank: Optional[int]
    visible_metric: str
    visible_culprit_ms: Optional[float]
    visible_victim_ms: Optional[float]
    visible_cost_ms: float
    step_time_ms: float
    component_excesses_ms: Dict[str, float]
    component_coverage: Dict[str, float]
    # Input wait and H2D components that reached the coverage threshold.
    transfer_causes: tuple[str, ...]
    component_culprit_ms: Optional[float]
    component_victim_ms: Optional[float]
    scorable_steps: int


@dataclass(frozen=True)
class _RankStragglerStep:
    """One scorable aligned step: its rank pair, gap, and excesses.

    ``component_excesses_ms`` omits a component that is not measured on
    both ranks of the pair, so it supplies no attribution evidence.
    """

    suspect_rank: int
    reference_rank: int
    gap_ms: float
    reference_time_ms: float
    component_excesses_ms: Dict[str, float]


@dataclass(frozen=True)
class StepTimeAnalysisContext:
    """Diagnosis-ready view over one canonical analyzed window."""

    thresholds: "DiagnosisThresholds"
    single_rank: bool
    steps_used: int
    overall_worst_rank: Optional[int]
    training_strategy: str

    step_metric: Optional[StepTimeMetric]
    input_wait_metric: Optional[StepTimeMetric]
    h2d_metric: Optional[StepTimeMetric]
    residual_metric: Optional[StepTimeMetric]

    residual_share: Optional[float]
    compute_share: Optional[float]
    input_bound_share: Optional[float]
    h2d_share: Optional[float]

    input_bound_skew: Optional[float]
    compute_skew: Optional[float]
    input_bound_worst_rank: Optional[int]
    diagnosis_clock: str
    input_wait_total: float
    traced_step_time_total: float
    step_time_total: float

    largest_compute: Optional[str]
    rank_straggler: Optional[_RankStragglerEvidence]
    # Upper-middle rank by Backward time (Forward + Backward for FSDP),
    # or rank 0 when there is no usable comparison.
    reference_rank: int
    missing_signals: tuple[str, ...] = ()
    signal_coverage: tuple[tuple[str, str], ...] = ()


def non_negative_finite(value: float) -> float:
    """Return a finite non-negative float, or zero for unusable input."""
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if not math.isfinite(out):
        return 0.0
    return max(0.0, out)


def _median(values: Sequence[float]) -> float:
    clean = sorted(non_negative_finite(value) for value in values)
    if not clean:
        return 0.0
    middle = len(clean) // 2
    if len(clean) % 2:
        return float(clean[middle])
    return float((clean[middle - 1] + clean[middle]) / 2.0)


def _rank_stats(
    values: Sequence[tuple[int, float]],
) -> tuple[float, float, Optional[int], float]:
    """Return median, worst, worst rank, and worst-minus-median."""
    if not values:
        return 0.0, 0.0, None, 0.0
    clean = tuple(
        (int(rank), non_negative_finite(value)) for rank, value in values
    )
    median = _median(tuple(value for _rank, value in clean))
    worst_rank, worst = max(clean, key=lambda item: (item[1], -item[0]))
    return median, worst, worst_rank, max(0.0, worst - median)


def metric_total(
    metric: Optional[StepTimeMetric],
    *,
    single_rank: bool,
) -> float:
    """Return the single-rank value or multi-rank mathematical median."""
    if metric is None:
        return 0.0
    value = metric.worst_total if single_rank else metric.median_total
    return non_negative_finite(value)


def metric_skew(
    metric: Optional[StepTimeMetric],
    *,
    single_rank: bool,
) -> Optional[float]:
    """Return cross-rank skew when at least two ranks measured a metric."""
    if metric is None or single_rank or metric.skew_pct is None:
        return None
    return non_negative_finite(metric.skew_pct)


def metric_worst_rank(
    metric: Optional[StepTimeMetric],
) -> Optional[int]:
    """Return the rank carrying one metric's worst value."""
    if metric is None or metric.worst_rank is None:
        return None
    try:
        return int(metric.worst_rank)
    except (TypeError, ValueError, OverflowError):
        return None


def _rank_straggler_pair(
    visible_values: Sequence[tuple[int, float]],
) -> Optional[_RankStragglerPair]:
    if len(visible_values) <= 1:
        return None
    ordered = sorted(
        (
            (int(rank), non_negative_finite(value))
            for rank, value in visible_values
        ),
        key=lambda item: (item[1], item[0]),
    )
    culprit_rank, culprit_value = ordered[0]
    victim_rank, victim_value = ordered[len(ordered) // 2]
    return _RankStragglerPair(
        culprit_rank=culprit_rank,
        victim_rank=victim_rank,
        culprit_value_ms=culprit_value,
        victim_value_ms=victim_value,
        cost_ms=max(0.0, victim_value - culprit_value),
    )


def _rank_value(facts: StepTimeRankFacts, metric: str) -> Optional[float]:
    return _measured(facts.average.value(metric))


def _visible_average(
    facts: StepTimeRankFacts, *, fsdp: bool
) -> Optional[float]:
    backward = _rank_value(facts, "backward")
    forward = _rank_value(facts, "forward") if fsdp else 0.0
    if backward is None or forward is None:
        return None
    return forward + backward


def _measured(value: Optional[float]) -> Optional[float]:
    if value is None or not math.isfinite(value):
        return None
    return non_negative_finite(value)


# Window-average metric that names each attributed component in the text.
_COMPONENT_METRICS: Dict[str, str] = {
    "input": "input_wait",
    "h2d": "h2d",
    "compute": "forward",
}


def _score_rank_straggler_step(
    values: Sequence[tuple[int, StepTimeValues]],
    *,
    fsdp: bool,
) -> Optional[_RankStragglerStep]:
    """Score one aligned step with the window's rank-pairing rule.

    Returns ``None`` when the step is not scorable: a rank lacks the visible
    metric, or the reference rank lacks a positive Step Time. A missing
    value is never read as a measured zero.
    """
    visible: list[tuple[int, float]] = []
    for rank, step_values in values:
        backward = _measured(step_values.backward_ms)
        forward = _measured(step_values.forward_ms) if fsdp else 0.0
        if backward is None or forward is None:
            return None
        visible.append((rank, forward + backward))
    pair = _rank_straggler_pair(visible)
    if pair is None:
        return None
    by_rank = dict(values)
    suspect = by_rank[pair.culprit_rank]
    reference = by_rank[pair.victim_rank]
    reference_time = _measured(reference.step_time_ms)
    if reference_time is None or reference_time <= 0.0:
        return None

    excesses: Dict[str, float] = {}
    for component, suspect_value, reference_value in (
        ("input", suspect.input_wait_ms, reference.input_wait_ms),
        ("h2d", suspect.h2d_ms, reference.h2d_ms),
    ):
        if suspect_value is not None and reference_value is not None:
            excesses[component] = max(
                0.0,
                non_negative_finite(suspect_value)
                - non_negative_finite(reference_value),
            )
    suspect_forward = _measured(suspect.forward_ms)
    reference_forward = _measured(reference.forward_ms)
    if fsdp:
        excesses["compute"] = 0.0
    elif suspect_forward is not None and reference_forward is not None:
        excesses["compute"] = (
            max(0.0, suspect_forward - reference_forward)
            if suspect_forward > 0.0 and reference_forward > 0.0
            else 0.0
        )
    return _RankStragglerStep(
        suspect_rank=pair.culprit_rank,
        reference_rank=pair.victim_rank,
        gap_ms=pair.cost_ms,
        reference_time_ms=reference_time,
        component_excesses_ms=excesses,
    )


def _rank_straggler_steps(
    cohort: Sequence[StepTimeRankFacts],
    *,
    fsdp: bool,
) -> tuple[_RankStragglerStep, ...]:
    """Score every step aligned on all cohort ranks, skipping unscorable."""
    by_step = [
        {step.step: step.values for step in facts.steps} for facts in cohort
    ]
    common = set(by_step[0]).intersection(*by_step[1:]) if by_step else set()
    scored = []
    for step in sorted(common):
        result = _score_rank_straggler_step(
            tuple(
                (facts.global_rank, steps[step])
                for facts, steps in zip(cohort, by_step)
            ),
            fsdp=fsdp,
        )
        if result is not None:
            scored.append(result)
    return tuple(scored)


def _average_pair_agrees(
    pair: _RankStragglerPair,
    suspect_rank: int,
    *,
    reference_time_ms: float,
    score_threshold: float,
) -> bool:
    """Return whether the window-average pair also reports ``suspect_rank``.

    With two ranks the average pair's suspect is always the rank with the
    larger gap share, so the pair must also reach the score threshold.
    """
    return (
        pair.culprit_rank == suspect_rank
        and pair.cost_ms / reference_time_ms >= score_threshold
    )


def _build_rank_straggler_evidence(
    window: StepTimeWindow,
    *,
    score_threshold: float,
    cause_coverage_threshold: float,
    culprit_gap_share_threshold: float,
    training_strategy: str,
) -> tuple[Optional[_RankStragglerEvidence], int, int]:
    """Return finding evidence, eligible rank count, and reference rank.

    The reference rank is the upper-median rank by window-average visible
    time. The score, cause, and named rank come from the aligned steps:
    each scorable step pairs its own ranks, and
    ``score = sum(gap) / sum(reference Step Time)``.
    """
    eligible = tuple(
        facts
        for rank in window.straggler_ranks
        if (facts := window.rank(rank)) is not None
    )
    if len(eligible) <= 1:
        return None, len(eligible), 0

    fsdp = training_strategy == "fsdp"
    pair = _rank_straggler_pair(
        tuple(
            (facts.global_rank, _visible_average(facts, fsdp=fsdp))
            for facts in eligible
        )
    )
    if pair is None:
        return None, len(eligible), 0

    by_rank = {facts.global_rank: facts for facts in eligible}
    average_step_time = _rank_value(by_rank[pair.victim_rank], "step_time")
    if average_step_time is None or average_step_time <= 0.0:
        return None, len(eligible), 0
    # The same rank represents the window even when no finding is emitted.
    reference_rank = pair.victim_rank

    steps = _rank_straggler_steps(eligible, fsdp=fsdp)
    total_gap = sum(step.gap_ms for step in steps)
    total_reference = sum(step.reference_time_ms for step in steps)
    if not steps or total_gap <= 0.0 or total_reference <= 0.0:
        return None, len(eligible), reference_rank
    score = total_gap / total_reference
    threshold = non_negative_finite(score_threshold)
    if score < threshold:
        return None, len(eligible), reference_rank

    # A rank is named only when it is the suspect on the steps carrying
    # enough of the summed gap, with no other rank tied for the top share.
    # Exact sums and a tolerance keep summation order from breaking a tie.
    gaps_by_rank: Dict[int, list[float]] = {}
    for step in steps:
        gaps_by_rank.setdefault(step.suspect_rank, []).append(step.gap_ms)
    gap_by_rank = {
        rank: math.fsum(gaps) for rank, gaps in gaps_by_rank.items()
    }
    top_gap = max(gap_by_rank.values())
    leaders = [
        rank for rank, gap in gap_by_rank.items() if math.isclose(gap, top_gap)
    ]
    share_min = non_negative_finite(culprit_gap_share_threshold)
    named_rank: Optional[int] = None
    if len(leaders) == 1 and top_gap / total_gap >= share_min:
        named_rank = leaders[0]
    if (
        named_rank is not None
        and len(eligible) == 2
        and not _average_pair_agrees(
            pair,
            named_rank,
            reference_time_ms=average_step_time,
            score_threshold=threshold,
        )
    ):
        named_rank = None

    # A step whose pair lacks a component adds no covered gap for it. The
    # component's mean excess is its covered gap over every scored step, so
    # it never exceeds the mean gap.
    component_excesses: Dict[str, float] = {}
    coverage: Dict[str, float] = {}
    for component in ("input", "h2d", "compute"):
        excesses = [
            (step.gap_ms, step.component_excesses_ms[component])
            for step in steps
            if component in step.component_excesses_ms
        ]
        if not excesses:
            continue
        covered = sum(min(gap, excess) for gap, excess in excesses)
        component_excesses[component] = covered / len(steps)
        coverage[component] = covered / total_gap
    coverage_min = non_negative_finite(cause_coverage_threshold)
    qualifying = [
        component
        for component, value in coverage.items()
        if value > 0.0 and value >= coverage_min
    ]
    # Input wait and H2D compete for the label; forward compute names the
    # cause only when neither of them does.
    transfer = [c for c in ("input", "h2d") if c in qualifying]
    if len(transfer) == 1:
        cause = transfer[0]
    elif not transfer and "compute" in qualifying:
        cause = "compute"
    else:
        cause = ""

    if cause == "input":
        kind, status, metric, phase = (
            "INPUT_STRAGGLER",
            "INPUT STRAGGLER",
            "input_wait",
            "input",
        )
    elif cause == "h2d":
        kind, status, metric, phase = (
            "H2D_STRAGGLER",
            "H2D STRAGGLER",
            "h2d",
            "h2d",
        )
    elif cause == "compute":
        kind, status, metric, phase = (
            "COMPUTE_STRAGGLER",
            "COMPUTE STRAGGLER",
            "forward",
            "forward",
        )
    else:
        cause = "sync_or_unattributed"
        kind, status, metric, phase = (
            "STRAGGLER",
            "STRAGGLER",
            "forward_backward" if fsdp else "backward",
            "sync",
        )

    culprit_rank: Optional[int] = None
    victim_rank: Optional[int] = None
    visible_culprit: Optional[float] = None
    visible_victim: Optional[float] = None
    component_culprit: Optional[float] = None
    component_victim: Optional[float] = None
    if named_rank is not None:
        culprit_rank = named_rank
        victim_rank = reference_rank
        if victim_rank == culprit_rank:
            # Fall back to the reference carrying the most of the named
            # rank's gap; a step's reference is never its own suspect.
            reference_gaps: Dict[int, float] = {}
            for step in steps:
                if step.suspect_rank == culprit_rank:
                    reference_gaps[step.reference_rank] = (
                        reference_gaps.get(step.reference_rank, 0.0)
                        + step.gap_ms
                    )
            victim_rank = min(
                reference_gaps,
                key=lambda rank: (-reference_gaps[rank], rank),
            )
        culprit = by_rank[culprit_rank]
        victim = by_rank[victim_rank]
        visible_culprit = _visible_average(culprit, fsdp=fsdp)
        visible_victim = _visible_average(victim, fsdp=fsdp)
        component_metric = _COMPONENT_METRICS.get(cause)
        if component_metric is None:
            component_culprit, component_victim = (
                visible_culprit,
                visible_victim,
            )
        else:
            component_culprit = _rank_value(culprit, component_metric)
            component_victim = _rank_value(victim, component_metric)
        # The printed window averages must point the same way as the
        # finding, or the pair does not represent the window: name no rank.
        if (
            visible_culprit is None
            or visible_victim is None
            or component_culprit is None
            or component_victim is None
            or visible_victim <= visible_culprit
            or (
                component_metric is not None
                and component_culprit <= component_victim
            )
        ):
            culprit_rank = victim_rank = None
            visible_culprit = visible_victim = None
            component_culprit = component_victim = None

    evidence = _RankStragglerEvidence(
        kind=kind,
        status=status,
        component=cause,
        metric=metric,
        phase=phase,
        score=score,
        culprit_rank=culprit_rank,
        victim_rank=victim_rank,
        visible_metric="forward_backward" if fsdp else "backward",
        visible_culprit_ms=visible_culprit,
        visible_victim_ms=visible_victim,
        # Means over the scorable steps; their ratio equals the score.
        visible_cost_ms=total_gap / len(steps),
        step_time_ms=total_reference / len(steps),
        component_excesses_ms=component_excesses,
        component_coverage=coverage,
        transfer_causes=tuple(transfer),
        component_culprit_ms=component_culprit,
        component_victim_ms=component_victim,
        scorable_steps=len(steps),
    )
    return evidence, len(eligible), reference_rank


def largest_compute_phase(
    window: StepTimeWindow,
) -> Optional[str]:
    """Pick the largest phase using the analyzer's coherent compute cohort."""
    cohort = tuple(
        facts
        for rank in window.compute_ranks
        if (facts := window.rank(rank)) is not None
    )
    if not cohort:
        return None
    candidates: list[tuple[float, str]] = []
    for label, key in (
        ("Forward", "forward"),
        ("Backward", "backward"),
        ("Optimizer", "optimizer_step"),
    ):
        median = _median(tuple(_rank_value(facts, key) for facts in cohort))
        if median > 0.0:
            candidates.append((median, label))
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


_MISSING_SIGNAL_ORDER: tuple[str, ...] = (
    "input_wait",
    "forward",
    "backward",
    "optimizer_step",
    "traced_step_time",
)


def _missing_signal_facts(
    window: StepTimeWindow,
    *,
    input_share: Optional[float],
    compute_share: Optional[float],
    residual_share: Optional[float],
    rank_straggler: Optional[_RankStragglerEvidence],
    straggler_eligible_ranks: int,
    training_strategy: str,
) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...]]:
    ranks = len(window.rank_universe)
    if ranks == 0:
        return (), ()
    counts = {
        metric: len(window.ranks_for(metric))
        for metric in _MISSING_SIGNAL_ORDER
    }
    needed: set[str] = set()
    if len(window.rank_facts) < ranks:
        needed.update(_MISSING_SIGNAL_ORDER)
    if input_share is None:
        needed.update(("input_wait", "traced_step_time"))
    if compute_share is None or residual_share is None:
        needed.update(
            (
                "forward",
                "backward",
                "optimizer_step",
                "input_wait",
                "traced_step_time",
            )
        )
    if ranks > 1 and rank_straggler is None and straggler_eligible_ranks < 2:
        needed.update(("backward", "input_wait", "traced_step_time"))
        if training_strategy == "fsdp":
            needed.add("forward")

    missing = tuple(
        metric
        for metric in _MISSING_SIGNAL_ORDER
        if metric in needed and counts[metric] < ranks
    )
    return missing, tuple(
        (metric, f"{counts[metric]}/{ranks}") for metric in missing
    )


def build_step_time_context(
    *,
    window: StepTimeWindow,
    thresholds: "DiagnosisThresholds",
) -> StepTimeAnalysisContext:
    """Build diagnosis-specific facts from one canonical window."""
    metrics = {metric.metric: metric for metric in window.metrics}
    step_metric = metrics.get("step_time")
    input_wait_metric = metrics.get("input_wait")
    h2d_metric = metrics.get("h2d")
    residual_metric = metrics.get("residual_proxy")

    coverage = window.coverage
    single_rank = coverage.world_size <= 1 or coverage.ranks_present <= 1
    strategy = normalize_training_strategy(window.training_strategy)
    step_cohort = tuple(
        facts
        for rank in window.step_ranks
        if (facts := window.rank(rank)) is not None
    )
    input_median, input_worst, input_worst_rank, input_excess = _rank_stats(
        tuple(
            (facts.global_rank, _rank_value(facts, "input_wait"))
            for facts in step_cohort
        )
    )
    traced_step_median, traced_step_worst, _rank, _excess = _rank_stats(
        tuple(
            (facts.global_rank, _rank_value(facts, "traced_step_time"))
            for facts in step_cohort
        )
    )
    step_median, step_worst, _rank, _excess = _rank_stats(
        tuple(
            (facts.global_rank, _rank_value(facts, "step_time"))
            for facts in step_cohort
        )
    )
    input_total = input_worst if single_rank else input_median
    traced_step_total = (
        traced_step_worst if single_rank else traced_step_median
    )
    step_total = step_worst if single_rank else step_median
    input_skew = None
    if len(step_cohort) >= 2:
        if input_median > 0.0:
            input_skew = input_excess / input_median
        elif input_worst <= 0.0:
            input_skew = 0.0

    (
        rank_straggler,
        eligible_count,
        reference_rank,
    ) = _build_rank_straggler_evidence(
        window,
        score_threshold=thresholds.straggler_score_warn,
        cause_coverage_threshold=thresholds.straggler_cause_coverage_min,
        culprit_gap_share_threshold=(
            thresholds.straggler_culprit_gap_share_min
        ),
        training_strategy=strategy,
    )
    compute_cohort = tuple(
        facts
        for rank in window.compute_ranks
        if (facts := window.rank(rank)) is not None
    )
    compute_median, compute_worst, _rank, compute_excess = _rank_stats(
        tuple(
            (facts.global_rank, _rank_value(facts, "compute"))
            for facts in compute_cohort
        )
    )
    compute_skew = None
    if len(compute_cohort) >= 2:
        if compute_median > 0.0:
            compute_skew = compute_excess / compute_median
        elif compute_worst <= 0.0:
            compute_skew = 0.0

    missing, signal_coverage = _missing_signal_facts(
        window,
        input_share=window.input_wait_share,
        compute_share=window.compute_share,
        residual_share=window.residual_share,
        rank_straggler=rank_straggler,
        straggler_eligible_ranks=eligible_count,
        training_strategy=strategy,
    )
    return StepTimeAnalysisContext(
        thresholds=thresholds,
        single_rank=single_rank,
        steps_used=int(coverage.steps_used),
        overall_worst_rank=metric_worst_rank(step_metric),
        training_strategy=strategy,
        step_metric=step_metric,
        input_wait_metric=input_wait_metric,
        h2d_metric=h2d_metric,
        residual_metric=residual_metric,
        residual_share=window.residual_share,
        compute_share=window.compute_share,
        input_bound_share=window.input_wait_share,
        h2d_share=window.h2d_share,
        input_bound_skew=input_skew,
        compute_skew=compute_skew,
        input_bound_worst_rank=input_worst_rank,
        diagnosis_clock=window.clock,
        input_wait_total=input_total,
        traced_step_time_total=traced_step_total,
        step_time_total=step_total,
        largest_compute=largest_compute_phase(window),
        rank_straggler=rank_straggler,
        reference_rank=reference_rank,
        missing_signals=missing,
        signal_coverage=signal_coverage,
    )


__all__ = [
    "StepTimeAnalysisContext",
    "build_step_time_context",
    "largest_compute_phase",
    "metric_skew",
    "metric_total",
    "metric_worst_rank",
    "non_negative_finite",
]
