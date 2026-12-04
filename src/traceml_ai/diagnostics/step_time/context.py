"""Prepared facts consumed by Step Time diagnosis rules.

The analyzer owns timing semantics and reusable statistics. This module adds
only diagnosis-specific interpretation, such as thresholded rank-straggler
evidence. It reads the typed :class:`StepTimeWindow` directly and never
reconstructs the historical rank/metric dictionary.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Collection, Dict, Mapping, Optional, Sequence

from traceml_ai.step_time.model import (
    StepTimeMetric,
    StepTimeRankFacts,
    StepTimeStepFacts,
    StepTimeValues,
    StepTimeWindow,
)
from traceml_ai.utils.training_strategy import normalize_training_strategy

from .rank_straggler import RankStragglerScore, score_rank_straggler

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

    The rank fields are ``None`` and ``named_ranks`` is empty when the slow
    rank changes from step to step; the finding then names no rank.
    """

    kind: str
    status: str
    component: str
    metric: str
    phase: str
    score: float
    culprit_rank: Optional[int]
    victim_rank: Optional[int]
    # Every named rank, largest lead first; empty when none is named.
    named_ranks: tuple[int, ...]
    # Whether the window was read on both clocks.
    dual_clock: bool
    visible_metric: str
    visible_culprit_ms: Optional[float]
    visible_victim_ms: Optional[float]
    visible_cost_ms: float
    step_time_ms: float
    component_excesses_ms: Dict[str, float]
    component_coverage: Dict[str, float]
    component_culprit_ms: Optional[float]
    component_victim_ms: Optional[float]
    # The quoted value for each named rank, in ``named_ranks`` order.
    named_component_ms: tuple[float, ...]
    scorable_steps: int
    affected_steps: int
    # The latest rank on the most affected steps: among the named ranks
    # when any is named, among all ranks otherwise.
    dominant_suspect_rank: Optional[int]
    dominant_suspect_steps: int
    # Affected steps whose latest rank is a named rank, or the dominant
    # rank when none is named.
    culprit_stable_steps: int
    # Share of the affected steps' summed gap on those same steps.
    dominant_suspect_cost_fraction: Optional[float]
    affected_step_score_median: Optional[float]
    affected_step_score_p90: Optional[float]


@dataclass(frozen=True)
class _LostTimeStep:
    """One scorable step of the lost-time score.

    ``latest_rank`` has the smallest lost time (ties to the lower rank),
    ``median_rank`` the upper-median lost time, and ``gap_ms`` is the
    upper-median lost time above the smallest. ``decided`` is whether the
    score's status was decided on this step.
    """

    step: int
    lost_ms: Mapping[int, float]
    latest_rank: int
    median_rank: int
    gap_ms: float
    reference_ms: float
    decided: bool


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


def _percentile(ordered: Sequence[float], fraction: float) -> float:
    """Interpolate linearly between the closest ranks of sorted values."""
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return float(ordered[lower] + (ordered[upper] - ordered[lower]) * weight)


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


def _rank_value(facts: StepTimeRankFacts, metric: str) -> float:
    return non_negative_finite(facts.average.value(metric) or 0.0)


def _visible_average(facts: StepTimeRankFacts, *, fsdp: bool) -> float:
    if fsdp:
        return _rank_value(facts, "forward") + _rank_value(facts, "backward")
    return _rank_value(facts, "backward")


def _measured(value: Optional[float]) -> Optional[float]:
    return None if value is None else non_negative_finite(value)


# Window-average metric that names each attributed component in the text.
_COMPONENT_METRICS: Dict[str, str] = {
    "input": "input_wait",
    "h2d": "h2d",
    "compute": "forward",
}


# Lost-time score outcomes that raise a finding, and those that name ranks.
_FINDING_STATUSES = frozenset(("fixed", "multi_fixed", "changing"))
_NAMED_STATUSES = frozenset(("fixed", "multi_fixed"))


def _lost_time_steps(score: RankStragglerScore) -> tuple[_LostTimeStep, ...]:
    """Per scorable step: lost time per rank, its latest and upper-median
    rank, the upper-median lost time above the smallest, and whether the
    score decided on the step."""
    ranks = tuple(sorted(score.lost_time_ms))
    middle = len(ranks) // 2
    out = []
    for index, (step, reference, decided) in enumerate(
        zip(score.steps, score.reference_step_ms, score.decided)
    ):
        lost = {rank: score.lost_time_ms[rank][index] for rank in ranks}
        order = sorted(ranks, key=lambda rank: (lost[rank], rank))
        out.append(
            _LostTimeStep(
                step=step,
                lost_ms=lost,
                latest_rank=order[0],
                median_rank=order[middle],
                gap_ms=lost[order[middle]] - lost[order[0]],
                reference_ms=reference,
                decided=decided,
            )
        )
    return tuple(out)


def _fallback_victim_rank(
    steps: Sequence[_LostTimeStep],
    affected: Sequence[_LostTimeStep],
    named: Collection[int],
) -> int:
    """The most common per-step upper-median rank outside ``named``.

    Affected steps decide first, then every scorable step; ties go to the
    lower rank. A window whose upper-median rank is named on every step
    falls back to the lowest rank that is not named.
    """
    for candidates in (affected, steps):
        counts = Counter(
            step.median_rank
            for step in candidates
            if step.median_rank not in named
        )
        if counts:
            return min(counts, key=lambda rank: (-counts[rank], rank))
    return min(rank for rank in steps[0].lost_ms if rank not in named)


def _component_excesses(
    culprit: StepTimeStepFacts,
    victim: StepTimeStepFacts,
    *,
    host: bool,
    fsdp: bool,
) -> Dict[str, float]:
    """Culprit-over-victim excess per component on one step.

    Input wait and H2D are read on the host clock when ``host`` (the
    window carries both clocks), otherwise on the selected values. Forward
    is read on the selected values and is 0 for FSDP. A component either
    rank did not measure is omitted, so it supplies no attribution
    evidence.
    """
    culprit_input = _attribution_clock(culprit, host=host)
    victim_input = _attribution_clock(victim, host=host)
    excesses: Dict[str, float] = {}
    for component, culprit_value, victim_value in (
        ("input", culprit_input.input_wait_ms, victim_input.input_wait_ms),
        ("h2d", culprit_input.h2d_ms, victim_input.h2d_ms),
    ):
        if culprit_value is not None and victim_value is not None:
            excesses[component] = max(
                0.0,
                non_negative_finite(culprit_value)
                - non_negative_finite(victim_value),
            )
    culprit_forward = _measured(culprit.values.forward_ms)
    victim_forward = _measured(victim.values.forward_ms)
    if fsdp:
        excesses["compute"] = 0.0
    elif culprit_forward is not None and victim_forward is not None:
        excesses["compute"] = (
            max(0.0, culprit_forward - victim_forward)
            if culprit_forward > 0.0 and victim_forward > 0.0
            else 0.0
        )
    return excesses


def _attribution_clock(
    facts: StepTimeStepFacts, *, host: bool
) -> StepTimeValues:
    """The values input wait and H2D are attributed on for one step."""
    if host and facts.cpu is not None:
        return facts.cpu
    return facts.values


def _gpu_wait_ms(facts: StepTimeStepFacts, *, fsdp: bool) -> Optional[float]:
    """GPU time in the wait phases: Backward and residual, plus Forward
    for FSDP; ``None`` when one of them was not measured."""
    values = facts.gpu
    if values is None:
        return None
    parts = [values.backward_ms, values.residual_ms]
    if fsdp:
        parts.append(values.forward_ms)
    if any(part is None for part in parts):
        return None
    return sum(non_negative_finite(part) for part in parts)


def _mean(values: Sequence[Optional[float]]) -> Optional[float]:
    """Mean of the measured values; ``None`` when none was measured."""
    measured = [non_negative_finite(v) for v in values if v is not None]
    return statistics.fmean(measured) if measured else None


@dataclass(frozen=True)
class _RankReadings:
    """Per-rank values a finding quotes, read on the decided steps."""

    step_facts: Mapping[int, Mapping[int, StepTimeStepFacts]]
    by_rank: Mapping[int, StepTimeRankFacts]
    decided: tuple[int, ...]
    dual_clock: bool
    fsdp: bool

    def visible(self, rank: int) -> float:
        """GPU wait-phase time on two clocks; the window-average visible
        time on one clock."""
        if self.dual_clock:
            value = _mean(
                [
                    _gpu_wait_ms(self.step_facts[rank][step], fsdp=self.fsdp)
                    for step in self.decided
                ]
            )
            if value is not None:
                return value
        return _visible_average(self.by_rank[rank], fsdp=self.fsdp)

    def component(self, rank: int, cause: str) -> float:
        """The cause's value on the clock it was attributed on."""
        if cause in ("input", "h2d"):
            field = "input_wait_ms" if cause == "input" else "h2d_ms"
            value = _mean(
                [
                    getattr(
                        _attribution_clock(
                            self.step_facts[rank][step], host=self.dual_clock
                        ),
                        field,
                    )
                    for step in self.decided
                ]
            )
            if value is not None:
                return value
        metric = _COMPONENT_METRICS.get(cause)
        if metric is None:
            return self.visible(rank)
        return _rank_value(self.by_rank[rank], metric)


def _build_rank_straggler_evidence(
    window: StepTimeWindow,
    thresholds: "DiagnosisThresholds",
    *,
    training_strategy: str,
) -> tuple[Optional[_RankStragglerEvidence], int, int]:
    """Return finding evidence, eligible rank count, and reference rank.

    The reference rank is the upper-median rank by window-average visible
    time. The finding comes from :func:`score_rank_straggler`: a fixed or
    multi-fixed outcome names its ranks, a changing outcome names none,
    and any other outcome raises no finding. Cause attribution and the
    quoted values use the steps the score decided on; ``visible_cost_ms``
    is the lost time per step behind the score and ``step_time_ms`` the
    mean reference Step Time over those steps, so their ratio is the
    score. Recurrence counts use every scorable step.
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
    if _rank_value(by_rank[pair.victim_rank], "step_time") <= 0.0:
        return None, len(eligible), 0
    # The same rank represents the window even when no finding is emitted.
    reference_rank = pair.victim_rank

    result = score_rank_straggler(window, thresholds)
    if (
        result.status not in _FINDING_STATUSES
        or result.score is None
        or not any(result.decided)
    ):
        return None, len(eligible), reference_rank
    score = result.score
    named_ranks = result.ranks if result.status in _NAMED_STATUSES else ()

    steps = _lost_time_steps(result)
    decided = tuple(step for step in steps if step.decided)
    threshold = non_negative_finite(thresholds.straggler_score_warn)
    affected = tuple(
        step for step in steps if step.gap_ms / step.reference_ms >= threshold
    )
    # Named ranks describe the recurrence when the finding names any;
    # otherwise the most common latest rank does.
    suspects = Counter(step.latest_rank for step in affected)
    pool = named_ranks or tuple(suspects)
    dominant = (
        min(pool, key=lambda rank: (-suspects[rank], rank))
        if affected
        else None
    )
    dominant_steps = suspects[dominant] if dominant is not None else 0
    led = set(named_ranks) if named_ranks else {dominant}
    stable_steps = sum(1 for step in affected if step.latest_rank in led)
    affected_gap = sum(step.gap_ms for step in affected)
    cost_fraction = (
        sum(step.gap_ms for step in affected if step.latest_rank in led)
        / affected_gap
        if dominant is not None and affected_gap > 0.0
        else None
    )
    affected_scores = sorted(
        step.gap_ms / step.reference_ms for step in affected
    )

    culprit_rank: Optional[int] = None
    victim_rank: Optional[int] = None
    if named_ranks:
        culprit_rank = named_ranks[0]
        victim_rank = reference_rank
        if victim_rank in named_ranks:
            victim_rank = _fallback_victim_rank(steps, affected, named_ranks)

    # A named finding compares, on each decided step, its latest named rank
    # with the victim; a changing one compares each step's latest rank with
    # its upper-median rank. A step whose pair lacks a component adds no
    # covered gap for it, and the component's mean excess is taken over
    # the steps that measured it.
    step_facts = {
        facts.global_rank: {step.step: step for step in facts.steps}
        for facts in eligible
    }
    pairs: list[tuple[float, Dict[str, float]]] = []
    for step in decided:
        if named_ranks and victim_rank is not None:
            culprit = min(
                named_ranks, key=lambda rank: (step.lost_ms[rank], rank)
            )
            victim = victim_rank
        else:
            culprit, victim = step.latest_rank, step.median_rank
        pairs.append(
            (
                max(0.0, step.lost_ms[victim] - step.lost_ms[culprit]),
                _component_excesses(
                    step_facts[culprit][step.step],
                    step_facts[victim][step.step],
                    host=result.dual_clock,
                    fsdp=fsdp,
                ),
            )
        )
    total_gap = sum(gap for gap, _excesses in pairs)
    component_excesses: Dict[str, float] = {}
    coverage: Dict[str, float] = {}
    for component in ("input", "h2d", "compute"):
        excesses = [
            (gap, step_excesses[component])
            for gap, step_excesses in pairs
            if component in step_excesses
        ]
        if not excesses:
            continue
        component_excesses[component] = sum(
            excess for _gap, excess in excesses
        ) / len(excesses)
        if total_gap > 0.0:
            coverage[component] = (
                sum(min(gap, excess) for gap, excess in excesses) / total_gap
            )
    coverage_min = non_negative_finite(thresholds.straggler_cause_coverage_min)
    qualifying = [
        component
        for component, value in coverage.items()
        if value > 0.0 and value >= coverage_min
    ]
    cause = qualifying[0] if len(qualifying) == 1 else ""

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

    visible_culprit: Optional[float] = None
    visible_victim: Optional[float] = None
    component_culprit: Optional[float] = None
    component_victim: Optional[float] = None
    named_component: tuple[float, ...] = ()
    if culprit_rank is not None and victim_rank is not None:
        readings = _RankReadings(
            step_facts=step_facts,
            by_rank=by_rank,
            decided=tuple(step.step for step in decided),
            dual_clock=result.dual_clock,
            fsdp=fsdp,
        )
        visible_culprit = readings.visible(culprit_rank)
        visible_victim = readings.visible(victim_rank)
        component_culprit = readings.component(culprit_rank, cause)
        component_victim = readings.component(victim_rank, cause)
        named_component = tuple(
            readings.component(rank, cause) for rank in named_ranks
        )

    step_time = statistics.fmean(step.reference_ms for step in decided)
    evidence = _RankStragglerEvidence(
        kind=kind,
        status=status,
        component=cause,
        metric=metric,
        phase=phase,
        score=score,
        culprit_rank=culprit_rank,
        victim_rank=victim_rank,
        named_ranks=named_ranks,
        dual_clock=result.dual_clock,
        visible_metric="forward_backward" if fsdp else "backward",
        visible_culprit_ms=visible_culprit,
        visible_victim_ms=visible_victim,
        visible_cost_ms=score * step_time,
        step_time_ms=step_time,
        component_excesses_ms=component_excesses,
        component_coverage=coverage,
        component_culprit_ms=component_culprit,
        component_victim_ms=component_victim,
        named_component_ms=named_component,
        scorable_steps=result.scorable_steps,
        affected_steps=len(affected),
        dominant_suspect_rank=dominant,
        dominant_suspect_steps=dominant_steps,
        culprit_stable_steps=stable_steps,
        dominant_suspect_cost_fraction=cost_fraction,
        affected_step_score_median=(
            _percentile(affected_scores, 0.5) if affected_scores else None
        ),
        affected_step_score_p90=(
            _percentile(affected_scores, 0.9) if affected_scores else None
        ),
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
        thresholds,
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
