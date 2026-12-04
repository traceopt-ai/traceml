"""
Modular rules for step-time diagnosis.

Each rule evaluates the same prepared `StepTimeAnalysisContext` and emits one
atomic issue or no issue. The runner remains responsible for selecting a
primary diagnosis and building richer result payloads.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

from ..common import DiagnosticIssue, DiagnosticRule
from .context import (
    StepTimeAnalysisContext,
    metric_skew,
    metric_total,
    metric_worst_rank,
    non_negative_finite,
)


def _severity(value: float, crit_threshold: float) -> str:
    """
    Map a scalar signal to warn or crit severity.
    """
    return "crit" if non_negative_finite(value) >= crit_threshold else "warn"


def _pct(value: float) -> str:
    """
    Format a ratio as a percentage string.
    """
    return f"{non_negative_finite(value) * 100.0:.1f}%"


def _rank_str(rank: Optional[int]) -> str:
    """
    Format a rank identifier for user-facing text.
    """
    return f"r{rank}" if rank is not None else "—"


def _series(items: Sequence[str]) -> str:
    """Join items as ``a``, ``a and b``, or ``a, b and c``."""
    if len(items) <= 1:
        return "".join(items)
    return f"{', '.join(items[:-1])} and {items[-1]}"


def _ranks_str(ranks: Sequence[int]) -> str:
    """Format one or more rank identifiers for user-facing text."""
    return _series([_rank_str(rank) for rank in ranks])


def _rank_measurement_comparison(
    *,
    ranks: Sequence[int],
    values_ms: Sequence[float],
    wording: str,
    comparison_ranks: Sequence[int],
    comparison_values_ms: Sequence[float],
    note: Optional[str] = None,
) -> str:
    """Format one concise, measurement-first rank comparison.

    Several ranks on one side list their values in the same order.
    """
    measurement = wording.format(
        value=_series([f"{value:.1f}" for value in values_ms])
    )
    comparison = _series([f"{value:.1f}" for value in comparison_values_ms])
    text = (
        f"{_ranks_str(ranks)} {measurement}, compared with "
        f"{comparison} ms on {_ranks_str(comparison_ranks)}"
    )
    return f"{text}; {note}." if note else f"{text}."


def _rotating_straggler_text(
    *,
    kind: str,
    component_label: str,
    visible_cost_ms: float,
    excess_ms: float,
) -> tuple[str, str]:
    """Format a rank-skew finding whose slow rank changes between steps."""
    rotating = "and the slow rank changes from step to step"
    if kind == "STRAGGLER":
        return (
            f"The other ranks lost about {visible_cost_ms:.1f} ms per step "
            f"waiting for a late rank, {rotating}; cause not measured.",
            "Inspect synchronization, collectives, and unattributed work "
            "on every rank.",
        )
    measurement = {
        "INPUT_STRAGGLER": "waited {value} ms longer for input",
        "H2D_STRAGGLER": "spent {value} ms longer on H2D transfers",
    }.get(kind, "spent {value} ms longer in Forward")
    return (
        f"The slowest rank {measurement.format(value=f'{excess_ms:.1f}')} "
        f"than the median rank on an average step, {rotating}.",
        f"Inspect {component_label} on every rank.",
    )


@dataclass(frozen=True)
class _BaseStepTimeRule(DiagnosticRule[StepTimeAnalysisContext]):
    """
    Small shared base for step-time rules.
    """

    name: str

    def _issue(
        self,
        *,
        kind: str,
        status: str,
        severity: str,
        summary: str,
        action: str,
        metric: Optional[str] = None,
        phase: Optional[str] = None,
        score: Optional[float] = None,
        share_pct: Optional[float] = None,
        skew_pct: Optional[float] = None,
        ranks: Sequence[Optional[int]] = (),
        evidence: Optional[Dict[str, Any]] = None,
    ) -> DiagnosticIssue:
        issue_ranks: Tuple[int, ...] = tuple(
            int(rank) for rank in ranks if rank is not None
        )
        return DiagnosticIssue(
            kind=kind,
            status=status,
            severity=severity,
            summary=summary,
            action=action,
            metric=metric,
            phase=phase,
            score=non_negative_finite(score) if score is not None else None,
            share_pct=(
                non_negative_finite(share_pct)
                if share_pct is not None
                else None
            ),
            skew_pct=(
                non_negative_finite(skew_pct) if skew_pct is not None else None
            ),
            ranks=issue_ranks,
            evidence=evidence or {},
        )


@dataclass(frozen=True)
class RankStragglerRule(_BaseStepTimeRule):
    """
    Detect visible rank stragglers and classify the likely culprit cause.
    """

    name: str = "rank_straggler"

    def evaluate(
        self,
        context: StepTimeAnalysisContext,
    ) -> Optional[DiagnosticIssue]:
        if context.single_rank:
            return None

        evidence = context.rank_straggler
        if evidence is None:
            return None
        thresholds = context.thresholds
        if evidence.scorable_steps < thresholds.min_steps_for_warning_diag:
            return None
        severity = _severity(evidence.score, thresholds.straggler_score_crit)
        if evidence.scorable_steps < thresholds.min_steps_for_confident_diag:
            severity = "warn"

        rank = evidence.culprit_rank
        component_label = {
            "input": "input wait",
            "compute": "forward compute",
            "h2d": "H2D",
            "sync_or_unattributed": "sync or unattributed work",
        }.get(evidence.component, evidence.component)
        # Two clocks quote GPU time in every wait phase, not Backward alone.
        metric_label = (
            "Forward + Backward"
            if evidence.visible_metric == "forward_backward"
            else "Backward"
        )
        if evidence.dual_clock:
            metric_label = f"GPU {metric_label} + residual"
        named = rank is not None and evidence.victim_rank is not None
        named_ranks = evidence.named_ranks or ((rank,) if named else ())
        named_values = evidence.named_component_ms or (
            (evidence.component_culprit_ms,) if named else ()
        )
        if not named:
            summary, action = _rotating_straggler_text(
                kind=evidence.kind,
                component_label=component_label,
                visible_cost_ms=evidence.visible_cost_ms,
                excess_ms=evidence.component_excesses_ms.get(
                    evidence.component, 0.0
                ),
            )
        elif evidence.kind == "STRAGGLER":
            summary = _rank_measurement_comparison(
                ranks=(evidence.victim_rank,),
                values_ms=(evidence.component_victim_ms,),
                wording=f"spent {{value}} ms in {metric_label}",
                comparison_ranks=named_ranks,
                comparison_values_ms=named_values,
                note="cause not measured",
            )
            action = (
                "Inspect synchronization, collectives, and unattributed work "
                f"around {_ranks_str(named_ranks)}."
            )
        else:
            wording = {
                "INPUT_STRAGGLER": "waited {value} ms for input",
                "H2D_STRAGGLER": "spent {value} ms on H2D transfers",
            }.get(evidence.kind, "spent {value} ms in Forward")
            summary = _rank_measurement_comparison(
                ranks=named_ranks,
                values_ms=named_values,
                wording=wording,
                comparison_ranks=(evidence.victim_rank,),
                comparison_values_ms=(evidence.component_victim_ms,),
            )
            action = f"Inspect {component_label} on {_ranks_str(named_ranks)}."

        # A finding whose slow rank changes from step to step names none.
        issue_evidence: Dict[str, Any] = {"component": evidence.component}
        if named:
            issue_evidence["culprit_rank"] = evidence.culprit_rank
            issue_evidence["victim_rank"] = evidence.victim_rank
        issue_evidence["visible_metric"] = evidence.visible_metric
        if named:
            issue_evidence["visible_culprit_ms"] = evidence.visible_culprit_ms
            issue_evidence["visible_victim_ms"] = evidence.visible_victim_ms
        issue_evidence.update(
            {
                "visible_cost_ms": evidence.visible_cost_ms,
                "step_time_ms": evidence.step_time_ms,
                "component_excesses_ms": evidence.component_excesses_ms,
                "component_coverage": evidence.component_coverage,
            }
        )
        # Observed rank-skew recurrence across the scorable steps. It
        # supports the finding and never changes its kind or severity.
        affected = evidence.affected_steps
        issue_evidence.update(
            {
                "eligible_steps": evidence.scorable_steps,
                "affected_steps": affected,
                "persistence_fraction": affected / evidence.scorable_steps,
            }
        )
        if affected > 0 and evidence.dominant_suspect_rank is not None:
            issue_evidence.update(
                {
                    "dominant_culprit_rank": evidence.dominant_suspect_rank,
                    "dominant_culprit_steps": evidence.dominant_suspect_steps,
                    "culprit_stability_fraction": (
                        evidence.culprit_stable_steps / affected
                    ),
                    "culprit_cost_fraction": (
                        evidence.dominant_suspect_cost_fraction
                    ),
                    "affected_step_score_median": (
                        evidence.affected_step_score_median
                    ),
                    "affected_step_score_p90": (
                        evidence.affected_step_score_p90
                    ),
                }
            )

        return self._issue(
            kind=evidence.kind,
            status=evidence.status,
            severity=severity,
            summary=summary,
            action=action,
            metric=evidence.metric,
            phase=evidence.phase,
            score=evidence.score,
            skew_pct=evidence.score,
            ranks=named_ranks,
            evidence=issue_evidence,
        )


@dataclass(frozen=True)
class InputBoundRule(_BaseStepTimeRule):
    """
    Detect input-bound behavior from explicit input wait clocks.
    """

    name: str = "input_bound"

    def evaluate(
        self,
        context: StepTimeAnalysisContext,
    ) -> Optional[DiagnosticIssue]:
        if context.input_bound_share is None:
            # Input wait or outer Step Time was never measured: abstain
            # rather than diagnose from a fake zero.
            return None
        if context.input_bound_share < context.thresholds.overhead_share_warn:
            return None

        return self._issue(
            kind="INPUT_BOUND",
            status="INPUT-BOUND",
            severity=_severity(
                context.input_bound_share,
                context.thresholds.overhead_share_crit,
            ),
            summary=(
                f"Input wait is {_pct(context.input_bound_share)} of the "
                f"typical {context.diagnosis_clock.upper()} Step Time."
            ),
            action="Increase workers, prefetch, or storage throughput.",
            metric="input_wait",
            phase="input",
            score=context.input_bound_share,
            share_pct=context.input_bound_share,
            skew_pct=context.input_bound_skew,
            ranks=(context.input_bound_worst_rank,),
            evidence={
                "input_wait_ms": context.input_wait_total,
                "traced_step_time_ms": context.traced_step_time_total,
                "step_time_ms": context.step_time_total,
                "input_bound_share": context.input_bound_share,
                "diagnosis_clock": context.diagnosis_clock,
            },
        )


@dataclass(frozen=True)
class H2DBoundRule(_BaseStepTimeRule):
    """Detect broad H2D transfer cost from GPU-selected timing."""

    name: str = "h2d_bound"

    def evaluate(
        self,
        context: StepTimeAnalysisContext,
    ) -> Optional[DiagnosticIssue]:
        if context.diagnosis_clock != "gpu":
            return None
        if context.h2d_share is None:
            # H2D or outer Step Time was never measured.
            return None
        if context.h2d_share < context.thresholds.overhead_share_warn:
            return None
        worst_rank = metric_worst_rank(context.h2d_metric)

        return self._issue(
            kind="H2D_BOUND",
            status="H2D-BOUND",
            severity=_severity(
                context.h2d_share,
                context.thresholds.overhead_share_crit,
            ),
            summary=(
                f"H2D transfer is {_pct(context.h2d_share)} of the "
                "typical GPU Step Time."
            ),
            action=(
                "Inspect pinned memory, batch transfer, and host-to-device "
                "copies."
            ),
            metric="h2d",
            phase="h2d",
            score=context.h2d_share,
            share_pct=context.h2d_share,
            skew_pct=metric_skew(
                context.h2d_metric,
                single_rank=context.single_rank,
            ),
            ranks=(worst_rank,) if worst_rank is not None else (),
            evidence={
                "h2d_ms": metric_total(
                    context.h2d_metric,
                    single_rank=context.single_rank,
                ),
                "h2d_share": context.h2d_share,
                "diagnosis_clock": context.diagnosis_clock,
            },
        )


@dataclass(frozen=True)
class ResidualHeavyRule(_BaseStepTimeRule):
    """
    Detect windows dominated by residual time rather than traced local work.
    """

    name: str = "residual_heavy"

    def evaluate(
        self,
        context: StepTimeAnalysisContext,
    ) -> Optional[DiagnosticIssue]:
        if context.residual_share is None:
            # The residual is underivable because a component phase was
            # never measured: abstain instead of absorbing missing work.
            return None
        if context.residual_share < context.thresholds.overhead_share_warn:
            return None

        return self._issue(
            kind="RESIDUAL_HEAVY",
            status="RESIDUAL-HEAVY",
            severity=_severity(
                context.residual_share,
                context.thresholds.overhead_share_crit,
            ),
            summary=(
                f"Residual time is {_pct(context.residual_share)} of the "
                f"typical {context.diagnosis_clock.upper()} Step Time."
            ),
            action=(
                "Inspect work outside traced phases, CPU stalls, logging, "
                "checkpointing, validation, or unobserved transfers."
            ),
            metric="residual_proxy",
            phase="residual",
            score=context.residual_share,
            share_pct=context.residual_share,
            ranks=(context.overall_worst_rank,),
        )


@dataclass(frozen=True)
class ComputeBoundRule(_BaseStepTimeRule):
    """
    Report dominant compute as informational context.
    """

    name: str = "compute_bound"

    def evaluate(
        self,
        context: StepTimeAnalysisContext,
    ) -> Optional[DiagnosticIssue]:
        if context.compute_share is None:
            # A compute phase or outer Step Time was never
            # measured: dominance cannot be established.
            return None
        if context.compute_share < context.thresholds.compute_bound_share_warn:
            return None
        if (
            context.input_bound_share is not None
            and context.input_bound_share
            >= context.thresholds.overhead_share_warn
        ):
            return None
        if (
            context.diagnosis_clock == "gpu"
            and context.h2d_share is not None
            and context.h2d_share >= context.thresholds.overhead_share_warn
        ):
            return None
        if (
            context.residual_share is not None
            and context.residual_share
            >= context.thresholds.overhead_share_warn
        ):
            return None

        label = context.largest_compute or "Compute"
        return self._issue(
            kind="COMPUTE_BOUND",
            status="COMPUTE-BOUND",
            severity="info",
            summary=f"Compute-bound; {label.lower()} is the largest phase.",
            action="Optimize model compute or reduce step cost.",
            metric="compute",
            phase=label.lower(),
            share_pct=context.compute_share,
            skew_pct=context.compute_skew,
            ranks=(context.overall_worst_rank,),
        )


DEFAULT_STEP_TIME_RULES: Tuple[
    DiagnosticRule[StepTimeAnalysisContext], ...
] = (
    RankStragglerRule(),
    InputBoundRule(),
    H2DBoundRule(),
    ResidualHeavyRule(),
    ComputeBoundRule(),
)


def run_step_time_rules(
    context: StepTimeAnalysisContext,
    *,
    rules: Sequence[
        DiagnosticRule[StepTimeAnalysisContext]
    ] = DEFAULT_STEP_TIME_RULES,
) -> Tuple[DiagnosticIssue, ...]:
    """
    Run all registered step-time rules over one shared analysis context.
    """
    out: list[DiagnosticIssue] = []
    for rule in rules:
        issue = rule.evaluate(context)
        if issue is not None:
            out.append(issue)
    return tuple(out)


__all__ = [
    "DEFAULT_STEP_TIME_RULES",
    "ComputeBoundRule",
    "H2DBoundRule",
    "InputBoundRule",
    "RankStragglerRule",
    "ResidualHeavyRule",
    "run_step_time_rules",
]
