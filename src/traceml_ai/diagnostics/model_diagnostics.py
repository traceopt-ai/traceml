"""Model-level diagnostics composer."""

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from traceml_ai.diagnostics.common import apply_note_freshness
from traceml_ai.diagnostics.registry import (
    DiagnosticDomainRegistry,
    DiagnosticDomainSpec,
    ModelDiagnosticContext,
)
from traceml_ai.diagnostics.step_memory import (
    LIVE_STEP_MEMORY_POLICY,
    build_step_memory_diagnosis,
)
from traceml_ai.diagnostics.step_time.api import StepDiagnosis
from traceml_ai.diagnostics.trends import TrendConfig, compute_trend_pct
from traceml_ai.loggers.error_log import get_error_logger
from traceml_ai.measurements.step_memory import StepMemoryCombinedMetric
from traceml_ai.step_time.model import StepTimeMetric, StepTimeWindow

Severity = str  # "info" | "warn" | "crit"


@dataclass(frozen=True)
class ModelDiagnosisItem:
    """One diagnosis entry in the model diagnostics payload."""

    source: str
    title: str
    kind: str
    severity: Severity
    status: str
    reason: str
    action: str
    note: Optional[str] = None
    confidence: Optional[float] = None
    confidence_label: Optional[str] = None
    steps_used: Optional[int] = None
    worst_rank: Optional[int] = None
    evidence: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelDiagnosticsPayload:
    """Payload consumed by the Model Diagnostics dashboard card."""

    generated_at_s: float
    overall_severity: Severity
    items: List[ModelDiagnosisItem] = field(default_factory=list)
    status_message: str = "OK"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "generated_at_s": float(self.generated_at_s),
            "overall_severity": str(self.overall_severity),
            "status_message": str(self.status_message),
            "items": [
                {
                    "source": item.source,
                    "title": item.title,
                    "kind": item.kind,
                    "severity": item.severity,
                    "status": item.status,
                    "reason": item.reason,
                    "action": item.action,
                    "note": item.note,
                    "confidence": item.confidence,
                    "confidence_label": item.confidence_label,
                    "steps_used": item.steps_used,
                    "worst_rank": item.worst_rank,
                    "evidence": dict(item.evidence),
                }
                for item in self.items
            ],
        }


def _log_model_diagnostic_error(message: str, exc: Exception) -> None:
    """
    Log domain failures without breaking dashboard/runtime rendering.

    Model diagnostics are advisory and run on the aggregator/UI side. A
    broken domain should produce a fallback item and be visible in TraceML's
    error log, but it must not blank the dashboard or interrupt training.
    """
    try:
        get_error_logger("ModelDiagnostics").exception("[TraceML] %s", message)
    except Exception:
        pass


def build_model_diagnostics_payload(
    *,
    step_time_window: Optional[StepTimeWindow] = None,
    step_time_diagnosis: Optional[StepDiagnosis] = None,
    step_time_freshness: Optional[str] = None,
    step_memory_metrics: Sequence[StepMemoryCombinedMetric],
    step_memory_status_message: Optional[str] = None,
    gpu_total_bytes: Optional[float] = None,
    registry: Optional[DiagnosticDomainRegistry] = None,
) -> ModelDiagnosticsPayload:
    """
    Build one combined model diagnostics payload from registered domains.

    Domain builders are isolated behind ``DiagnosticDomainRegistry`` so future
    domains can be added by registering a builder that accepts
    ``ModelDiagnosticContext`` and returns a ``ModelDiagnosisItem``.
    """
    items: List[ModelDiagnosisItem] = []
    context = ModelDiagnosticContext(
        step_time_window=step_time_window,
        step_time_diagnosis=step_time_diagnosis,
        step_time_freshness=step_time_freshness,
        step_memory_metrics=step_memory_metrics,
        step_memory_status_message=step_memory_status_message,
        gpu_total_bytes=gpu_total_bytes,
    )
    domain_registry = registry or DEFAULT_MODEL_DIAGNOSTIC_REGISTRY

    for domain in domain_registry.all():
        try:
            item = domain.build(context)
        except Exception as exc:
            _log_model_diagnostic_error(
                f"Model diagnostic domain failed: {domain.name}",
                exc,
            )
            item = _fallback_item(domain)

        if item is not None:
            items.append(item)

    overall = (
        _max_severity([item.severity for item in items]) if items else "info"
    )
    status = "OK" if items else "NO DATA"

    return ModelDiagnosticsPayload(
        generated_at_s=time.time(),
        overall_severity=overall,
        items=items,
        status_message=status,
    )


def _build_step_time_item(
    context: ModelDiagnosticContext,
) -> ModelDiagnosisItem:
    """Build the registered step-time model diagnostic item."""
    window = context.step_time_window
    step_time_diag = context.step_time_diagnosis
    if step_time_diag is None:
        return ModelDiagnosisItem(
            source="step_time",
            title="Step Time",
            kind="NO_DATA",
            severity="info",
            status="NO DATA",
            reason="Step Time diagnosis is unavailable on this tick.",
            action="Wait for more complete samples.",
        )
    note = apply_note_freshness(
        getattr(step_time_diag, "note", None),
        stale=(context.step_time_freshness == "bridged"),
    )
    return ModelDiagnosisItem(
        source="step_time",
        title="Step Time",
        kind=str(step_time_diag.kind),
        severity=str(step_time_diag.severity),
        status=str(step_time_diag.status),
        reason=str(step_time_diag.reason),
        action=str(step_time_diag.action),
        note=note,
        confidence=getattr(step_time_diag, "confidence", None),
        confidence_label=_confidence_label(
            getattr(step_time_diag, "confidence", None)
        ),
        steps_used=getattr(step_time_diag, "steps_used", None),
        worst_rank=getattr(step_time_diag, "worst_rank", None),
        evidence=_build_step_time_evidence(window),
    )


def _build_step_memory_item(
    context: ModelDiagnosticContext,
) -> ModelDiagnosisItem:
    """Build the registered step-memory model diagnostic item."""
    if (
        not context.step_memory_metrics
        and isinstance(context.step_memory_status_message, str)
        and "No GPU detected" in context.step_memory_status_message
    ):
        return ModelDiagnosisItem(
            source="step_memory",
            title="Step Memory",
            kind="NO_GPU",
            severity="info",
            status="NO GPU",
            reason=(
                "No GPU found. Step memory uses torch-based GPU memory "
                "telemetry."
            ),
            action="",
        )

    is_stale = isinstance(
        context.step_memory_status_message, str
    ) and context.step_memory_status_message.strip().upper().startswith(
        "STALE"
    )
    step_memory_diag = build_step_memory_diagnosis(
        context.step_memory_metrics,
        gpu_total_bytes=context.gpu_total_bytes,
        thresholds=LIVE_STEP_MEMORY_POLICY.thresholds,
        stale=is_stale,
    )
    return ModelDiagnosisItem(
        source="step_memory",
        title="Step Memory",
        kind=str(step_memory_diag.kind),
        severity=str(step_memory_diag.severity),
        status=str(step_memory_diag.status),
        reason=str(step_memory_diag.reason),
        action=str(step_memory_diag.action),
        note=getattr(step_memory_diag, "note", None),
        confidence=getattr(step_memory_diag, "confidence", None),
        confidence_label=_confidence_label(
            getattr(step_memory_diag, "confidence", None)
        ),
        steps_used=getattr(step_memory_diag, "steps_used", None),
        worst_rank=getattr(step_memory_diag, "worst_rank", None),
        evidence=_build_step_memory_evidence(
            context.step_memory_metrics,
            gpu_total_bytes=context.gpu_total_bytes,
            selected_metric=getattr(step_memory_diag, "metric", None),
        ),
    )


def _fallback_item(domain: DiagnosticDomainSpec) -> ModelDiagnosisItem:
    """Return a stable fallback item for a failed registered domain."""
    return ModelDiagnosisItem(
        source=domain.name,
        title=domain.title,
        kind="NO_DATA",
        severity="info",
        status="NO DATA",
        reason=f"{domain.title} diagnosis is unavailable on this tick.",
        action="Wait for more complete samples.",
    )


DEFAULT_MODEL_DIAGNOSTIC_REGISTRY = DiagnosticDomainRegistry(
    (
        (
            "step_time",
            DiagnosticDomainSpec(
                name="step_time",
                title="Step Time",
                builder=_build_step_time_item,
            ),
        ),
        (
            "step_memory",
            DiagnosticDomainSpec(
                name="step_memory",
                title="Step Memory",
                builder=_build_step_memory_item,
            ),
        ),
    )
)


def _build_step_time_evidence(
    window: Optional[StepTimeWindow],
) -> Dict[str, str]:
    """
    Build compact evidence fields for the step-time diagnosis card.
    """
    if window is None:
        return {}
    by_key = {metric.metric: metric for metric in window.metrics}
    step = by_key.get("step_time")

    if step is None:
        return {}

    evidence: Dict[str, str] = {}

    try:
        evidence["window"] = str(int(window.coverage.steps_used))
    except Exception:
        pass

    try:
        if step.worst_rank is not None:
            evidence["worst"] = f"r{int(step.worst_rank)}"
    except Exception:
        pass

    try:
        skew = step.skew_pct
        evidence["gap"] = (
            "n/a" if skew is None else f"{float(skew) * 100.0:.1f}%"
        )
    except Exception:
        pass

    try:
        residual_share = window.residual_share
        evidence["residual"] = (
            "n/a"
            if residual_share is None
            else f"{residual_share * 100.0:.1f}%"
        )
    except Exception:
        pass

    dominant = _dominant_step_component(by_key)
    if dominant is not None:
        evidence["dominant"] = dominant

    return evidence


def _build_step_memory_evidence(
    metrics: Sequence[StepMemoryCombinedMetric],
    *,
    gpu_total_bytes: Optional[float] = None,
    selected_metric: Optional[str] = None,
) -> Dict[str, str]:
    """
    Build compact evidence fields for the step-memory diagnosis card.
    """
    metric = _select_memory_metric(metrics, preferred=selected_metric)
    if metric is None:
        return {}

    evidence: Dict[str, str] = {}

    try:
        evidence["window"] = str(int(metric.summary.steps_used))
    except Exception:
        pass

    try:
        if metric.summary.worst_rank is not None:
            evidence["worst"] = f"r{int(metric.summary.worst_rank)}"
    except Exception:
        pass

    try:
        evidence["imb"] = (
            f"{float(metric.summary.skew_pct or 0.0) * 100.0:.1f}%"
        )
    except Exception:
        pass

    try:
        evidence["trend"] = (
            f"{_series_trend_pct(metric.series.worst, config=LIVE_STEP_MEMORY_POLICY.thresholds.trend) * 100.0:.1f}%"
        )
    except Exception:
        pass

    try:
        total = float(gpu_total_bytes) if gpu_total_bytes is not None else 0.0
        peak = float(metric.summary.worst_peak or 0.0)
        if total > 0.0:
            evidence["pressure"] = f"{(peak / total) * 100.0:.1f}%"
        else:
            evidence["pressure"] = "n/a"
    except Exception:
        pass

    return evidence


def _dominant_step_component(
    by_key: Dict[str, StepTimeMetric],
) -> Optional[str]:
    """
    Return the dominant non-total median split component for step time.
    """
    labels = {
        "input_wait": "input wait",
        "forward": "forward",
        "backward": "backward",
        "optimizer_step": "optimizer",
        "residual_proxy": "residual",
    }

    best_label: Optional[str] = None
    best_value = -1.0

    for key, label in labels.items():
        metric = by_key.get(key)
        if metric is None:
            continue
        try:
            value = float(metric.median_total or 0.0)
        except Exception:
            value = 0.0
        if value > best_value:
            best_value = value
            best_label = label

    return best_label


def _select_memory_metric(
    metrics: Sequence[StepMemoryCombinedMetric],
    *,
    preferred: Optional[str] = None,
) -> Optional[StepMemoryCombinedMetric]:
    """
    Select the metric chosen by diagnosis, or prefer reserved then allocated.
    """
    by_key = {metric.metric: metric for metric in metrics}
    if preferred and preferred in by_key:
        return by_key[preferred]
    if "peak_reserved" in by_key:
        return by_key["peak_reserved"]
    if "peak_allocated" in by_key:
        return by_key["peak_allocated"]
    if metrics:
        return metrics[0]
    return None


def _series_trend_pct(
    values: Optional[Sequence[float]],
    *,
    config: Optional[TrendConfig] = None,
) -> float:
    """
    Compute canonical trend percentage for dashboard metadata.

    This deliberately reuses the shared trend engine so dashboard evidence,
    live diagnosis, and summaries stay consistent.
    """
    if not values:
        return 0.0

    pct = compute_trend_pct(
        values,
        config=config or LIVE_STEP_MEMORY_POLICY.thresholds.trend,
    )
    return float(pct) if pct is not None else 0.0


def _confidence_label(confidence: Optional[float]) -> Optional[str]:
    """
    Convert a numeric confidence to a short human-readable label.
    """
    if confidence is None:
        return None
    try:
        value = float(confidence)
    except Exception:
        return None

    if value >= 0.85:
        return "high"
    if value >= 0.60:
        return "medium"
    return "low"


def _max_severity(values: Sequence[str]) -> Severity:
    rank = {"info": 0, "warn": 1, "crit": 2}
    best = "info"
    best_rank = -1
    for value in values:
        score = rank.get(str(value), -1)
        if score > best_rank:
            best_rank = score
            best = str(value)
    return best


__all__ = [
    "DEFAULT_MODEL_DIAGNOSTIC_REGISTRY",
    "ModelDiagnosisItem",
    "ModelDiagnosticsPayload",
    "build_model_diagnostics_payload",
]
