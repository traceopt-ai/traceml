from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.step_time.factories import window_from_rank_averages
from traceml_ai.diagnostics import model_diagnostics
from traceml_ai.diagnostics.model_diagnostics import (
    DEFAULT_MODEL_DIAGNOSTIC_REGISTRY,
    ModelDiagnosisItem,
    build_model_diagnostics_payload,
)
from traceml_ai.diagnostics.registry import (
    DiagnosticDomainRegistry,
    DiagnosticDomainSpec,
    ModelDiagnosticContext,
)
from traceml_ai.diagnostics.step_memory import LIVE_STEP_MEMORY_POLICY
from traceml_ai.measurements.step_memory import (
    StepMemoryCombinedCoverage,
    StepMemoryCombinedMetric,
    StepMemoryCombinedSeries,
    StepMemoryCombinedSummary,
)
from traceml_ai.step_time.model import (
    StepTimeMetric,
)


def _step_memory_metric(
    values=(100.0, 100.0, 100.0),
) -> StepMemoryCombinedMetric:
    count = len(values)
    return StepMemoryCombinedMetric(
        metric="peak_reserved",
        device="cuda:0",
        series=StepMemoryCombinedSeries(
            steps=list(range(1, count + 1)),
            median=list(values),
            worst=list(values),
        ),
        summary=StepMemoryCombinedSummary(
            window_size=count,
            steps_used=count,
            median_peak=max(values),
            worst_peak=max(values),
            worst_rank=0,
            skew_ratio=0.0,
            skew_pct=0.0,
        ),
        coverage=StepMemoryCombinedCoverage(
            expected_steps=count,
            steps_used=count,
            completed_step=count,
            world_size=1,
            ranks_present=1,
            incomplete=False,
        ),
    )


def _step_time_metric(name: str, value: float) -> StepTimeMetric:
    return StepTimeMetric(
        metric=name,
        series=None,
        median_total=value,
        worst_total=value,
        worst_rank=0,
        skew_pct=0.0,
    )


def test_default_model_diagnostic_registry_contains_primary_domains():
    assert DEFAULT_MODEL_DIAGNOSTIC_REGISTRY.keys() == (
        "step_time",
        "step_memory",
    )


def test_model_diagnostics_payload_uses_registered_domains():
    def build_custom_item(
        context: ModelDiagnosticContext,
    ) -> ModelDiagnosisItem:
        assert context.step_time_window is None
        assert context.step_memory_metrics == ()
        return ModelDiagnosisItem(
            source="custom_domain",
            title="Custom Domain",
            kind="BALANCED",
            severity="info",
            status="BALANCED",
            reason="Custom diagnostic is healthy.",
            action="Keep monitoring.",
        )

    registry = DiagnosticDomainRegistry(
        (
            (
                "custom_domain",
                DiagnosticDomainSpec(
                    name="custom_domain",
                    title="Custom Domain",
                    builder=build_custom_item,
                ),
            ),
        )
    )

    payload = build_model_diagnostics_payload(
        step_memory_metrics=(),
        registry=registry,
    )

    assert payload.status_message == "OK"
    assert [item.source for item in payload.items] == ["custom_domain"]
    assert payload.items[0].status == "BALANCED"


def test_model_step_time_diagnostics_receive_canonical_window():
    per_rank_timing = {
        0: {
            "input_wait": 1.0,
            "traced_step_time": 9.0,
            "step_time": 10.0,
        },
        1: {
            "input_wait": 2.0,
            "traced_step_time": 9.0,
            "step_time": 11.0,
        },
    }
    window = window_from_rank_averages(
        per_rank_timing,
        expected_ranks=(0, 1),
        metrics=[_step_time_metric("step_time", 10.0)],
    )

    diagnosis = SimpleNamespace(
        kind="BALANCED",
        severity="info",
        status="BALANCED",
        reason="No timing issue.",
        action="Keep monitoring.",
        note=None,
        confidence=0.75,
        steps_used=3,
        worst_rank=1,
    )

    payload = build_model_diagnostics_payload(
        step_time_window=window,
        step_time_diagnosis=diagnosis,
        step_memory_metrics=(),
    )

    assert payload.items[0].source == "step_time"
    assert payload.items[0].status == "BALANCED"
    assert payload.items[0].evidence["window"] == "1"


def test_model_step_time_evidence_omits_rank_comparison_for_single_rank():
    per_rank_timing = {
        0: {
            "input_wait": 1.0,
            "traced_step_time": 9.0,
            "step_time": 10.0,
        },
    }
    window = window_from_rank_averages(
        per_rank_timing,
        expected_ranks=(0,),
        metrics=[_step_time_metric("step_time", 10.0)],
    )

    diagnosis = SimpleNamespace(
        kind="BALANCED",
        severity="info",
        status="BALANCED",
        reason="No timing issue.",
        action="Keep monitoring.",
        note=None,
        confidence=0.75,
        steps_used=1,
        worst_rank=0,
    )

    payload = build_model_diagnostics_payload(
        step_time_window=window,
        step_time_diagnosis=diagnosis,
        step_memory_metrics=(),
    )

    evidence = payload.items[0].evidence
    assert "worst" not in evidence
    assert "gap" not in evidence
    assert evidence["window"] == "1"
    assert "residual" in evidence


def test_model_step_time_evidence_includes_rank_comparison_for_multi_rank():
    per_rank_timing = {
        0: {
            "input_wait": 1.0,
            "traced_step_time": 9.0,
            "step_time": 10.0,
        },
        1: {
            "input_wait": 2.0,
            "traced_step_time": 9.0,
            "step_time": 11.0,
        },
    }
    window = window_from_rank_averages(
        per_rank_timing,
        expected_ranks=(0, 1),
        metrics=[_step_time_metric("step_time", 10.0)],
    )

    diagnosis = SimpleNamespace(
        kind="BALANCED",
        severity="info",
        status="BALANCED",
        reason="No timing issue.",
        action="Keep monitoring.",
        note=None,
        confidence=0.75,
        steps_used=1,
        worst_rank=1,
    )

    payload = build_model_diagnostics_payload(
        step_time_window=window,
        step_time_diagnosis=diagnosis,
        step_memory_metrics=(),
    )

    evidence = payload.items[0].evidence
    assert evidence["worst"] == "r0"
    assert evidence["gap"] == "0.0%"


def test_model_step_time_evidence_keeps_rank_entries_with_a_silent_rank():
    per_rank_timing = {
        0: {
            "input_wait": 1.0,
            "traced_step_time": 9.0,
            "step_time": 10.0,
        },
    }
    # Skew is unavailable while only one of the two ranks has timing.
    step_time = replace(_step_time_metric("step_time", 10.0), skew_pct=None)
    window = window_from_rank_averages(
        per_rank_timing,
        expected_ranks=(0, 1),
        metrics=[step_time],
    )
    assert window.coverage.world_size == 2
    assert window.coverage.ranks_present == 1

    diagnosis = SimpleNamespace(
        kind="INCOMPLETE_DATA",
        severity="info",
        status="INCOMPLETE DATA",
        reason="Missing timing signals.",
        action="Keep monitoring.",
        note=None,
        confidence=None,
        steps_used=1,
        worst_rank=None,
    )

    payload = build_model_diagnostics_payload(
        step_time_window=window,
        step_time_diagnosis=diagnosis,
        step_memory_metrics=(),
    )

    evidence = payload.items[0].evidence
    assert evidence["worst"] == "r0"
    assert evidence["gap"] == "n/a"


def test_model_step_time_diagnostics_use_selected_metrics():
    diagnosis_metrics = (
        _step_time_metric("input_wait", 40.0),
        _step_time_metric("traced_step_time", 100.0),
        _step_time_metric("step_time", 140.0),
        _step_time_metric("residual_proxy", 0.0),
    )
    window = window_from_rank_averages(
        {
            0: {
                "input_wait": 40.0,
                "traced_step_time": 100.0,
                "step_time": 140.0,
                "residual_proxy": 0.0,
            }
        },
        clock="gpu",
        expected_ranks=(0,),
        metrics=list(diagnosis_metrics),
    )

    diagnosis = SimpleNamespace(
        kind="INPUT_BOUND",
        severity="warn",
        status="INPUT-BOUND",
        reason="Input wait is high.",
        action="Increase workers.",
        note=None,
        confidence=0.75,
        steps_used=1,
        worst_rank=0,
    )

    payload = build_model_diagnostics_payload(
        step_time_window=window,
        step_time_diagnosis=diagnosis,
        step_memory_metrics=(),
    )

    assert payload.items[0].status == "INPUT-BOUND"
    assert payload.items[0].evidence["dominant"] == "input wait"


def test_model_diagnostics_uses_precomputed_step_time_diagnosis():
    window = window_from_rank_averages(
        {
            0: {
                "input_wait": 0.0,
                "traced_step_time": 100.0,
                "step_time": 100.0,
            }
        },
        expected_ranks=(0,),
        metrics=[_step_time_metric("step_time", 100.0)],
    )
    diagnosis = SimpleNamespace(
        kind="BALANCED",
        severity="info",
        status="BALANCED",
        reason="No timing issue.",
        action="Keep monitoring.",
        note=None,
        confidence=0.75,
        steps_used=1,
        worst_rank=0,
    )

    payload = build_model_diagnostics_payload(
        step_time_window=window,
        step_time_diagnosis=diagnosis,
        step_memory_metrics=(),
    )

    assert payload.items[0].status == "BALANCED"
    assert payload.items[0].reason == "No timing issue."


def test_model_diagnostics_requires_precomputed_step_time_diagnosis():
    """The composer must not repeat analysis or diagnosis work."""
    window = window_from_rank_averages(
        {
            0: {
                "input_wait": 0.0,
                "traced_step_time": 100.0,
                "step_time": 100.0,
            }
        },
        expected_ranks=(0,),
        metrics=[_step_time_metric("step_time", 100.0)],
    )

    payload = build_model_diagnostics_payload(
        step_time_window=window,
        step_memory_metrics=(),
    )

    assert payload.items[0].status == "NO DATA"
    assert payload.items[0].evidence == {}


def test_model_step_time_diagnostics_use_no_data_without_an_analysis():
    payload = build_model_diagnostics_payload(
        step_memory_metrics=(),
    )

    assert payload.items[0].status == "NO DATA"
    assert payload.items[0].evidence == {}


def test_model_diagnostics_domain_failures_are_fallback_items():
    def broken_builder(context: ModelDiagnosticContext) -> ModelDiagnosisItem:
        raise RuntimeError("boom")

    registry = DiagnosticDomainRegistry(
        (
            (
                "unstable",
                DiagnosticDomainSpec(
                    name="unstable",
                    title="Unstable",
                    builder=broken_builder,
                ),
            ),
        )
    )

    payload = build_model_diagnostics_payload(
        step_memory_metrics=(),
        registry=registry,
    )

    assert payload.status_message == "OK"
    assert payload.items[0].source == "unstable"
    assert payload.items[0].status == "NO DATA"
    assert (
        payload.items[0].reason
        == "Unstable diagnosis is unavailable on this tick."
    )


def test_default_model_diagnostics_payload_keeps_existing_sources():
    payload = build_model_diagnostics_payload(
        step_memory_metrics=(),
    )

    assert [item.source for item in payload.items] == [
        "step_time",
        "step_memory",
    ]
    assert [item.status for item in payload.items] == ["NO DATA", "NO DATA"]


@pytest.mark.parametrize(
    ("earlier", "recent", "count", "expected"),
    [
        (100.0, 110.0, 10, "+10.0%"),
        (100.0, 90.0, 10, "-10.0%"),
        (100.0, 100.0, 10, "+0.0%"),
        (100.0, 100.0, 9, "—"),
        (0.0, 1.0, 10, "—"),
    ],
)
def test_memory_trend_evidence_preserves_unavailable_values(
    earlier, recent, count, expected
):
    values = [earlier] * (count - 2) + [recent] * 2
    payload = build_model_diagnostics_payload(
        step_memory_metrics=(_step_memory_metric(values),),
    )
    memory = next(
        item for item in payload.items if item.source == "step_memory"
    )
    assert memory.evidence["trend"] == expected


def test_model_step_memory_diagnostics_use_live_policy(monkeypatch):
    captured = {}

    def fake_diagnosis(metrics, *, thresholds, **kwargs):
        captured["thresholds"] = thresholds
        return SimpleNamespace(
            kind="BALANCED",
            severity="info",
            status="BALANCED",
            reason="No memory issue.",
            action="Keep monitoring.",
            note=None,
            confidence=0.75,
            steps_used=3,
            worst_rank=0,
        )

    monkeypatch.setattr(
        model_diagnostics,
        "build_step_memory_diagnosis",
        fake_diagnosis,
    )

    payload = build_model_diagnostics_payload(
        step_memory_metrics=(_step_memory_metric(),),
    )

    assert captured["thresholds"] is LIVE_STEP_MEMORY_POLICY.thresholds
    assert payload.items[1].source == "step_memory"
    assert payload.items[1].status == "BALANCED"
