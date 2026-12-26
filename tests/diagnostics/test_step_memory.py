from __future__ import annotations

import pytest
from rich.console import Console

from tests.sqlite_fixtures import (
    init_summary_schema,
    insert_process_sample,
    insert_step_memory_sample,
    sqlite_database,
)
from tests.step_time.factories import live_result_from_window
from tests.step_time.scenarios import SCENARIOS, create_step_time_database
from traceml_ai.analytics.trends import TrendBands
from traceml_ai.diagnostics.common import DiagnosticIssue
from traceml_ai.diagnostics.model_diagnostics import (
    build_model_diagnostics_payload,
)
from traceml_ai.diagnostics.step_memory import (
    LIVE_STEP_MEMORY_POLICY,
    StepMemoryDiagnosisThresholds,
    build_step_memory_diagnosis,
    build_step_memory_summary_diagnosis_result,
)
from traceml_ai.diagnostics.step_memory.adapters import (
    StepMemorySummaryMetricSignals,
    StepMemorySummaryTrendSignals,
)
from traceml_ai.diagnostics.step_memory.rules import (
    CreepConfirmedRule,
    CreepEarlyRule,
    HighPressureRule,
    ImbalanceRule,
    sort_step_memory_summary_issues,
)
from traceml_ai.diagnostics.step_memory.trend import (
    evaluate_step_memory_window_creep,
)
from traceml_ai.diagnostics.trends import TrendConfig
from traceml_ai.measurements.step_memory import (
    StepMemoryCombinedCoverage,
    StepMemoryCombinedMetric,
    StepMemoryCombinedSeries,
    StepMemoryCombinedSummary,
)
from traceml_ai.renderers.model_diagnostics.renderer import (
    ModelDiagnosticsRenderer,
)
from traceml_ai.renderers.shared.freshness import RankReporting
from traceml_ai.renderers.step_memory.formatter import StepMemoryRichFormatter
from traceml_ai.renderers.step_memory.renderer import StepMemoryRenderer
from traceml_ai.renderers.step_memory.schema import StepMemoryCombinedResult
from traceml_ai.renderers.step_time.renderer import StepTimeRenderer
from traceml_ai.reporting.sections.step_memory import StepMemorySummarySection
from traceml_ai.step_time.model import StepTimeLoadRequest, StepTimeWindow
from traceml_ai.step_time.pipeline import LiveStepTimeSession


def _trend(
    *,
    early: bool = False,
    confirmed: bool = False,
) -> StepMemorySummaryTrendSignals:
    return StepMemorySummaryTrendSignals(
        eligible=True,
        baseline_avg_bytes=100.0,
        mid_avg_bytes=120.0,
        recent_avg_bytes=160.0,
        overall_abs_delta_bytes=60.0,
        overall_worst_growth_pct=0.6,
        overall_median_growth_pct=0.4,
        early=early,
        confirmed=confirmed,
        score=2.5,
    )


def _memory_signal(
    *,
    steps_used: int = 60,
    pressure_frac: float | None = 0.5,
    skew_pct: float = 0.0,
    trend: StepMemorySummaryTrendSignals | None = None,
) -> StepMemorySummaryMetricSignals:
    return StepMemorySummaryMetricSignals(
        metric="peak_reserved",
        device="cuda:0",
        steps_used=steps_used,
        window_size=steps_used,
        completed_step=steps_used,
        ranks_seen=2,
        worst_rank=1,
        worst_peak_bytes=90.0,
        median_peak_bytes=80.0,
        skew_ratio=skew_pct,
        skew_pct=skew_pct,
        pressure_frac=pressure_frac,
        trend=trend or _trend(),
    )


def _memory_metric(
    *,
    worst_peak: float = 90.0,
    median_peak: float = 80.0,
    steps_used: int = 60,
    skew_pct: float = 0.0,
) -> StepMemoryCombinedMetric:
    return StepMemoryCombinedMetric(
        metric="peak_reserved",
        device="cuda:0",
        series=StepMemoryCombinedSeries(
            steps=list(range(steps_used)),
            median=[median_peak] * steps_used,
            worst=[worst_peak] * steps_used,
        ),
        summary=StepMemoryCombinedSummary(
            window_size=steps_used,
            steps_used=steps_used,
            median_peak=median_peak,
            worst_peak=worst_peak,
            worst_rank=1,
            skew_ratio=skew_pct,
            skew_pct=skew_pct,
        ),
        coverage=StepMemoryCombinedCoverage(
            expected_steps=steps_used,
            steps_used=steps_used,
            completed_step=steps_used,
            world_size=2,
            ranks_present=2,
            incomplete=False,
        ),
    )


def _rising_memory_metric(
    *,
    steps_used: int = 60,
    start: float = 4.0 * 1024.0 * 1024.0 * 1024.0,
    end: float = 6.0 * 1024.0 * 1024.0 * 1024.0,
    median_scale: float = 0.5,
    skew_pct: float = 0.0,
) -> StepMemoryCombinedMetric:
    worst = [
        start + (end - start) * (idx / float(steps_used - 1))
        for idx in range(steps_used)
    ]
    median = [value * median_scale for value in worst]
    return StepMemoryCombinedMetric(
        metric="peak_reserved",
        device="cuda:0",
        series=StepMemoryCombinedSeries(
            steps=list(range(steps_used)),
            median=median,
            worst=worst,
        ),
        summary=StepMemoryCombinedSummary(
            window_size=steps_used,
            steps_used=steps_used,
            median_peak=max(median),
            worst_peak=max(worst),
            worst_rank=1,
            skew_ratio=skew_pct,
            skew_pct=skew_pct,
        ),
        coverage=StepMemoryCombinedCoverage(
            expected_steps=steps_used,
            steps_used=steps_used,
            completed_step=steps_used,
            world_size=2,
            ranks_present=2,
            incomplete=False,
        ),
    )


def test_step_memory_rules_trigger_and_no_trigger_cases() -> None:
    assert (
        HighPressureRule().evaluate(_memory_signal(pressure_frac=0.93)).kind
        == "HIGH_PRESSURE"
    )
    assert (
        HighPressureRule().evaluate(_memory_signal(pressure_frac=0.2)) is None
    )

    warn_imbalance = ImbalanceRule().evaluate(
        _memory_signal(skew_pct=0.2, pressure_frac=0.3)
    )
    assert warn_imbalance is not None
    assert warn_imbalance.kind == "IMBALANCE"
    assert warn_imbalance.severity == "warn"

    crit_imbalance = ImbalanceRule().evaluate(
        _memory_signal(skew_pct=0.3, pressure_frac=0.5)
    )
    assert crit_imbalance is not None
    assert crit_imbalance.severity == "crit"
    assert (
        ImbalanceRule().evaluate(
            _memory_signal(skew_pct=0.3, pressure_frac=0.1)
        )
        is None
    )
    assert (
        ImbalanceRule().evaluate(
            _memory_signal(skew_pct=0.01, pressure_frac=0.5)
        )
        is None
    )

    assert (
        CreepConfirmedRule()
        .evaluate(_memory_signal(trend=_trend(confirmed=True)))
        .kind
        == "CREEP_CONFIRMED"
    )
    assert (
        CreepConfirmedRule().evaluate(_memory_signal(trend=_trend())) is None
    )

    assert (
        CreepEarlyRule()
        .evaluate(_memory_signal(trend=_trend(early=True)))
        .kind
        == "CREEP_EARLY"
    )
    assert (
        CreepEarlyRule().evaluate(
            _memory_signal(trend=_trend(early=True, confirmed=True))
        )
        is None
    )


def test_step_memory_primary_selection_uses_sorted_summary_issues() -> None:
    result = build_step_memory_summary_diagnosis_result(
        [_memory_metric(worst_peak=96.0, median_peak=80.0)],
        gpu_total_bytes=100.0,
    )

    assert result.primary.kind == "HIGH_PRESSURE"
    assert result.issues[0].kind == "HIGH_PRESSURE"


def test_step_memory_summary_primary_uses_rule_priority() -> None:
    metric = _rising_memory_metric(skew_pct=0.4)
    result = build_step_memory_summary_diagnosis_result(
        [metric],
        gpu_total_bytes=6.1 * 1024.0 * 1024.0 * 1024.0,
    )

    assert result.primary.kind == "HIGH_PRESSURE"
    assert [issue.kind for issue in result.issues] == [
        "HIGH_PRESSURE",
        "IMBALANCE",
        "CREEP_CONFIRMED",
    ]


def test_step_memory_summary_primary_for_each_non_pressure_issue() -> None:
    imbalance = build_step_memory_summary_diagnosis_result(
        [
            _memory_metric(
                worst_peak=100.0,
                median_peak=70.0,
                skew_pct=0.3,
                steps_used=60,
            )
        ],
        gpu_total_bytes=250.0,
    )
    assert imbalance.primary.kind == "IMBALANCE"

    confirmed = build_step_memory_summary_diagnosis_result(
        [_rising_memory_metric()],
        gpu_total_bytes=100.0 * 1024.0 * 1024.0 * 1024.0,
    )
    assert confirmed.primary.kind == "CREEP_CONFIRMED"

    early = build_step_memory_summary_diagnosis_result(
        [
            _rising_memory_metric(
                end=4.1 * 1024.0 * 1024.0 * 1024.0,
            )
        ],
        gpu_total_bytes=100.0 * 1024.0 * 1024.0 * 1024.0,
    )
    assert early.primary.kind == "CREEP_EARLY"

    balanced = build_step_memory_summary_diagnosis_result(
        [_memory_metric(worst_peak=90.0, median_peak=88.0, steps_used=60)],
        gpu_total_bytes=1000.0,
    )
    assert balanced.primary.kind == "BALANCED"

    no_data = build_step_memory_summary_diagnosis_result([])
    assert no_data.primary.kind == "NO_DATA"


def test_step_memory_issue_sort_uses_domain_priority() -> None:
    issues = (
        DiagnosticIssue(
            kind="CREEP_CONFIRMED",
            status="MEMORY CREEP",
            severity="warn",
            summary="creep",
            action="check",
            score=100.0,
        ),
        DiagnosticIssue(
            kind="HIGH_PRESSURE",
            status="HIGH PRESSURE",
            severity="warn",
            summary="pressure",
            action="reduce",
            score=0.93,
        ),
        DiagnosticIssue(
            kind="IMBALANCE",
            status="IMBALANCE",
            severity="warn",
            summary="imbalance",
            action="inspect",
            score=0.4,
        ),
    )

    assert [
        issue.kind for issue in sort_step_memory_summary_issues(issues)
    ] == [
        "HIGH_PRESSURE",
        "IMBALANCE",
        "CREEP_CONFIRMED",
    ]


def test_step_memory_summary_ignores_low_pressure_skew() -> None:
    result = build_step_memory_summary_diagnosis_result(
        [
            _memory_metric(
                worst_peak=26.0,
                median_peak=21.0,
                skew_pct=0.24,
                steps_used=60,
            )
        ],
        gpu_total_bytes=800.0,
    )

    assert result.primary.kind == "BALANCED"
    assert result.issues[0].kind == "BALANCED"


def _render_rich_text(renderable) -> str:
    console = Console(
        force_terminal=False,
        color_system=None,
        width=240,
        record=True,
    )
    console.print(renderable)
    lines = [
        line.strip().strip("│").strip()
        for line in console.export_text().splitlines()
    ]
    return " ".join(line for line in lines if line)


def _write_step_memory_sqlite(
    path: str,
    *,
    steps: list[int],
    reserved_values: list[float],
    alloc_values: list[float],
    gpu_total_bytes: float = 32.0 * 1024**3,
) -> None:
    with sqlite_database(path, init_summary_schema) as conn:
        insert_process_sample(
            conn,
            row_id=1,
            rank=0,
            ts=1_700_000_000.0,
            gpu_available=True,
            gpu_count=1,
            world_size=1,
            local_world_size=1,
            gpu_mem_total_bytes=gpu_total_bytes,
        )
        for idx, (step, reserved, alloc) in enumerate(
            zip(steps, reserved_values, alloc_values), start=1
        ):
            insert_step_memory_sample(
                conn,
                row_id=idx,
                rank=0,
                step=step,
                alloc=alloc,
                reserved=reserved,
                world_size=1,
                local_world_size=1,
            )


def test_creep_note_uses_band_delta_not_endpoint_noise() -> None:
    gib = float(1024**3)
    steps = list(range(60))
    # First point spikes above the final point so endpoint delta is negative,
    # while baseline < middle < recent bands clearly increase by >1 GiB.
    worst = [4.0 * gib + (2.0 * gib) * (idx / 59.0) for idx in range(60)]
    worst[0] = 8.0 * gib
    median = [value * 0.8 for value in worst]
    metric = StepMemoryCombinedMetric(
        metric="peak_reserved",
        device="cuda:0",
        series=StepMemoryCombinedSeries(
            steps=steps,
            median=median,
            worst=worst,
        ),
        summary=StepMemoryCombinedSummary(
            window_size=60,
            steps_used=60,
            median_peak=max(median),
            worst_peak=max(worst),
            worst_rank=0,
            skew_ratio=0.0,
            skew_pct=0.0,
        ),
        coverage=StepMemoryCombinedCoverage(
            expected_steps=60,
            steps_used=60,
            completed_step=59,
            world_size=1,
            ranks_present=1,
            incomplete=False,
        ),
    )

    diag = build_step_memory_diagnosis([metric], gpu_total_bytes=32.0 * gib)
    assert diag.kind == "CREEP_CONFIRMED"
    assert diag.note is not None
    assert "peak reserved:" in diag.note
    assert "/step" in diag.note
    assert "60 obs, span 59 steps, 0 gaps" in diag.note


def test_creep_note_uses_actual_step_id_span_when_steps_have_gaps() -> None:
    gib = float(1024**3)
    mib = float(1024**2)
    steps = list(range(0, 100, 2))
    worst = [4.0 * gib + 1.0 * mib * step for step in steps]
    median = [value * 0.5 for value in worst]

    ev = evaluate_step_memory_window_creep(
        worst_series_bytes=worst,
        median_series_bytes=median,
        steps_used=len(steps),
        thresholds=LIVE_STEP_MEMORY_POLICY.thresholds,
        steps=steps,
    )
    assert ev.observation_count == 50
    assert ev.step_span == 98
    assert ev.gap_count == 49
    assert ev.avg_growth_bytes_per_step == pytest.approx(1.0 * mib)

    metric = StepMemoryCombinedMetric(
        metric="peak_reserved",
        device="cuda:0",
        series=StepMemoryCombinedSeries(
            steps=steps,
            median=median,
            worst=worst,
        ),
        summary=StepMemoryCombinedSummary(
            window_size=len(steps),
            steps_used=len(steps),
            median_peak=max(median),
            worst_peak=max(worst),
            worst_rank=0,
            skew_ratio=0.0,
            skew_pct=0.0,
        ),
        coverage=StepMemoryCombinedCoverage(
            expected_steps=len(steps),
            steps_used=len(steps),
            completed_step=steps[-1],
            world_size=1,
            ranks_present=1,
            incomplete=False,
        ),
    )

    live = build_step_memory_diagnosis([metric])
    summary = build_step_memory_summary_diagnosis_result([metric])
    dash = build_model_diagnostics_payload(step_memory_metrics=[metric])
    dash_item = next(i for i in dash.items if i.source == "step_memory")

    assert live.kind == "CREEP_EARLY"
    assert live.note is not None
    assert "~1.00 MiB/step" in live.note
    assert "50 obs, span 98 steps, 49 gaps" in live.note
    assert summary.primary.note == live.note
    assert summary.issues[0].evidence["note"] == live.note
    assert dash_item.note == live.note


def test_creep_note_and_evidence_follow_selected_metric_and_unknown_span() -> (
    None
):
    gib = float(1024**3)
    steps = list(range(60))
    flat_reserved = [6.0 * gib] * 60
    rising_alloc = [2.0 * gib + (1.5 * gib) * (idx / 59.0) for idx in steps]

    alloc_metric = StepMemoryCombinedMetric(
        metric="peak_allocated",
        device="cuda:0",
        series=StepMemoryCombinedSeries(
            steps=steps,
            median=[v * 0.9 for v in rising_alloc],
            worst=rising_alloc,
        ),
        summary=StepMemoryCombinedSummary(
            window_size=60,
            steps_used=60,
            median_peak=max(rising_alloc) * 0.9,
            worst_peak=max(rising_alloc),
            worst_rank=0,
            skew_ratio=0.0,
            skew_pct=0.0,
        ),
        coverage=StepMemoryCombinedCoverage(
            expected_steps=60,
            steps_used=60,
            completed_step=59,
            world_size=1,
            ranks_present=1,
            incomplete=False,
        ),
    )
    reserved_metric = StepMemoryCombinedMetric(
        metric="peak_reserved",
        device="cuda:0",
        series=StepMemoryCombinedSeries(
            steps=steps,
            median=flat_reserved,
            worst=flat_reserved,
        ),
        summary=StepMemoryCombinedSummary(
            window_size=60,
            steps_used=60,
            median_peak=6.0 * gib,
            worst_peak=6.0 * gib,
            worst_rank=0,
            skew_ratio=0.0,
            skew_pct=0.0,
        ),
        coverage=alloc_metric.coverage,
    )

    dash = build_model_diagnostics_payload(
        step_memory_metrics=[reserved_metric, alloc_metric],
        gpu_total_bytes=32.0 * gib,
    )
    item = next(i for i in dash.items if i.source == "step_memory")
    assert item.kind == "CREEP_CONFIRMED"
    assert item.note is not None
    assert item.note.startswith("peak allocated:")
    assert float(item.evidence["trend"].rstrip("%")) > 0.0

    # Non-monotonic or boolean (including np.bool_) step IDs cannot yield
    # a valid per-step rate.
    import numpy as np

    bad_ev = evaluate_step_memory_window_creep(
        worst_series_bytes=rising_alloc,
        median_series_bytes=rising_alloc,
        steps_used=60,
        thresholds=LIVE_STEP_MEMORY_POLICY.thresholds,
        steps=[1] * 60,
    )
    assert bad_ev.avg_growth_bytes_per_step is None
    assert bad_ev.step_span is None

    np_bool_ev = evaluate_step_memory_window_creep(
        worst_series_bytes=rising_alloc,
        median_series_bytes=rising_alloc,
        steps_used=60,
        thresholds=LIVE_STEP_MEMORY_POLICY.thresholds,
        steps=[np.bool_(False)] + [np.bool_(True)] + list(range(2, 60)),
    )
    assert np_bool_ev.avg_growth_bytes_per_step is None
    assert np_bool_ev.step_span is None

    # Custom warmup_frac > 0 uses the same post-warmup observation count
    # whether or not step IDs are present.
    warmup_thresholds = StepMemoryDiagnosisThresholds(
        trend=TrendConfig(min_points=50, bands=TrendBands(warmup_frac=0.10))
    )
    with_steps = evaluate_step_memory_window_creep(
        worst_series_bytes=rising_alloc,
        median_series_bytes=rising_alloc,
        steps_used=60,
        thresholds=warmup_thresholds,
        steps=steps,
    )
    without_steps = evaluate_step_memory_window_creep(
        worst_series_bytes=rising_alloc,
        median_series_bytes=rising_alloc,
        steps_used=60,
        thresholds=warmup_thresholds,
        steps=None,
    )
    assert (
        with_steps.observation_count == without_steps.observation_count == 54
    )

    bad_metric = StepMemoryCombinedMetric(
        metric="peak_allocated",
        device="cuda:0",
        series=StepMemoryCombinedSeries(
            steps=[1] * 60,
            median=rising_alloc,
            worst=rising_alloc,
        ),
        summary=alloc_metric.summary,
        coverage=alloc_metric.coverage,
    )
    bad_diag = build_step_memory_diagnosis([bad_metric])
    assert bad_diag.note is not None
    assert "/step" not in bad_diag.note
    assert "60 obs, step span unknown" in bad_diag.note


@pytest.mark.parametrize(
    ("expected_kind", "delta_gib"),
    [
        ("CREEP_EARLY", 0.2),
        ("CREEP_CONFIRMED", 2.0),
    ],
)
def test_step_memory_creep_end_to_end_note_parity(
    tmp_path,
    expected_kind: str,
    delta_gib: float,
) -> None:
    gib = float(1024**3)
    steps = [idx * 2 for idx in range(55)]
    reserved = [
        4.0 * gib + (delta_gib * gib) * (idx / 54.0) for idx in range(55)
    ]
    alloc = [2.0 * gib] * 55
    db_path = str(tmp_path / f"{expected_kind.lower()}.db")
    _write_step_memory_sqlite(
        db_path,
        steps=steps,
        reserved_values=reserved,
        alloc_values=alloc,
    )

    cli_text = _render_rich_text(
        StepMemoryRenderer(db_path).get_panel_renderable()
    )
    dash = ModelDiagnosticsRenderer(db_path).get_dashboard_renderable(
        live_result_from_window(StepTimeWindow(), freshness="cold")
    )
    dash_item = next(i for i in dash["items"] if i["source"] == "step_memory")
    summary = StepMemorySummarySection().build(db_path).payload

    assert dash_item["kind"] == expected_kind
    assert summary["diagnosis"]["kind"] == expected_kind
    canonical_note = dash_item["note"]
    assert canonical_note is not None
    assert "GiB" in canonical_note
    assert "55 obs, span 108 steps, 54 gaps" in canonical_note
    assert summary["diagnosis"]["evidence"]["note"] == canonical_note
    assert canonical_note in cli_text


def test_step_memory_insufficient_steps_has_no_note(tmp_path) -> None:
    gib = float(1024**3)
    steps = list(range(10))
    reserved = [4.0 * gib + 0.1 * gib * idx for idx in steps]
    db_path = str(tmp_path / "insufficient.db")
    _write_step_memory_sqlite(
        db_path,
        steps=steps,
        reserved_values=reserved,
        alloc_values=[2.0 * gib] * 10,
    )

    dash = ModelDiagnosticsRenderer(db_path).get_dashboard_renderable(
        live_result_from_window(StepTimeWindow(), freshness="cold")
    )
    dash_item = next(i for i in dash["items"] if i["source"] == "step_memory")
    summary = StepMemorySummarySection().build(db_path).payload
    assert dash_item["kind"] == "NO_DATA"
    assert dash_item["note"] is None
    assert summary["diagnosis"]["kind"] == "NO_DATA"
    assert "note" not in summary["diagnosis"]["evidence"]


def test_stale_step_memory_metrics_label_notes(tmp_path) -> None:
    gib = float(1024**3)
    steps = list(range(60))
    reserved = [4.0 * gib + (2.0 * gib) * (idx / 59.0) for idx in steps]
    alloc = [2.0 * gib] * 60
    db_path = str(tmp_path / "stale_mem.db")
    _write_step_memory_sqlite(
        db_path,
        steps=steps,
        reserved_values=reserved,
        alloc_values=alloc,
    )

    dash_renderer = ModelDiagnosticsRenderer(db_path)
    fresh_dash = dash_renderer.get_dashboard_renderable(
        live_result_from_window(StepTimeWindow(), freshness="cold")
    )
    fresh_note = next(
        i for i in fresh_dash["items"] if i["source"] == "step_memory"
    )["note"]
    assert fresh_note is not None
    assert not fresh_note.startswith("Stale metrics:")

    cli_renderer = StepMemoryRenderer(db_path)
    _ = cli_renderer.get_panel_renderable()

    with sqlite_database(db_path) as conn:
        conn.execute("DELETE FROM step_memory_samples;")

    stale_dash = dash_renderer.get_dashboard_renderable(
        live_result_from_window(StepTimeWindow(), freshness="cold")
    )
    stale_dash_note = next(
        i for i in stale_dash["items"] if i["source"] == "step_memory"
    )["note"]
    assert stale_dash_note == f"Stale metrics: {fresh_note}"

    stale_cli_text = _render_rich_text(cli_renderer.get_panel_renderable())
    assert f"Stale metrics: {fresh_note}" in stale_cli_text

    # Stale rank reporting also labels the note.
    formatter = StepMemoryRichFormatter()
    cached_payload = cli_renderer._cached
    assert cached_payload is not None
    stale_rank_text = _render_rich_text(
        formatter.format(
            StepMemoryCombinedResult(
                metrics=cached_payload.metrics,
                status_message="OK",
                gpu_total_bytes=cached_payload.gpu_total_bytes,
                rank_reporting=(
                    RankReporting(
                        global_rank=0, age_s=25.0, freshness="stale"
                    ),
                ),
            )
        )
    )
    assert f"Stale metrics: {fresh_note}" in stale_rank_text


def test_residual_heavy_end_to_end_note_parity_and_stale_bridging(
    tmp_path,
) -> None:
    scenario = next(s for s in SCENARIOS if s.name == "measured_zero_forward")
    db_path = tmp_path / "residual_heavy.db"
    create_step_time_database(db_path, scenario)

    session = LiveStepTimeSession(
        str(db_path),
        request=StepTimeLoadRequest(
            window_size=len(scenario.steps),
            lookback_factor=4,
        ),
    )
    live = session.refresh()
    assert live.freshness == "live"
    assert live.analysis.diagnosis.primary.kind == "RESIDUAL_HEAVY"

    cli_text = _render_rich_text(StepTimeRenderer(session).render(live))
    dash_renderer = ModelDiagnosticsRenderer(str(db_path))
    dash = dash_renderer.get_dashboard_renderable(live)
    dash_item = next(i for i in dash["items"] if i["source"] == "step_time")

    expected_note = (
        "residual_ms = selected traced_step_time_ms - h2d_ms - compute_ms."
    )
    assert dash_item["note"] == expected_note
    assert expected_note in cli_text

    with sqlite_database(str(db_path)) as conn:
        conn.execute("DELETE FROM step_time_samples;")

    bridged = session.refresh()
    assert bridged.freshness == "bridged"
    bridged_cli_text = _render_rich_text(
        StepTimeRenderer(session).render(bridged)
    )
    bridged_dash = dash_renderer.get_dashboard_renderable(bridged)
    bridged_item = next(
        i for i in bridged_dash["items"] if i["source"] == "step_time"
    )

    assert bridged_item["note"] == f"Stale metrics: {expected_note}"
    assert f"Stale metrics: {expected_note}" in bridged_cli_text
