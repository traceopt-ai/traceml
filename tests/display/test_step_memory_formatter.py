import pytest
from rich.console import Console
from rich.panel import Panel

from traceml_ai.diagnostics.step_memory import (
    LIVE_STEP_MEMORY_POLICY,
    StepMemoryDiagnosis,
)
from traceml_ai.diagnostics.step_memory_formatters import (
    format_cli_diagnosis,
    format_dashboard_diagnosis,
)
from traceml_ai.diagnostics.step_time.api import StepDiagnosis
from traceml_ai.measurements.step_memory import (
    StepMemoryCombinedCoverage,
    StepMemoryCombinedMetric,
    StepMemoryCombinedSeries,
    StepMemoryCombinedSummary,
)
from traceml_ai.renderers.step_memory.formatter import StepMemoryRichFormatter
from traceml_ai.renderers.step_memory.schema import StepMemoryCombinedResult
from traceml_ai.renderers.step_time.renderer import (
    format_cli_diagnosis as format_step_time_cli_diagnosis,
)


def _metric(
    name: str,
    *,
    world_size: int,
    ranks_present: int,
    median_peak: float = 1024.0,
    worst_peak: float = 2048.0,
    worst_rank: int | None = 1,
    skew_pct: float = 1.0,
) -> StepMemoryCombinedMetric:
    return StepMemoryCombinedMetric(
        metric=name,
        device="cuda:0",
        series=StepMemoryCombinedSeries(
            steps=[1, 2, 3, 4, 5, 6],
            median=[512.0, 512.0, 512.0, 1024.0, 1024.0, 1024.0],
            worst=[1024.0, 1024.0, 1024.0, 2048.0, 2048.0, 2048.0],
        ),
        summary=StepMemoryCombinedSummary(
            window_size=6,
            steps_used=6,
            median_peak=median_peak,
            worst_peak=worst_peak,
            worst_rank=worst_rank,
            skew_ratio=skew_pct,
            skew_pct=skew_pct,
        ),
        coverage=StepMemoryCombinedCoverage(
            expected_steps=6,
            steps_used=6,
            completed_step=6,
            world_size=world_size,
            ranks_present=ranks_present,
            incomplete=False,
        ),
    )


def _render_text(panel: Panel) -> str:
    console = Console(
        force_terminal=True,
        color_system=None,
        width=140,
        record=True,
    )
    console.print(panel)
    return console.export_text()


def test_step_memory_formatter_renders_empty_state() -> None:
    formatter = StepMemoryRichFormatter()

    panel = formatter.format(
        StepMemoryCombinedResult(
            metrics=[],
            status_message="Waiting for memory samples",
        )
    )

    assert isinstance(panel, Panel)
    assert "Model Step Memory" in _render_text(panel)
    assert "Waiting for memory samples" in _render_text(panel)


def test_step_memory_formatter_uses_live_policy(monkeypatch) -> None:
    import traceml_ai.renderers.step_memory.formatter as formatter_module

    captured = {}

    def fake_diagnosis(metrics, *, thresholds, **kwargs):
        captured["thresholds"] = thresholds
        return object()

    monkeypatch.setattr(
        formatter_module,
        "build_step_memory_diagnosis",
        fake_diagnosis,
    )
    monkeypatch.setattr(
        formatter_module,
        "format_cli_diagnosis",
        lambda diagnosis: "Diagnosis: TEST",
    )

    StepMemoryRichFormatter().format(
        StepMemoryCombinedResult(
            metrics=[
                _metric(
                    "peak_reserved",
                    world_size=1,
                    ranks_present=1,
                )
            ],
            status_message="",
        )
    )

    assert captured["thresholds"] is LIVE_STEP_MEMORY_POLICY.thresholds


def test_step_memory_formatter_renders_single_rank_shape() -> None:
    formatter = StepMemoryRichFormatter()

    text = _render_text(
        formatter.format(
            StepMemoryCombinedResult(
                metrics=[
                    _metric(
                        "peak_reserved",
                        world_size=1,
                        ranks_present=1,
                    ),
                    _metric(
                        "peak_allocated",
                        world_size=1,
                        ranks_present=1,
                    ),
                ],
                status_message="",
            )
        )
    )

    assert "Peak Allocated" in text
    assert "Peak Reserved" in text
    assert "Peak (max/6)" in text
    assert "Head/Tail Delta" in text
    assert "Median Peak" not in text
    assert "Peaks = max over last K aligned steps for the only rank." in text


def test_step_memory_formatter_renders_multi_rank_shape() -> None:
    formatter = StepMemoryRichFormatter()

    text = _render_text(
        formatter.format(
            StepMemoryCombinedResult(
                metrics=[
                    _metric(
                        "peak_allocated",
                        world_size=4,
                        ranks_present=4,
                    ),
                    _metric(
                        "peak_reserved",
                        world_size=4,
                        ranks_present=4,
                    ),
                ],
                status_message="",
            )
        )
    )

    assert "Median Peak (max/6)" in text
    assert "Worst Peak (max/6)" in text
    assert "Worst Rank" in text
    assert "r1" in text
    assert "Skew (%)" in text
    assert "Head/Tail Delta (worst)" in text
    assert (
        "Peaks = per-rank max over last K; median/worst = across ranks."
        in text
    )


@pytest.mark.parametrize("empty_note", (None, "", "   "))
def test_cli_and_dashboard_formatters_omit_empty_notes(
    empty_note: str | None,
) -> None:
    mem_diag = StepMemoryDiagnosis(
        kind="BALANCED",
        severity="info",
        status="BALANCED",
        reason="Steady.",
        action="Keep monitoring.",
        metric="peak_reserved",
        steps_used=60,
        note=empty_note,
    )
    time_diag = StepDiagnosis(
        kind="BALANCED",
        severity="info",
        status="BALANCED",
        reason="Steady.",
        action="Keep monitoring.",
        steps_used=60,
        note=empty_note,
    )

    assert "Stats:" not in format_cli_diagnosis(mem_diag)
    assert "*Stats:*" not in format_dashboard_diagnosis(mem_diag)
    assert "Note:" not in format_step_time_cli_diagnosis(time_diag)


def test_cli_formatters_escape_markup_and_truncate_over_length_notes() -> None:
    over_long = "N" * 200
    markup_note = "[red]raw[/red] value"

    mem_long = StepMemoryDiagnosis(
        kind="CREEP_CONFIRMED",
        severity="warn",
        status="MEMORY CREEP",
        reason="Rising.",
        action="Inspect.",
        metric="peak_reserved",
        steps_used=60,
        note=over_long,
    )
    mem_markup = StepMemoryDiagnosis(
        kind="CREEP_CONFIRMED",
        severity="warn",
        status="MEMORY CREEP",
        reason="Rising.",
        action="Inspect.",
        metric="peak_reserved",
        steps_used=60,
        note=markup_note,
    )
    time_long = StepDiagnosis(
        kind="RESIDUAL_HEAVY",
        severity="warn",
        status="RESIDUAL-HEAVY",
        reason="High residual.",
        action="Inspect.",
        steps_used=60,
        note=over_long,
    )
    time_markup = StepDiagnosis(
        kind="RESIDUAL_HEAVY",
        severity="warn",
        status="RESIDUAL-HEAVY",
        reason="High residual.",
        action="Inspect.",
        steps_used=60,
        note=markup_note,
    )

    for text in (
        format_cli_diagnosis(mem_long),
        format_dashboard_diagnosis(mem_long),
        format_step_time_cli_diagnosis(time_long),
    ):
        assert "N" * 127 + "…" in text
        assert "N" * 128 not in text

    console = Console(
        force_terminal=False, color_system=None, width=140, record=True
    )
    console.print(format_cli_diagnosis(mem_markup))
    console.print(format_step_time_cli_diagnosis(time_markup))
    rendered = console.export_text()
    assert rendered.count("[red]raw[/red] value") == 2
