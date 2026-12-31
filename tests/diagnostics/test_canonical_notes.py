"""One diagnosis gives one note in the terminal, dashboard and summary.

The note describes the metric, trend bands and step IDs that triggered the
diagnosis, and says when an earlier tick measured them (issue #383).
"""

from __future__ import annotations

import html
from typing import Sequence

import pytest
from rich.console import Console
from tests.sqlite_fixtures import (
    init_summary_schema,
    insert_process_sample,
    insert_step_memory_sample,
    sqlite_database,
)
from tests.step_time.factories import live_result_from_window
from tests.step_time.scenarios import (
    SCENARIOS_BY_NAME,
    create_step_time_database,
)

from traceml_ai.diagnostics.model_diagnostics import (
    build_model_diagnostics_payload,
)
from traceml_ai.diagnostics.step_memory import (
    StepMemoryDiagnosis,
    build_step_memory_diagnosis,
)
from traceml_ai.diagnostics.step_memory_formatters import (
    format_cli_diagnosis as format_memory_diagnosis,
)
from traceml_ai.diagnostics.step_time.api import StepDiagnosis
from traceml_ai.measurements.step_memory import (
    StepMemoryCombinedCoverage,
    StepMemoryCombinedMetric,
    StepMemoryCombinedSeries,
    StepMemoryCombinedSummary,
)
from traceml_ai.renderers.model_diagnostics.renderer import (
    ModelDiagnosticsRenderer,
)
from traceml_ai.renderers.step_memory.renderer import StepMemoryRenderer
from traceml_ai.renderers.step_time.renderer import (
    StepTimeRenderer,
)
from traceml_ai.renderers.step_time.renderer import (
    format_cli_diagnosis as format_time_diagnosis,
)
from traceml_ai.reporting.sections.step_memory import StepMemorySummarySection
from traceml_ai.step_time.model import StepTimeLoadRequest, StepTimeWindow
from traceml_ai.step_time.pipeline import LiveStepTimeSession

MIB = 1024.0**2
GIB = 1024.0**3


def _metric(
    worst: Sequence[float],
    *,
    name: str = "peak_reserved",
    steps: Sequence[int] | None = None,
) -> StepMemoryCombinedMetric:
    count = len(worst)
    steps = list(range(count) if steps is None else steps)
    return StepMemoryCombinedMetric(
        metric=name,
        device="cuda:0",
        series=StepMemoryCombinedSeries(
            steps=steps, median=list(worst), worst=list(worst)
        ),
        summary=StepMemoryCombinedSummary(
            window_size=count,
            steps_used=count,
            median_peak=max(worst),
            worst_peak=max(worst),
            worst_rank=0,
            skew_ratio=0.0,
            skew_pct=0.0,
        ),
        coverage=StepMemoryCombinedCoverage(
            expected_steps=count,
            steps_used=count,
            completed_step=steps[-1],
            world_size=1,
            ranks_present=1,
            incomplete=False,
        ),
    )


def _write_memory_run(
    path: str, *, steps: Sequence[int], reserved: Sequence[float]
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
            gpu_mem_total_bytes=32.0 * GIB,
        )
        for row_id, (step, value) in enumerate(zip(steps, reserved), start=1):
            insert_step_memory_sample(
                conn,
                row_id=row_id,
                rank=0,
                step=step,
                alloc=2.0 * GIB,
                reserved=value,
                world_size=1,
                local_world_size=1,
            )


def _clear(path: str, table: str) -> None:
    with sqlite_database(path) as conn:
        conn.execute(f"DELETE FROM {table}")


def _text(renderable) -> str:
    """Return the panel text without borders and line breaks."""
    console = Console(width=240, record=True, color_system=None)
    console.print(renderable)
    lines = console.export_text().splitlines()
    return " ".join(line.strip(" │") for line in lines)


def _dashboard_item(renderer: ModelDiagnosticsRenderer, step_time=None):
    live = step_time or live_result_from_window(
        StepTimeWindow(), freshness="cold"
    )
    source = "step_time" if step_time else "step_memory"
    items = renderer.get_dashboard_renderable(live)["items"]
    return next(item for item in items if item["source"] == source)


def test_creep_note_reports_the_bands_that_triggered_the_diagnosis() -> None:
    values = [4.0 * GIB + step * 10.0 * MIB for step in range(60)]
    # A startup peak above the last value: first to last, memory shrinks.
    values[0] = 5.0 * GIB

    diagnosis = build_step_memory_diagnosis([_metric(values)])

    assert diagnosis.kind == "CREEP_EARLY"
    assert diagnosis.note == (
        "peak reserved: 4.19 GiB -> 4.55 GiB "
        "(+369 MiB, +8.6%, ~6.84 MiB/step) over 60 steps, 0 missing"
    )


def test_creep_note_divides_the_growth_by_step_ids() -> None:
    steps = range(0, 100, 2)
    values = [4.0 * GIB + step * MIB for step in steps]

    diagnosis = build_step_memory_diagnosis([_metric(values, steps=steps)])

    assert "~1.00 MiB/step) over 50 steps, 49 missing" in diagnosis.note


def test_dashboard_evidence_shows_the_diagnosed_metric() -> None:
    reserved = _metric([6.0 * GIB] * 60)
    allocated = _metric(
        [2.0 * GIB + step * 40.0 * MIB for step in range(60)],
        name="peak_allocated",
    )

    payload = build_model_diagnostics_payload(
        step_memory_metrics=[reserved, allocated]
    )

    item = next(i for i in payload.items if i.source == "step_memory")
    assert item.note.startswith("peak allocated: ")
    assert item.evidence["trend"] in item.note


def test_dashboard_evidence_shows_reserved_before_a_diagnosis() -> None:
    allocated = _metric([16.0 * GIB] * 49, name="peak_allocated")
    reserved = _metric([30.0 * GIB] * 49)

    payload = build_model_diagnostics_payload(
        step_memory_metrics=[allocated, reserved],
        gpu_total_bytes=32.0 * GIB,
    )

    item = next(i for i in payload.items if i.source == "step_memory")
    assert item.kind == "NO_DATA"
    assert item.evidence["pressure"] == "93.8%"


def test_dashboard_row_shows_the_action_and_note() -> None:
    section = pytest.importorskip(
        "traceml_ai.aggregator.display_drivers.nicegui_sections"
        ".model_diagnostics_section"
    )
    metric = _metric([4.0 * GIB + step * 40.0 * MIB for step in range(60)])
    payload = build_model_diagnostics_payload(step_memory_metrics=[metric])
    item = next(
        i for i in payload.to_dict()["items"] if i["source"] == "step_memory"
    )

    row = section._row_html(item)

    assert f"Next: {html.escape(item['action'])}" in row
    assert html.escape(item["note"]) in row


@pytest.mark.parametrize(
    ("kind", "growth"),
    [("CREEP_EARLY", 0.2 * GIB), ("CREEP_CONFIRMED", 2.0 * GIB)],
)
def test_creep_note_is_the_same_on_every_surface(
    tmp_path, kind: str, growth: float
) -> None:
    db_path = str(tmp_path / "run.db")
    steps = range(0, 110, 2)
    _write_memory_run(
        db_path,
        steps=steps,
        reserved=[4.0 * GIB + growth * step / 108.0 for step in steps],
    )

    item = _dashboard_item(ModelDiagnosticsRenderer(db_path))
    terminal = _text(StepMemoryRenderer(db_path).get_panel_renderable())
    summary = StepMemorySummarySection().build(db_path).payload["diagnosis"]

    assert item["kind"] == summary["kind"] == kind
    assert item["note"].endswith("over 55 steps, 54 missing")
    assert item["note"] == summary["evidence"]["note"]
    assert item["note"] in terminal


def test_short_memory_window_has_no_note(tmp_path) -> None:
    db_path = str(tmp_path / "run.db")
    steps = range(10)
    _write_memory_run(
        db_path,
        steps=steps,
        reserved=[(4.0 + 0.1 * step) * GIB for step in steps],
    )

    item = _dashboard_item(ModelDiagnosticsRenderer(db_path))
    summary = StepMemorySummarySection().build(db_path).payload["diagnosis"]

    assert item["kind"] == summary["kind"] == "NO_DATA"
    assert item["note"] is None
    assert "note" not in summary["evidence"]


@pytest.mark.parametrize(
    ("kind", "growth"),
    [("CREEP_EARLY", 4.0 * MIB), ("CREEP_CONFIRMED", 40.0 * MIB)],
)
def test_held_memory_metrics_label_the_note(
    tmp_path, kind: str, growth: float
) -> None:
    db_path = str(tmp_path / "run.db")
    steps = range(60)
    _write_memory_run(
        db_path,
        steps=steps,
        reserved=[4.0 * GIB + step * growth for step in steps],
    )
    dashboard = ModelDiagnosticsRenderer(db_path)
    terminal = StepMemoryRenderer(db_path)
    late_terminal = StepMemoryRenderer(db_path)
    item = _dashboard_item(dashboard)
    note = item["note"]
    assert item["kind"] == kind
    assert note in _text(terminal.get_panel_renderable())
    assert note in _text(late_terminal.get_panel_renderable())

    _clear(db_path, "step_memory_samples")

    label = f"Stale metrics: {note}"
    assert _dashboard_item(dashboard)["note"] == label
    assert label in _text(terminal.get_panel_renderable())
    # The renderer holds the figures longer than the computer does. This one
    # has not rendered held figures yet, so it must add the label itself.
    late_terminal._computer._cli._last_ok = None
    assert label in _text(late_terminal.get_panel_renderable())


def test_residual_note_is_shared_and_labelled_when_bridged(tmp_path) -> None:
    scenario = SCENARIOS_BY_NAME["measured_zero_forward"]
    db_path = str(tmp_path / "run.db")
    create_step_time_database(tmp_path / "run.db", scenario)
    session = LiveStepTimeSession(
        db_path,
        request=StepTimeLoadRequest(
            window_size=len(scenario.steps), lookback_factor=4
        ),
    )
    dashboard = ModelDiagnosticsRenderer(db_path)

    live = session.refresh()
    note = live.analysis.diagnosis.primary.note
    assert live.analysis.diagnosis.primary.kind == "RESIDUAL_HEAVY"
    assert _dashboard_item(dashboard, live)["note"] == note
    assert f"Note: {note}" in _text(StepTimeRenderer(session).render(live))

    _clear(db_path, "step_time_samples")

    bridged = session.refresh()
    assert bridged.freshness == "bridged"
    label = f"Stale metrics: {note}"
    assert _dashboard_item(dashboard, bridged)["note"] == label
    assert label in _text(StepTimeRenderer(session).render(bridged))


def _terminal_text(domain: str, note: str | None, reason: str = "Why") -> str:
    fields = {
        "severity": "warn",
        "status": "STATUS",
        "reason": reason,
        "action": "Act",
        "steps_used": 60,
        "note": note,
    }
    if domain == "memory":
        diagnosis = StepMemoryDiagnosis(
            kind="CREEP_CONFIRMED", metric="peak_reserved", **fields
        )
        return _text(format_memory_diagnosis(diagnosis))
    return _text(
        format_time_diagnosis(StepDiagnosis(kind="RESIDUAL_HEAVY", **fields))
    )


@pytest.mark.parametrize("domain", ("memory", "time"))
def test_terminal_shows_diagnosis_text_as_plain_text(domain: str) -> None:
    assert _terminal_text(domain, "  ").endswith("Next: Act")
    assert _terminal_text(domain, "N" * 200).endswith(" " + "N" * 127 + "…")

    text = _terminal_text(domain, "[red]a[/red]", reason="loss[0] [bold]")
    assert "Why: loss[0] [bold]" in text
    assert text.endswith("[red]a[/red]")
