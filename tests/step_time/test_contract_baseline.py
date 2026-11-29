# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Cross-surface characterization tests for the Step Time pipeline.

These tests freeze semantic contracts, not implementation layout. Every case
starts from the same SQLite scenario and reaches the real CLI, dashboard, and
final-summary adapters. Incidental Rich markup, timestamps, cache internals,
and dictionary ordering intentionally remain outside the golden surface.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import pytest
from rich.console import Console

from tests.step_time.factories import (
    rank_average,
    summary_step_events,
    window_from_events,
)
from tests.step_time.scenarios import (
    SCENARIOS,
    StepTimeScenario,
    create_step_time_database,
)
from traceml_ai.diagnostics.step_time.api import diagnose_step_time_window
from traceml_ai.diagnostics.step_time.policy import LIVE_STEP_TIME_POLICY
from traceml_ai.renderers.model_diagnostics.renderer import (
    ModelDiagnosticsRenderer,
)
from traceml_ai.renderers.step_memory.schema import StepMemoryCombinedResult
from traceml_ai.renderers.step_time import renderer as cli_renderer_module
from traceml_ai.renderers.step_time.renderer import StepTimeRenderer
from traceml_ai.reporting.compare import build_compare_payload
from traceml_ai.reporting.html.svg import phase_bar
from traceml_ai.reporting.sections.step_time import (
    STEP_TIME_METRIC_NAMES,
    StepTimeSummarySection,
)
from traceml_ai.step_time.model import StepTimeLoadRequest
from traceml_ai.step_time.pipeline import LiveStepTimeSession

_WINDOW_KEYS = {
    "input_wait",
    "h2d",
    "forward",
    "backward",
    "optimizer_step",
    "traced_step_time",
    "step_time",
    "residual_proxy",
}

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class DiagnosisGolden:
    """Stable diagnosis fields shared by live and final surfaces."""

    kind: str
    status: str
    severity: str
    worst_rank: int | None
    reference_rank: int
    issues: tuple[str, ...]
    score: float | None = None
    evidence: Mapping[str, Any] = field(default_factory=dict)


# Raw selected metrics already live beside each scenario. Only derived values
# need separate goldens; this avoids copying every fixture profile into the
# assertion table and keeps missing keys visible.
EXPECTED_DERIVED_TIMING: dict[str, dict[int, dict[str, float]]] = {
    "complete_gpu": {
        0: {"residual_proxy": 5.0, "step_time": 100.0},
        1: {"residual_proxy": 5.0, "step_time": 100.0},
    },
    "sparse_missing_forward": {
        0: {"residual_proxy": 5.0, "step_time": 100.0},
        1: {"step_time": 100.0},
    },
    "measured_zero_forward": {
        0: {"residual_proxy": 5.0, "step_time": 100.0},
        1: {"residual_proxy": 35.0, "step_time": 100.0},
    },
    "single_rank_cpu": {
        0: {"residual_proxy": 5.0, "step_time": 100.0},
    },
    "ddp_rank_straggler": {
        0: {"residual_proxy": 0.0, "step_time": 140.0},
        1: {"residual_proxy": 0.0, "step_time": 140.0},
    },
    "fsdp_rank_straggler": {
        0: {"residual_proxy": 0.0, "step_time": 140.0},
        1: {"residual_proxy": 0.0, "step_time": 160.0},
    },
}

EXPECTED_DIAGNOSIS: dict[str, DiagnosisGolden] = {
    "complete_gpu": DiagnosisGolden(
        kind="BALANCED",
        status="BALANCED",
        severity="info",
        worst_rank=0,
        reference_rank=1,
        issues=("BALANCED",),
    ),
    "sparse_missing_forward": DiagnosisGolden(
        kind="BALANCED",
        status="BALANCED",
        severity="info",
        worst_rank=0,
        reference_rank=1,
        issues=("BALANCED",),
    ),
    "measured_zero_forward": DiagnosisGolden(
        kind="RESIDUAL_HEAVY",
        status="RESIDUAL-HEAVY",
        severity="warn",
        worst_rank=0,
        reference_rank=1,
        issues=("RESIDUAL_HEAVY",),
        score=0.2,
    ),
    "single_rank_cpu": DiagnosisGolden(
        kind="BALANCED",
        status="BALANCED",
        severity="info",
        worst_rank=None,
        reference_rank=0,
        issues=("BALANCED",),
    ),
    "ddp_rank_straggler": DiagnosisGolden(
        kind="INPUT_STRAGGLER",
        status="INPUT STRAGGLER",
        severity="crit",
        worst_rank=0,
        reference_rank=1,
        issues=("INPUT_STRAGGLER", "INPUT_BOUND"),
        score=5.0 / 7.0,
        evidence={
            "culprit_rank": 0,
            "victim_rank": 1,
            "visible_metric": "backward",
        },
    ),
    "fsdp_rank_straggler": DiagnosisGolden(
        kind="INPUT_STRAGGLER",
        status="INPUT STRAGGLER",
        severity="warn",
        worst_rank=0,
        reference_rank=1,
        issues=("INPUT_STRAGGLER", "INPUT_BOUND"),
        score=0.75,
        evidence={
            "culprit_rank": 0,
            "victim_rank": 1,
            "visible_metric": "forward_backward",
        },
    ),
}

EXPECTED_METRIC_SUMMARIES: dict[
    str,
    dict[str, tuple[float, float, int, float | None]],
] = {
    "complete_gpu": {
        "traced_step_time": (95.0, 95.0, 0, 0.0),
        "step_time": (100.0, 100.0, 0, 0.0),
    },
    "sparse_missing_forward": {
        "forward": (30.0, 30.0, 0, None),
        "residual_proxy": (5.0, 5.0, 0, None),
        "traced_step_time": (95.0, 95.0, 0, 0.0),
        "step_time": (100.0, 100.0, 0, 0.0),
    },
    "measured_zero_forward": {
        "forward": (15.0, 30.0, 0, 1.0),
        "residual_proxy": (20.0, 35.0, 1, 0.75),
        "traced_step_time": (95.0, 95.0, 0, 0.0),
        "step_time": (100.0, 100.0, 0, 0.0),
    },
    "single_rank_cpu": {
        "traced_step_time": (95.0, 95.0, 0, None),
        "step_time": (100.0, 100.0, 0, None),
    },
    "ddp_rank_straggler": {
        "input_wait": (50.0, 100.0, 0, 1.0),
        "traced_step_time": (90.0, 140.0, 1, 5.0 / 9.0),
        "step_time": (140.0, 140.0, 0, 0.0),
    },
    "fsdp_rank_straggler": {
        "input_wait": (50.0, 100.0, 0, 1.0),
        "traced_step_time": (100.0, 160.0, 1, 0.6),
        "step_time": (150.0, 160.0, 1, 1.0 / 15.0),
    },
}

# Focused final-summary goldens. These pin public projection semantics without
# turning every formatting detail into a refactor constraint.
EXPECTED_PUBLIC_ROWS: dict[str, dict[int, dict[str, float | None]]] = {
    "complete_gpu": {
        0: {
            "step_time_ms": 100.0,
            "traced_step_time_ms": 95.0,
            "input_wait_ms": 5.0,
            "step_time_cpu_ms": 200.0,
            "step_time_gpu_ms": 100.0,
            "traced_step_time_cpu_ms": 190.0,
            "traced_step_time_gpu_ms": 95.0,
            "dataloader_fetch_cpu_ms": 10.0,
            "compute_ms": 85.0,
            "residual_ms": 5.0,
        }
    },
    "sparse_missing_forward": {
        1: {
            "forward_ms": None,
            "compute_ms": None,
            "residual_ms": None,
            "step_time_ms": 100.0,
            "traced_step_time_ms": 95.0,
            "step_time_cpu_ms": 100.0,
            "traced_step_time_cpu_ms": 95.0,
            "step_time_gpu_ms": None,
            "traced_step_time_gpu_ms": None,
        }
    },
    "measured_zero_forward": {
        1: {
            "forward_ms": 0.0,
            "compute_ms": 55.0,
            "residual_ms": 35.0,
        }
    },
    "single_rank_cpu": {
        0: {
            "input_wait_ms": 5.0,
            "step_time_ms": 100.0,
            "traced_step_time_ms": 95.0,
            "step_time_cpu_ms": 100.0,
            "traced_step_time_cpu_ms": 95.0,
            "step_time_gpu_ms": None,
            "traced_step_time_gpu_ms": None,
            "dataloader_fetch_cpu_ms": 5.0,
        }
    },
    "ddp_rank_straggler": {
        0: {
            "step_time_ms": 140.0,
            "traced_step_time_ms": 40.0,
            "step_time_cpu_ms": 140.0,
            "traced_step_time_cpu_ms": 40.0,
            "input_wait_ms": 100.0,
        },
        1: {
            "step_time_ms": 140.0,
            "traced_step_time_ms": 140.0,
            "step_time_cpu_ms": 140.0,
            "traced_step_time_cpu_ms": 140.0,
            "compute_ms": 140.0,
        },
    },
    "fsdp_rank_straggler": {
        0: {
            "step_time_ms": 140.0,
            "traced_step_time_ms": 40.0,
            "step_time_cpu_ms": 140.0,
            "traced_step_time_cpu_ms": 40.0,
            "input_wait_ms": 100.0,
        },
        1: {
            "step_time_ms": 160.0,
            "traced_step_time_ms": 160.0,
            "step_time_cpu_ms": 160.0,
            "traced_step_time_cpu_ms": 160.0,
            "compute_ms": 160.0,
        },
    },
}


@pytest.fixture(params=SCENARIOS, ids=lambda scenario: scenario.name)
def scenario_db(
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> tuple[StepTimeScenario, Path]:
    """Create one canonical scenario database for a contract test."""
    scenario: StepTimeScenario = request.param
    db_path = tmp_path / f"{scenario.name}.db"
    create_step_time_database(db_path, scenario)
    return scenario, db_path


def _assert_optional_float(actual: Any, expected: float | None) -> None:
    """Compare a possibly absent numeric contract value."""
    if expected is None:
        assert actual is None
    else:
        assert actual == pytest.approx(expected)


def test_canonical_window_matches_golden(
    scenario_db: tuple[StepTimeScenario, Path],
) -> None:
    """Freeze alignment, clock, sparsity, metrics, and diagnosis semantics."""
    scenario, db_path = scenario_db
    result = LiveStepTimeSession(
        str(db_path),
        request=StepTimeLoadRequest(
            window_size=len(scenario.steps),
            lookback_factor=4,
        ),
    ).refresh()

    window = result.analysis.window
    assert result.freshness == "live"
    assert window.training_strategy == scenario.training_strategy
    assert window.clock == scenario.clock
    assert window.steps == list(scenario.steps)
    assert window.rank_universe == tuple(sorted(scenario.profiles))
    assert window.coverage.expected_steps == len(scenario.steps)
    assert window.coverage.steps_used == len(scenario.steps)
    assert window.coverage.world_size == len(scenario.profiles)
    assert window.coverage.ranks_present == len(scenario.profiles)

    expected_rows = {
        rank: {
            **scenario.profiles[rank],
            **EXPECTED_DERIVED_TIMING[scenario.name][rank],
        }
        for rank in scenario.profiles
    }
    assert {facts.global_rank for facts in window.rank_facts} == set(
        expected_rows
    )
    for rank, expected in expected_rows.items():
        values = rank_average(window, rank)
        actual = {
            key: value
            for key in _WINDOW_KEYS
            if (value := values.value(key)) is not None
        }
        assert actual == pytest.approx(expected)

    for metric in _WINDOW_KEYS:
        expected_ranks = tuple(
            rank for rank, row in expected_rows.items() if metric in row
        )
        assert window.ranks_for(metric) == expected_ranks

    metrics = {metric.metric: metric for metric in window.metrics}
    for metric_name, expected in EXPECTED_METRIC_SUMMARIES[
        scenario.name
    ].items():
        median, worst, worst_rank, skew = expected
        metric = metrics[metric_name]
        assert metric.median_total == pytest.approx(median)
        assert metric.worst_total == pytest.approx(worst)
        assert metric.worst_rank == worst_rank
        _assert_optional_float(metric.skew_pct, skew)

    diagnosis = diagnose_step_time_window(
        window,
        policy=LIVE_STEP_TIME_POLICY,
    )
    expected = EXPECTED_DIAGNOSIS[scenario.name]
    assert diagnosis.primary.kind == expected.kind
    assert diagnosis.primary.status == expected.status
    assert diagnosis.primary.severity == expected.severity
    assert result.analysis.diagnosis.reference_rank == expected.reference_rank
    assert diagnosis.primary.worst_rank == expected.worst_rank
    assert diagnosis.primary.steps_used == len(scenario.steps)
    assert tuple(issue.kind for issue in diagnosis.issues) == expected.issues
    _assert_optional_float(diagnosis.issues[0].score, expected.score)
    for key, value in expected.evidence.items():
        assert diagnosis.issues[0].evidence[key] == value


@pytest.mark.parametrize(
    ("expected_ranks", "observed_ranks", "steps", "reference_rank"),
    [
        ((0, 1), (), 0, 0),  # Empty window
        ((7,), (7,), 1, 7),  # Measured single rank during warmup
        ((7,), (7,), 3, 7),  # A single observed rank never forms a pair
        ((0, 1), (0, 1), 1, 0),  # Distributed warmup skips pair selection
        ((0, 1), (0,), 3, 0),  # Only rank 0 reported
        ((0, 1), (1,), 1, 1),  # Only rank 1 reported, during warmup
        ((0, 1), (1,), 3, 1),  # Only rank 1 reported
    ],
)
def test_reference_rank_falls_back_to_lowest_observed_rank(
    expected_ranks: tuple[int, ...],
    observed_ranks: tuple[int, ...],
    steps: int,
    reference_rank: int,
) -> None:
    events = summary_step_events(input_wait_gpu=5.0, steps=steps)
    window = window_from_events(
        {rank: events for rank in observed_ranks},
        max_rows=max(1, steps),
        expected_ranks=expected_ranks,
    )

    result = diagnose_step_time_window(window, policy=LIVE_STEP_TIME_POLICY)
    assert result.reference_rank == reference_rank
    if observed_ranks:
        assert window.rank(reference_rank) is not None


def test_cli_dashboard_summary_diagnosis_parity(
    scenario_db: tuple[StepTimeScenario, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prove all user surfaces expose one diagnosis for the same window."""
    scenario, db_path = scenario_db
    captured: dict[str, Any] = {}

    def capture_cli(diagnosis: Any) -> str:
        captured["diagnosis"] = diagnosis
        return diagnosis.status

    monkeypatch.setattr(
        cli_renderer_module,
        "format_cli_diagnosis",
        capture_cli,
    )
    cli_renderer = StepTimeRenderer(
        LiveStepTimeSession(
            str(db_path),
            request=StepTimeLoadRequest(
                window_size=len(scenario.steps),
                lookback_factor=4,
            ),
        )
    )
    cli_renderer.get_panel_renderable()
    cli_diagnosis = captured["diagnosis"]

    dashboard_result = LiveStepTimeSession(
        str(db_path),
        request=StepTimeLoadRequest(
            window_size=len(scenario.steps),
            lookback_factor=4,
        ),
    ).refresh()
    dashboard_renderer = ModelDiagnosticsRenderer(str(db_path))
    monkeypatch.setattr(
        dashboard_renderer._step_memory,
        "compute_dashboard",
        lambda: StepMemoryCombinedResult(
            metrics=[],
            status_message="No GPU detected",
        ),
    )
    dashboard = dashboard_renderer.get_dashboard_renderable(dashboard_result)
    dashboard_diagnosis = next(
        item for item in dashboard["items"] if item["source"] == "step_time"
    )

    summary = StepTimeSummarySection().build(str(db_path)).payload
    summary_diagnosis = summary["diagnosis"]

    assert dashboard_diagnosis["kind"] == cli_diagnosis.kind
    assert summary_diagnosis["kind"] == cli_diagnosis.kind
    assert dashboard_diagnosis["status"] == cli_diagnosis.status
    assert summary_diagnosis["status"] == cli_diagnosis.status
    assert dashboard_diagnosis["severity"] == cli_diagnosis.severity
    assert summary_diagnosis["severity"] == cli_diagnosis.severity
    assert dashboard_diagnosis["reason"] == cli_diagnosis.reason
    assert summary_diagnosis["summary"] == cli_diagnosis.reason
    assert dashboard_diagnosis["action"] == cli_diagnosis.action
    assert summary_diagnosis["action"] == cli_diagnosis.action
    assert dashboard_diagnosis["steps_used"] == len(scenario.steps)
    assert summary["global"]["window"]["steps_analyzed"] == len(scenario.steps)

    expected_ranks = (
        [] if cli_diagnosis.worst_rank is None else [cli_diagnosis.worst_rank]
    )
    assert dashboard_diagnosis["worst_rank"] == cli_diagnosis.worst_rank
    assert summary_diagnosis["ranks"] == expected_ranks


def test_final_summary_projection_matches_golden(
    scenario_db: tuple[StepTimeScenario, Path],
) -> None:
    """Freeze public summary projection, especially absence versus zero."""
    scenario, db_path = scenario_db
    payload = StepTimeSummarySection().build(str(db_path)).payload

    window = payload["global"]["window"]
    assert window["alignment"] == "common_steps"
    assert window["steps_analyzed"] == len(scenario.steps)
    assert window["start_step"] == scenario.steps[0]
    assert window["end_step"] == scenario.steps[-1]
    assert window["completed_step"] == scenario.steps[-1]
    assert "window_size" not in window
    assert window["diagnosis_clock"] == scenario.clock

    metadata = payload["metadata"]
    assert metadata["global_ranks_seen"] == len(scenario.profiles)
    assert metadata["global_ranks_used"] == len(scenario.profiles)
    assert metadata["section_metric_names"] == STEP_TIME_METRIC_NAMES

    rows = payload["groups"]["rows"]
    assert set(rows) == {str(rank) for rank in scenario.profiles}
    for rank, expected_metrics in EXPECTED_PUBLIC_ROWS[scenario.name].items():
        metrics = rows[str(rank)]["metrics"]
        assert list(metrics) == STEP_TIME_METRIC_NAMES
        for metric, expected in expected_metrics.items():
            _assert_optional_float(metrics[metric], expected)

    # The same diagnosis object is projected as the first ordered issue.
    assert payload["diagnosis"] == payload["issues"][0]


def test_canonical_surface_values_share_one_step_time_contract(
    scenario_db: tuple[StepTimeScenario, Path],
    tmp_path: Path,
) -> None:
    """Keep CLI, summary, HTML, and compare on canonical outer Step Time."""
    scenario, db_path = scenario_db
    request = StepTimeLoadRequest(
        window_size=len(scenario.steps),
        lookback_factor=4,
    )
    live = LiveStepTimeSession(str(db_path), request=request).refresh()
    window = live.analysis.window
    summary = StepTimeSummarySection().build(str(db_path)).payload
    average = summary["global"]["average"]

    def rank_average(field: str) -> float | None:
        values = [
            getattr(facts.average, field)
            for facts in window.rank_facts
            if getattr(facts.average, field) is not None
        ]
        return None if not values else sum(values) / len(values)

    assert average["step_time_ms"] == pytest.approx(
        rank_average("step_time_ms")
    )
    assert average["traced_step_time_ms"] == pytest.approx(
        rank_average("traced_step_time_ms")
    )

    console = Console(record=True, width=140)
    renderer = StepTimeRenderer(
        LiveStepTimeSession(str(db_path), request=request)
    )
    console.print(renderer.get_panel_renderable())
    cli_text = console.export_text()
    assert "Step Time" in cli_text
    assert "Traced Step Time" in cli_text
    assert "STEP=traced" not in cli_text

    pytest.importorskip("nicegui")
    from traceml_ai.aggregator.display_drivers.nicegui_sections import (
        model_combined_section,
    )

    class _Element:
        def __init__(self) -> None:
            self.content = ""
            self.text = ""

        def style(self, _value: str) -> "_Element":
            return self

    dashboard = {
        "win": _Element(),
        "tree": _Element(),
        "_last_sig": None,
    }
    model_combined_section.update_model_combined_section(dashboard, live)
    reference_rank = live.analysis.diagnosis.reference_rank
    assert reference_rank is not None
    facts = window.rank(reference_rank)
    assert facts is not None
    step_ms = facts.average.step_time_ms
    assert step_ms is not None
    assert f"Step Time</td><td class='tml-num'>{step_ms:.1f} ms</td>" in (
        dashboard["tree"].content
    )
    assert f"{window.clock.upper()} clock" in dashboard["win"].text

    html = phase_bar({"global": {"average": average}}, schema_version=1.7)
    if average["step_time_ms"] in (None, 0.0):
        assert html == ""
    else:
        assert "<svg" in html

    direct_denominator = phase_bar(
        {
            "global": {
                "average": {
                    "step_time_ms": 200.0,
                    "input_wait_ms": 10.0,
                    "forward_ms": 10.0,
                }
            }
        },
        # 1.7 takes the canonical branch. A pre-1.7 reader would interpret
        # step_time_ms as traced time and produce a different denominator;
        # dedicated legacy-adapter coverage lives in test_svg.py.
        schema_version=1.7,
    )
    assert direct_denominator.count('width="5.00%"') == 2

    compare = build_compare_payload(
        lhs_payload={"schema_version": 1.7, "step_time": summary},
        rhs_payload={"schema_version": 1.7, "step_time": summary},
        lhs_path=tmp_path / "before.json",
        rhs_path=tmp_path / "after.json",
    )
    expected_clock = (
        "gpu" if average.get("step_time_gpu_ms") is not None else "cpu"
    )
    assert compare["sections"]["step_time"]["comparison_clock"] == (
        expected_clock
    )
    expected_key = f"step_time_{expected_clock}_ms"
    assert compare["sections"]["step_time"]["metrics"]["step_time_ms"][
        "lhs"
    ] == pytest.approx(average[expected_key])


def test_public_step_time_vocabulary_excludes_obsolete_terms() -> None:
    """Keep legacy timing names below explicit compatibility boundaries."""
    tracked = subprocess.run(
        ["git", "ls-files"],
        cwd=_PROJECT_ROOT,
        check=True,
        text=True,
        capture_output=True,
    ).stdout.splitlines()
    public_paths = [
        _PROJECT_ROOT / path
        for path in tracked
        if path == "README.md"
        or (path.startswith("docs/") and path.endswith(".md"))
        or path
        in {
            "src/traceml_ai/renderers/step_time/renderer.py",
            (
                "src/traceml_ai/aggregator/display_drivers/"
                "nicegui_sections/model_combined_section.py"
            ),
            "src/traceml_ai/reporting/final.py",
            "src/traceml_ai/reporting/primary_diagnosis.py",
            "src/traceml_ai/reporting/sections/step_time/builder.py",
            "src/traceml_ai/reporting/html/textutils.py",
            "src/traceml_ai/reporting/compare/formatters.py",
            "src/traceml_ai/reporting/compare/verdict.py",
        }
    ]
    forbidden = (
        "total_step_ms",
        "iteration_time_ms",
        "Total step",
        "total step time",
        "iteration time",
        "STEP=traced",
        "STEP / Traced Step",
    )
    offenders = {
        path.relative_to(_PROJECT_ROOT).as_posix(): token
        for path in public_paths
        for token in forbidden
        if token.lower() in path.read_text(encoding="utf-8").lower()
    }
    assert offenders == {}
