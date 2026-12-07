# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Step Time p50/p95/max across aligned steps in the final summary."""

from __future__ import annotations

import math
from typing import Mapping, Optional

import pytest

from tests.step_time.factories import event_stats, window_from_events
from traceml_ai.diagnostics.step_time import (
    SUMMARY_STEP_TIME_POLICY,
    diagnose_step_time_window,
)
from traceml_ai.reporting.sections.step_time.builder import (
    _step_distribution,
    project_step_time_summary,
)
from traceml_ai.reporting.terminal_card.layout import card_to_plain
from traceml_ai.reporting.terminal_card.step_time import (
    build_run_step_time_pane,
    step_time_distribution_text,
)
from traceml_ai.step_time.model import (
    StepTimeLoadRequest,
    StepTimeRepositorySnapshot,
    StepTimeSourceCursor,
)
from traceml_ai.step_time.pipeline import StepTimeAnalysis


def _step_events(step_time_ms: float) -> dict:
    """One step whose Step Time equals ``step_time_ms`` (no input wait)."""
    return {
        "_traceml_internal:dataloader_next": event_stats(0.0),
        "_traceml_internal:forward_time": event_stats(step_time_ms / 4),
        "_traceml_internal:backward_time": event_stats(step_time_ms / 4),
        "_traceml_internal:optimizer_step": event_stats(step_time_ms / 4),
        "_traceml_internal:step_time": event_stats(step_time_ms),
    }


def _summary(per_rank: Mapping[int, Mapping[int, Optional[float]]]) -> dict:
    """Project a final Step Time summary from per-rank step timings."""
    events = {
        rank: {
            step: _step_events(value) if value is not None else {}
            for step, value in steps.items()
        }
        for rank, steps in per_rank.items()
    }
    window = window_from_events(
        events,
        max_rows=max(len(steps) for steps in per_rank.values()),
        expected_ranks=sorted(per_rank),
    )
    latest = max(max(steps) for steps in per_rank.values())
    analysis = StepTimeAnalysis(
        request=StepTimeLoadRequest(),
        snapshot=StepTimeRepositorySnapshot(
            cursor=StepTimeSourceCursor(latest_step=latest),
        ),
        window=window,
        diagnosis=diagnose_step_time_window(
            window,
            policy=SUMMARY_STEP_TIME_POLICY,
        ),
    )
    return project_step_time_summary(analysis)


# The reducer --------------------------------------------------------------


def test_reducer_matches_the_issue_example() -> None:
    # Rank rows; the column means are [100, 100, 300].
    result = _step_distribution([[80.0, 120.0, 400.0], [120.0, 80.0, 200.0]])
    assert result == {
        "count": 3,
        "p50": pytest.approx(100.0),
        "p95": pytest.approx(280.0),
        "max": pytest.approx(300.0),
    }


def test_reducer_single_rank_uses_that_ranks_steps() -> None:
    result = _step_distribution([[10.0, 20.0, 30.0, 40.0]])
    assert result is not None
    assert result["count"] == 4
    assert result["p50"] == pytest.approx(25.0)
    assert result["p95"] == pytest.approx(38.5)
    assert result["max"] == pytest.approx(40.0)


def test_reducer_single_step() -> None:
    result = _step_distribution([[12.5], [7.5]])
    assert result == {"count": 1, "p50": 10.0, "p95": 10.0, "max": 10.0}


@pytest.mark.parametrize(
    "rows",
    [[], [[]], [[], []], [[None, None]], [[math.nan], [None]]],
    ids=["no_ranks", "no_steps", "empty_ranks", "all_none", "nan_and_none"],
)
def test_reducer_returns_none_without_measured_values(rows) -> None:
    assert _step_distribution(rows) is None


def test_reducer_skips_unavailable_cells_per_step() -> None:
    # Step 2 has one missing and one non-finite cell; it uses rank 0 only.
    result = _step_distribution(
        [[100.0, 50.0, 300.0], [100.0, None, math.inf]]
    )
    assert result is not None
    assert result["count"] == 3
    assert result["max"] == pytest.approx(300.0)
    assert result["p50"] == pytest.approx(100.0)


def test_reducer_preserves_measured_zeroes() -> None:
    result = _step_distribution([[0.0, 0.0], [0.0, 0.0]])
    assert result == {"count": 2, "p50": 0.0, "p95": 0.0, "max": 0.0}


def test_reducer_handles_ragged_rows() -> None:
    result = _step_distribution([[10.0, 20.0], [30.0]])
    assert result is not None
    assert result["count"] == 2
    assert result["max"] == pytest.approx(20.0)


# The final summary projection ---------------------------------------------


def test_two_rank_summary_publishes_the_distribution() -> None:
    summary = _summary(
        {
            0: {1: 80.0, 2: 120.0, 3: 400.0},
            1: {1: 120.0, 2: 80.0, 3: 200.0},
        }
    )
    distribution = summary["distributions"]["step_time_ms"]
    assert distribution["basis"] == "rank_mean_per_step"
    assert distribution["count"] == 3
    assert distribution["p50"] == pytest.approx(100.0)
    assert distribution["p95"] == pytest.approx(280.0)
    assert distribution["max"] == pytest.approx(300.0)

    # The existing rank-average statistics keep their meaning.
    stats = summary["global"]
    assert stats["average"]["step_time_ms"] == pytest.approx(500.0 / 3)
    assert stats["worst"]["step_time_ms"]["value"] == pytest.approx(200.0)
    assert stats["worst"]["step_time_ms"]["idx"] == "0"


def test_single_rank_summary_uses_that_ranks_aligned_steps() -> None:
    summary = _summary({0: {1: 10.0, 2: 20.0, 3: 30.0, 4: 40.0}})
    distribution = summary["distributions"]["step_time_ms"]
    assert distribution["count"] == 4
    assert distribution["p50"] == pytest.approx(25.0)
    assert distribution["p95"] == pytest.approx(38.5)
    assert distribution["max"] == pytest.approx(40.0)


def test_unavailable_step_time_omits_the_distribution() -> None:
    # Only the inner trace is measured; outer Step Time is unavailable.
    events = {
        0: {
            step: {
                "_traceml_internal:forward_time": event_stats(2.0),
                "_traceml_internal:backward_time": event_stats(3.0),
                "_traceml_internal:optimizer_step": event_stats(1.0),
                "_traceml_internal:step_time": event_stats(8.0),
            }
            for step in (1, 2, 3)
        }
    }
    window = window_from_events(events, max_rows=3, expected_ranks=[0])
    analysis = StepTimeAnalysis(
        request=StepTimeLoadRequest(),
        snapshot=StepTimeRepositorySnapshot(
            cursor=StepTimeSourceCursor(latest_step=3),
        ),
        window=window,
        diagnosis=diagnose_step_time_window(
            window,
            policy=SUMMARY_STEP_TIME_POLICY,
        ),
    )
    summary = project_step_time_summary(analysis)
    assert summary["global"]["average"]["step_time_ms"] is None
    assert "distributions" not in summary
    assert step_time_distribution_text(summary) is None


def test_empty_analysis_omits_the_distribution() -> None:
    window = window_from_events({}, max_rows=1, expected_ranks=[0])
    analysis = StepTimeAnalysis(
        request=StepTimeLoadRequest(),
        snapshot=StepTimeRepositorySnapshot(),
        window=window,
        diagnosis=diagnose_step_time_window(
            window,
            policy=SUMMARY_STEP_TIME_POLICY,
        ),
    )
    assert "distributions" not in project_step_time_summary(analysis)


# The final text report ----------------------------------------------------


def _pane_text(summary: Mapping) -> str:
    doc = build_run_step_time_pane(
        {"kind": "NO_CLEAR_PERFORMANCE_BOTTLENECK"},
        summary,
        multi=len(summary["groups"]["rows"]) > 1,
    )
    return card_to_plain(doc)


def test_text_report_shows_the_distribution_under_its_own_label() -> None:
    summary = _summary(
        {
            0: {1: 80.0, 2: 120.0, 3: 400.0},
            1: {1: 120.0, 2: 80.0, 3: 200.0},
        }
    )
    text = _pane_text(summary)
    assert "Across aligned steps (mean across ranks)" in text
    assert "p50 100.0 ms | p95 280.0 ms | max 300.0 ms" in text


def test_older_summary_without_distribution_still_renders() -> None:
    summary = _summary({0: {1: 10.0, 2: 20.0, 3: 30.0}})
    summary.pop("distributions")
    text = _pane_text(summary)
    assert "STEP TIMING" in text
    assert "Across aligned steps" not in text


def test_partial_stored_distribution_is_not_rendered() -> None:
    summary = {"distributions": {"step_time_ms": {"p50": 1.0, "max": 2.0}}}
    assert step_time_distribution_text(summary) is None
