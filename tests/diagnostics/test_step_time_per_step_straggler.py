# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Rank-straggler findings come from per-step lost time (#617).

Windows are built through the production analyzer from a DDP barrier model:
a rank delayed by ``D`` ms before the gradient synchronization reaches it
``D`` ms late, so every peer waits ``D`` ms longer inside Backward. Per rank
and step::

    pre_r      = input_wait_r + h2d_r + forward_r
    backward_r = own_backward + (max_k pre_k - pre_r)

With one delayed rank per step, the peers each lose ``D`` ms and the
reference Step Time is the balanced step plus ``D``. ``_model_score``
writes that out for delays present on every step, so those expected scores
come from the model, not from the detector. Scores of windows the score
trims are written out where they are used.
"""

from __future__ import annotations

import json
import re
import statistics
from dataclasses import replace
from pathlib import Path
from typing import Callable, Iterable, Mapping, Optional

import pytest

from tests.step_time.factories import (
    clock_step_events,
    event_stats,
    metrics_from_rank_timings,
    rank_average,
    timing_row,
    window_from_events,
    window_from_rank_averages,
)
from tests.step_time.scenarios import (
    EVENT_NAMES,
    SCENARIOS_BY_NAME,
    create_step_time_database,
)
from traceml_ai.diagnostics.step_time.api import diagnose_step_time_window
from traceml_ai.diagnostics.step_time.context import build_step_time_context
from traceml_ai.diagnostics.step_time.policy import (
    SUMMARY_STEP_TIME_POLICY,
    DiagnosisThresholds,
    StepTimeDiagnosisPolicy,
)
from traceml_ai.diagnostics.step_time.rank_straggler import (
    score_rank_straggler,
)
from traceml_ai.diagnostics.step_time.rules import RankStragglerRule
from traceml_ai.reporting.final import (
    FinalReportGenerator,
    write_summary_artifacts,
)
from traceml_ai.reporting.html import render_training_report
from traceml_ai.reporting.primary_diagnosis import build_primary_diagnosis
from traceml_ai.reporting.sections.step_time import StepTimeSummarySection
from traceml_ai.reporting.terminal_card.card import (
    build_summary_card,
    card_to_plain,
)
from traceml_ai.reporting.terminal_card.step_time import (
    format_run_recurrence,
    format_run_why,
)
from traceml_ai.step_time.model import (
    StepTimeRepositorySnapshot,
    StepTimeSourceRow,
    StepTimeWindow,
)
from traceml_ai.step_time.sqlite import normalize_step_time_events

RANKS = 4
STEPS = 100
THRESHOLDS = SUMMARY_STEP_TIME_POLICY.thresholds
INPUT_WAIT = 5.0
H2D = 5.0
FORWARD = 30.0
OWN_BACKWARD = 45.0
OPTIMIZER = 10.0
# Step Time of a step on which no rank is delayed.
BALANCED_STEP_MS = INPUT_WAIT + H2D + FORWARD + OWN_BACKWARD + OPTIMIZER

STRAGGLER_KINDS = {
    "STRAGGLER",
    "INPUT_STRAGGLER",
    "COMPUTE_STRAGGLER",
    "H2D_STRAGGLER",
}
NAMED_KEYS = (
    "culprit_rank",
    "victim_rank",
    "visible_culprit_ms",
    "visible_victim_ms",
)
RANK_TOKEN = re.compile(r"\br\d+\b|\bR\d+\b")

Delays = Callable[[int], Mapping[int, float]]


def _barrier_step(
    delays: Mapping[int, float],
    *,
    untraced: bool = False,
) -> dict[int, dict]:
    """One DDP step of the barrier model, as selected-clock metric values.

    The delay is extra input wait, or with ``untraced`` work inside the
    traced step that no phase measures.
    """
    input_delay = {} if untraced else delays
    work_delay = delays if untraced else {}
    pre = {
        rank: INPUT_WAIT + H2D + FORWARD + delays.get(rank, 0.0)
        for rank in range(RANKS)
    }
    slowest = max(pre.values())
    out = {}
    for rank in range(RANKS):
        backward = OWN_BACKWARD + (slowest - pre[rank])
        out[rank] = {
            "input_wait": INPUT_WAIT + input_delay.get(rank, 0.0),
            "h2d": H2D,
            "forward": FORWARD,
            "backward": backward,
            "optimizer_step": OPTIMIZER,
            "traced_step_time": (
                H2D
                + FORWARD
                + backward
                + OPTIMIZER
                + work_delay.get(rank, 0.0)
            ),
        }
    return out


def _events(
    delays: Delays,
    *,
    untraced: bool = False,
) -> dict[int, dict[int, dict]]:
    """Per-rank, per-step raw events for the barrier model."""
    per_rank: dict[int, dict[int, dict]] = {rank: {} for rank in range(RANKS)}
    for step in range(STEPS):
        steps = _barrier_step(delays(step), untraced=untraced)
        for rank, values in steps.items():
            per_rank[rank][step] = {
                EVENT_NAMES[metric]: event_stats(cpu_ms=value)
                for metric, value in values.items()
            }
    return per_rank


def _window(delays: Delays, *, training_strategy: str = "ddp"):
    return window_from_events(
        _events(delays),
        max_rows=STEPS,
        training_strategy=training_strategy,
    )


def _model_score(delays: Delays) -> float:
    """sum(per-step gap) / sum(reference Step Time) under the model."""
    largest = [
        max(delays(step).values(), default=0.0) for step in range(STEPS)
    ]
    return sum(largest) / sum(BALANCED_STEP_MS + delay for delay in largest)


def _diagnose(window: StepTimeWindow, thresholds=None):
    policy = SUMMARY_STEP_TIME_POLICY
    if thresholds is not None:
        policy = StepTimeDiagnosisPolicy(name="test", thresholds=thresholds)
    return diagnose_step_time_window(window, policy=policy)


def _context(window: StepTimeWindow, thresholds=None):
    return build_step_time_context(
        window=window,
        thresholds=thresholds or SUMMARY_STEP_TIME_POLICY.thresholds,
    )


def _straggler_issue(result):
    found = [issue for issue in result.issues if issue.kind in STRAGGLER_KINDS]
    assert len(found) <= 1
    return found[0] if found else None


def _without(
    window: StepTimeWindow,
    *,
    rank: int,
    field: str,
    steps: Iterable[int],
) -> StepTimeWindow:
    """Make one rank's per-step value unmeasured; averages stay as built."""
    dropped = set(steps)
    rank_facts = tuple(
        (
            replace(
                facts,
                steps=tuple(
                    (
                        replace(
                            step,
                            values=replace(step.values, **{field: None}),
                        )
                        if step.step in dropped
                        else step
                    )
                    for step in facts.steps
                ),
            )
            if facts.global_rank == rank
            else facts
        )
        for facts in window.rank_facts
    )
    return replace(window, rank_facts=rank_facts)


def _assert_no_rank_named(issue) -> None:
    assert issue.ranks == ()
    for key in NAMED_KEYS:
        assert key not in issue.evidence
    for text in (issue.summary, issue.action):
        assert RANK_TOKEN.search(text) is None, text
        assert "culprit" not in text.lower()
        assert "victim" not in text.lower()
    assert "changes from step to step" in issue.summary


def _fixed(step: int) -> Mapping[int, float]:
    return {2: 30.0}


def _rotating(step: int) -> Mapping[int, float]:
    return {step % RANKS: 30.0}


def _alternating(step: int) -> Mapping[int, float]:
    return {(1, 3)[step % 2]: 30.0}


def _balanced(step: int) -> Mapping[int, float]:
    return {}


def _single_stall(step: int) -> Mapping[int, float]:
    return {2: 1500.0} if step == 50 else {}


def _intermittent(delay: float) -> Delays:
    """Rank 2 is delayed on 30 of every 100 steps."""
    return lambda step: {2: delay} if step % 10 < 3 else {}


# ---------------------------------------------------------------------------
# Per-member cases
# ---------------------------------------------------------------------------


def test_fixed_rank_delay_names_that_rank() -> None:
    window = _window(_fixed)
    result = _diagnose(window)
    issue = _straggler_issue(result)

    assert _model_score(_fixed) == pytest.approx(30.0 / 125.0)
    assert issue is not None
    assert issue.kind == "INPUT_STRAGGLER"
    assert issue.severity == "crit"
    assert issue.score == pytest.approx(_model_score(_fixed))
    assert issue.ranks == (2,)
    assert result.primary.worst_rank == 2
    # Ranks 0, 1 and 3 tie on the window-average Backward; the upper median
    # of (r2, r0, r1, r3) is r1, which stays the reference rank (#690).
    assert result.reference_rank == 1
    assert issue.evidence["culprit_rank"] == 2
    assert issue.evidence["victim_rank"] == 1
    assert issue.evidence["visible_culprit_ms"] == pytest.approx(45.0)
    assert issue.evidence["visible_victim_ms"] == pytest.approx(75.0)
    assert issue.evidence["visible_cost_ms"] == pytest.approx(30.0)
    assert issue.evidence["step_time_ms"] == pytest.approx(125.0)
    assert issue.evidence["component_coverage"]["input"] == pytest.approx(1.0)
    assert issue.summary == (
        "r2 waited 35.0 ms for input, compared with 5.0 ms on r1."
    )

    evidence = _context(window).rank_straggler
    assert evidence is not None
    assert evidence.scorable_steps == STEPS
    assert evidence.affected_steps == STEPS
    assert evidence.dominant_suspect_rank == 2
    assert evidence.dominant_suspect_steps == STEPS


@pytest.mark.parametrize(
    ("delays", "average_gap", "dominant", "dominant_steps"),
    [
        # Every rank has the same window-average Backward: averaging first
        # scored zero.
        pytest.param(_rotating, 0.0, 0, 25, id="rotating_all_ranks"),
    ],
)
def test_rotating_delay_scores_but_names_no_rank(
    delays: Delays,
    average_gap: float,
    dominant: int,
    dominant_steps: int,
) -> None:
    window = _window(delays)

    backward = [rank_average(window, rank).backward_ms for rank in range(4)]
    assert max(backward) - min(backward) == pytest.approx(average_gap)

    result = _diagnose(window)
    issue = _straggler_issue(result)

    assert issue is not None
    assert issue.kind == "INPUT_STRAGGLER"
    assert issue.severity == "crit"
    assert issue.score == pytest.approx(_model_score(delays))
    assert issue.score == pytest.approx(0.24)
    _assert_no_rank_named(issue)
    assert result.primary.worst_rank is None
    assert issue.evidence["visible_cost_ms"] == pytest.approx(30.0)
    assert issue.evidence["step_time_ms"] == pytest.approx(125.0)

    evidence = _context(window).rank_straggler
    assert evidence is not None
    assert evidence.culprit_rank is None
    assert evidence.victim_rank is None
    assert evidence.scorable_steps == STEPS
    assert evidence.affected_steps == STEPS
    # Ties resolve to the lowest rank.
    assert evidence.dominant_suspect_rank == dominant
    assert evidence.dominant_suspect_steps == dominant_steps


@pytest.mark.parametrize(
    ("delay", "crosses_warn"),
    [
        pytest.param(30.0, False, id="below_warn"),
        pytest.param(40.0, True, id="above_warn"),
    ],
)
def test_intermittent_delay_scores_the_trimmed_window(
    delay: float,
    crosses_warn: bool,
) -> None:
    delays = _intermittent(delay)
    window = _window(delays)
    # The score leaves out the two largest-gap steps, delayed steps 0 and 1
    # (equal gaps drop the earlier step), so 28 of the 98 kept steps carry
    # the delay.
    expected = (28 * delay) / (28 * (BALANCED_STEP_MS + delay) + 70 * 95.0)
    warn = SUMMARY_STEP_TIME_POLICY.thresholds.straggler_score_warn
    assert (expected >= warn) is crosses_warn
    lowered = DiagnosisThresholds(straggler_score_warn=0.05)

    issue = _straggler_issue(_diagnose(window))
    if not crosses_warn:
        assert issue is None
        assert _context(window).rank_straggler is None
        # A lower warning threshold exposes the same window score.
        issue = _straggler_issue(_diagnose(window, lowered))

    assert issue is not None
    assert issue.score == pytest.approx(expected)
    assert issue.severity == "warn"
    # Rank 2 is the slow rank on every affected step.
    assert issue.ranks == (2,)
    assert issue.evidence["culprit_rank"] == 2
    evidence = _context(window, lowered).rank_straggler
    assert evidence is not None
    assert evidence.affected_steps == 30
    assert evidence.dominant_suspect_steps == 30


def test_single_long_stall_raises_no_finding() -> None:
    """One stalled step would carry a ratio of sums over the warn level.

    The score leaves out the largest-gap steps first, so a loss seen only
    with the stalled step in the window is a one-off, not a straggler.
    """
    window = _window(_single_stall)
    untrimmed = 1500.0 / ((BALANCED_STEP_MS + 1500.0) + 99 * BALANCED_STEP_MS)
    assert untrimmed >= THRESHOLDS.straggler_score_warn

    score = score_rank_straggler(window, THRESHOLDS)
    result = _diagnose(window)

    assert score.status == "one_off"
    assert score.score == pytest.approx(untrimmed)
    assert _straggler_issue(result) is None
    assert _context(window).rank_straggler is None
    assert result.reference_rank == 1


def test_balanced_window_has_no_finding_and_keeps_reference_rank() -> None:
    window = _window(_balanced)
    result = _diagnose(window)

    assert _straggler_issue(result) is None
    assert _context(window).rank_straggler is None
    # Equal averages sort by rank; the upper median of four ranks is r2.
    assert result.reference_rank == 2


def test_fsdp_rotating_delay_is_capped_at_warning() -> None:
    window = _window(_rotating, training_strategy="fsdp")
    result = _diagnose(window)
    issue = _straggler_issue(result)

    assert issue is not None
    assert issue.kind == "INPUT_STRAGGLER"
    assert issue.score == pytest.approx(_model_score(_rotating))
    assert issue.severity == "warn"
    assert issue.evidence["visible_metric"] == "forward_backward"
    assert issue.evidence["component_coverage"]["compute"] == 0.0
    _assert_no_rank_named(issue)


# ---------------------------------------------------------------------------
# Missing timings never become measured zeros
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rank", "field", "dropped", "scorable"),
    [
        pytest.param(0, "backward_ms", range(10), 90, id="visible_metric"),
        pytest.param(1, "step_time_ms", range(5), 95, id="reference_time"),
    ],
)
def test_unmeasured_step_is_not_scorable(
    rank: int,
    field: str,
    dropped: range,
    scorable: int,
) -> None:
    window = _without(_window(_fixed), rank=rank, field=field, steps=dropped)

    evidence = _context(window).rank_straggler

    assert evidence is not None
    assert evidence.scorable_steps == scorable
    # A zero Backward on r0 would make r0 the slow rank on those steps and
    # raise the score; skipping the steps keeps the fixed-delay score.
    assert evidence.score == pytest.approx(0.24)
    assert evidence.culprit_rank == 2
    assert evidence.dominant_suspect_steps == scorable


@pytest.mark.parametrize(
    ("kept_steps", "expected_severity"),
    [
        pytest.param(1, None, id="one_step"),
        pytest.param(19, None, id="below_scorable_minimum"),
        pytest.param(20, "crit", id="scorable_minimum"),
        pytest.param(STEPS, "crit", id="whole_window"),
    ],
)
def test_scorable_step_gates(
    kept_steps: int,
    expected_severity: Optional[str],
) -> None:
    window = _without(
        _window(_fixed),
        rank=0,
        field="backward_ms",
        steps=range(kept_steps, STEPS),
    )
    assert window.coverage.steps_used == STEPS
    assert (
        score_rank_straggler(window, THRESHOLDS).scorable_steps == kept_steps
    )

    context = _context(window)
    issue = RankStragglerRule().evaluate(context)
    diagnosed = _straggler_issue(_diagnose(window))

    if expected_severity is None:
        assert context.rank_straggler is None
        assert issue is None
        assert diagnosed is None
        return
    assert context.rank_straggler is not None
    assert context.rank_straggler.scorable_steps == kept_steps
    assert issue is not None
    assert issue.severity == expected_severity
    assert diagnosed is not None
    assert diagnosed.severity == expected_severity


@pytest.mark.parametrize("ranks_without_steps", [(0, 1, 2, 3), (3,)])
def test_rank_facts_without_steps_abstain(
    ranks_without_steps: tuple[int, ...],
) -> None:
    built = _window(_fixed)
    window = replace(
        built,
        rank_facts=tuple(
            (
                replace(facts, steps=())
                if facts.global_rank in ranks_without_steps
                else facts
            )
            for facts in built.rank_facts
        ),
    )

    result = _diagnose(window)

    # The window averages alone would score 0.24; there is no fallback.
    assert _straggler_issue(result) is None
    assert _context(window).rank_straggler is None
    assert result.reference_rank == 1


# ---------------------------------------------------------------------------
# Consumers of a finding without a named rank
# ---------------------------------------------------------------------------


def _summary_payload(delays: Delays, *, untraced: bool = False) -> dict:
    """Project a barrier-model window through the final-summary section."""
    rows = []
    for rank, steps in _events(delays, untraced=untraced).items():
        for step, events in steps.items():
            rows.append(
                StepTimeSourceRow(
                    source_id=len(rows) + 1,
                    global_rank=rank,
                    step=step,
                    metrics=normalize_step_time_events(events) or {},
                )
            )
    snapshot = StepTimeRepositorySnapshot(
        rows=tuple(rows),
        global_ranks=tuple(range(RANKS)),
    )
    return StepTimeSummarySection().build_from_data(snapshot).payload


@pytest.mark.parametrize(
    ("untraced", "kind", "status"),
    [
        pytest.param(False, "INPUT_STRAGGLER", "INPUT STRAGGLER", id="input"),
        pytest.param(True, "STRAGGLER", "STRAGGLER", id="unattributed"),
    ],
)
def test_final_summary_and_card_render_a_rotating_finding(
    untraced: bool,
    kind: str,
    status: str,
) -> None:
    step_time = _summary_payload(_rotating, untraced=untraced)
    diagnosis = step_time["diagnosis"]

    assert diagnosis["kind"] == kind
    assert diagnosis["score"] == pytest.approx(_model_score(_rotating))
    assert diagnosis["ranks"] == []
    for key in NAMED_KEYS:
        assert key not in diagnosis["evidence"]

    primary = build_primary_diagnosis(
        system_summary={},
        process_summary={},
        step_time_summary=step_time,
        step_memory_summary={},
    )
    why = format_run_why(primary, step_time)

    assert primary["kind"] == kind
    assert why == diagnosis["summary"]
    assert RANK_TOKEN.search(why) is None
    card = card_to_plain(
        build_summary_card(
            primary_diagnosis=primary,
            system_summary={},
            process_summary={},
            step_time_summary=step_time,
            step_memory_summary={},
            meta={},
        )
    )
    assert f"Verdict: {status}" in card
    html = render_training_report(
        {"primary_diagnosis": primary, "step_time": step_time}
    )
    assert status in html


@pytest.mark.parametrize(
    "delays",
    [
        pytest.param(_fixed, id="fixed"),
        pytest.param(_rotating, id="rotating"),
        pytest.param(_alternating, id="alternating"),
    ],
)
def test_primary_diagnosis_reproduces_the_detector_score(
    delays: Delays,
) -> None:
    step_time = _summary_payload(delays)
    primary = build_primary_diagnosis(
        system_summary={},
        process_summary={},
        step_time_summary=step_time,
        step_memory_summary={},
    )
    evidence = primary["evidence"]

    assert evidence["score"] == step_time["diagnosis"]["score"]
    assert evidence["score"] == pytest.approx(_model_score(delays))
    assert evidence["score_numerator_ms"] / evidence[
        "score_denominator_ms"
    ] == pytest.approx(evidence["score"], rel=1e-12)


# ---------------------------------------------------------------------------
# Per-step recurrence evidence (#374)
# ---------------------------------------------------------------------------

RECURRENCE_KEYS = (
    "eligible_steps",
    "affected_steps",
    "persistence_fraction",
    "dominant_culprit_rank",
    "dominant_culprit_steps",
    "culprit_stability_fraction",
    "culprit_cost_fraction",
    "affected_step_score_median",
    "affected_step_score_p90",
)
SCORE_KEYS = (
    "component",
    "visible_metric",
    "visible_cost_ms",
    "step_time_ms",
    "component_excesses_ms",
    "component_coverage",
)


def _uneven_rotation(step: int) -> Mapping[int, float]:
    """The late rank moves every step; r0 and r2 are 20 ms late on their
    steps, r1 and r3 30 ms late. No rank leads by enough to be named."""
    return {step % RANKS: 20.0 if step % 2 == 0 else 30.0}


@pytest.mark.parametrize(
    (
        "delays",
        "affected",
        "dominant",
        "dominant_steps",
        "stable_steps",
        "step_score",
    ),
    [
        pytest.param(_fixed, 100, 2, 100, 100, 30.0 / 125.0, id="fixed"),
        # Every rank leads 25 affected steps; the tie goes to r0. No rank
        # is named, so stability is the dominant rank's share.
        pytest.param(_rotating, 100, 0, 25, 25, 30.0 / 125.0, id="rotating"),
        # r1 and r3 are both named and one of them leads every step.
        pytest.param(
            _alternating, 100, 1, 50, 100, 30.0 / 125.0, id="alternating"
        ),
        pytest.param(
            _intermittent(40.0),
            30,
            2,
            30,
            30,
            40.0 / 135.0,
            id="intermittent",
        ),
    ],
)
def test_recurrence_counts_are_deterministic(
    delays: Delays,
    affected: int,
    dominant: int,
    dominant_steps: int,
    stable_steps: int,
    step_score: float,
) -> None:
    issue = _straggler_issue(_diagnose(_window(delays)))

    assert issue is not None
    evidence = issue.evidence
    assert evidence["eligible_steps"] == STEPS
    assert evidence["affected_steps"] == affected
    assert evidence["persistence_fraction"] == affected / STEPS
    assert evidence["dominant_culprit_rank"] == dominant
    assert evidence["dominant_culprit_steps"] == dominant_steps
    assert evidence["culprit_stability_fraction"] == stable_steps / affected
    # Every affected step has the same gap here, so the cost share equals
    # the share of steps the same ranks led.
    assert evidence["culprit_cost_fraction"] == pytest.approx(
        stable_steps / affected
    )
    assert evidence["affected_step_score_median"] == pytest.approx(step_score)
    assert evidence["affected_step_score_p90"] == pytest.approx(step_score)


def test_balanced_window_publishes_no_recurrence() -> None:
    result = _diagnose(_window(_balanced))

    assert _straggler_issue(result) is None
    for issue in result.issues:
        for key in RECURRENCE_KEYS:
            assert key not in issue.evidence


def test_cost_share_and_score_percentiles_weight_each_step() -> None:
    issue = _straggler_issue(_diagnose(_window(_uneven_rotation)))

    assert issue is not None
    evidence = issue.evidence
    small, large = 20.0 / (BALANCED_STEP_MS + 20.0), 30.0 / 125.0
    scores = sorted([small] * 50 + [large] * 50)
    assert evidence["affected_steps"] == STEPS
    # Every rank leads 25 steps; the tie goes to the lower rank, r0, whose
    # 20 ms steps carry a fifth of the summed gap.
    assert evidence["dominant_culprit_rank"] == 0
    assert evidence["culprit_stability_fraction"] == 0.25
    assert evidence["culprit_cost_fraction"] == pytest.approx(
        (25 * 20.0) / (50 * 20.0 + 50 * 30.0)
    )
    # Linear interpolation between closest ranks, as numpy's default and
    # statistics.quantiles(method="inclusive").
    assert evidence["affected_step_score_median"] == pytest.approx(
        statistics.median(scores)
    )
    assert evidence["affected_step_score_p90"] == pytest.approx(
        statistics.quantiles(scores, n=10, method="inclusive")[-1]
    )
    _assert_no_rank_named(issue)


def _without_steps(
    window: StepTimeWindow, *, rank: int, steps: Iterable[int]
) -> StepTimeWindow:
    """Remove one rank's facts for some steps; its average stays as built."""
    dropped = set(steps)
    return replace(
        window,
        rank_facts=tuple(
            (
                replace(
                    facts,
                    steps=tuple(
                        step
                        for step in facts.steps
                        if step.step not in dropped
                    ),
                )
                if facts.global_rank == rank
                else facts
            )
            for facts in window.rank_facts
        ),
    )


@pytest.mark.parametrize("missing", ["steps", "backward"])
def test_partial_steps_reduce_eligible_steps_not_to_zero(
    missing: str,
) -> None:
    if missing == "steps":
        window = _without_steps(_window(_fixed), rank=3, steps=range(10))
    else:
        window = _without(
            _window(_fixed), rank=0, field="backward_ms", steps=range(10)
        )

    issue = _straggler_issue(_diagnose(window))

    assert issue is not None
    # Reading the ten missing steps as zero would make them affected steps
    # led by another rank; skipping them keeps r2 on every eligible step.
    assert issue.evidence["eligible_steps"] == 90
    assert issue.evidence["affected_steps"] == 90
    assert issue.evidence["persistence_fraction"] == 1.0
    assert issue.evidence["dominant_culprit_rank"] == 2
    assert issue.evidence["dominant_culprit_steps"] == 90


def test_rank_missing_from_steps_shortens_the_aligned_window() -> None:
    events = _events(_fixed)
    for step in range(10):
        del events[1][step]
    window = window_from_events(events, max_rows=STEPS)

    issue = _straggler_issue(_diagnose(window))

    assert window.coverage.steps_used == 90
    assert issue is not None
    assert issue.evidence["eligible_steps"] == 90


# Trimmed score of ``_intermittent(40.0)``: 28 of the 98 kept steps carry
# the delay.
_INTERMITTENT_40_SCORE = (28 * 40.0) / (28 * 135.0 + 70 * BALANCED_STEP_MS)


@pytest.mark.parametrize(
    ("delays", "strategy", "untraced", "expected", "score"),
    [
        pytest.param(
            _fixed,
            "ddp",
            False,
            ("INPUT_STRAGGLER", "crit", (2,)),
            _model_score(_fixed),
            id="fixed",
        ),
        pytest.param(
            _rotating,
            "ddp",
            False,
            ("INPUT_STRAGGLER", "crit", ()),
            _model_score(_rotating),
            id="rot",
        ),
        pytest.param(
            _alternating,
            "ddp",
            False,
            ("INPUT_STRAGGLER", "crit", (1, 3)),
            _model_score(_alternating),
            id="alt",
        ),
        pytest.param(
            _intermittent(40.0),
            "ddp",
            False,
            ("INPUT_STRAGGLER", "warn", (2,)),
            _INTERMITTENT_40_SCORE,
            id="intermittent",
        ),
        pytest.param(
            _rotating,
            "fsdp",
            False,
            ("INPUT_STRAGGLER", "warn", ()),
            _model_score(_rotating),
            id="fsdp",
        ),
        pytest.param(
            _rotating,
            "ddp",
            True,
            ("STRAGGLER", "crit", ()),
            _model_score(_rotating),
            id="untraced",
        ),
    ],
)
def test_recurrence_is_supporting_evidence_only(
    delays: Delays,
    strategy: str,
    untraced: bool,
    expected: tuple[str, str, tuple[int, ...]],
    score: float,
) -> None:
    """The per-step finding itself is unchanged by the recurrence keys."""
    window = window_from_events(
        _events(delays, untraced=untraced),
        max_rows=STEPS,
        training_strategy=strategy,
    )
    issue = _straggler_issue(_diagnose(window))

    assert issue is not None
    assert (issue.kind, issue.severity, issue.ranks) == expected
    assert issue.score == pytest.approx(score)
    named = NAMED_KEYS if issue.ranks else ()
    assert set(issue.evidence) == {*SCORE_KEYS, *named, *RECURRENCE_KEYS}


@pytest.mark.parametrize(
    ("evidence", "expected"),
    [
        pytest.param(
            {
                "culprit_rank": 2,
                "eligible_steps": 100,
                "affected_steps": 84,
                "dominant_culprit_rank": 2,
                "dominant_culprit_steps": 80,
            },
            "Observed rank skew on 84/100 eligible steps; R2 was implicated "
            "on 80/84 affected steps.",
            id="named",
        ),
        pytest.param(
            {
                "eligible_steps": 100,
                "affected_steps": 100,
                "dominant_culprit_rank": 0,
                "dominant_culprit_steps": 25,
            },
            "Observed rank skew on 100/100 eligible steps; the implicated "
            "rank changed, and no rank was implicated on more than 25/100 "
            "affected steps.",
            id="rotating",
        ),
        pytest.param(
            {
                "culprit_rank": 2,
                "eligible_steps": 12,
                "affected_steps": 10,
                "dominant_culprit_rank": 2,
                "dominant_culprit_steps": 10,
            },
            "Rank skew on 10/12 eligible steps (limited evidence, fewer than "
            "20 eligible steps); R2 was implicated on 10/10 affected steps.",
            id="limited",
        ),
        pytest.param({"culprit_rank": 2}, None, id="older_payload"),
    ],
)
def test_run_card_recurrence_line_reads_stored_counts(
    evidence: dict,
    expected: Optional[str],
) -> None:
    step_time = {
        "diagnosis": {"kind": "INPUT_STRAGGLER", "evidence": evidence}
    }
    primary = {"kind": "INPUT_STRAGGLER"}

    line = format_run_recurrence(primary, step_time)

    assert line == expected
    if line is not None and line.startswith("Rank skew"):
        assert "persistent" not in line.lower()
    assert format_run_recurrence({"kind": "INPUT_BOUND"}, step_time) is None


# ---------------------------------------------------------------------------
# Findings follow the lost-time score
# ---------------------------------------------------------------------------


def _two_slow_ranks_alternating(step: int) -> Mapping[int, float]:
    """Ranks 1 and 3 are late on every step; which one is the latest
    alternates."""
    return {1: 40.0, 3: 20.0} if step % 2 == 0 else {1: 20.0, 3: 40.0}


def test_two_slow_ranks_are_both_named() -> None:
    window = _window(_two_slow_ranks_alternating)
    result = _diagnose(window)
    issue = _straggler_issue(result)

    # Removing both slow ranks saves 40 ms on every step, whose reference
    # Step Time is the balanced step plus 40 ms.
    assert issue is not None
    assert issue.kind == "INPUT_STRAGGLER"
    assert issue.severity == "crit"
    assert issue.score == pytest.approx(40.0 / 135.0)
    assert issue.score == score_rank_straggler(window, THRESHOLDS).score
    # Equal leads: the lower rank comes first and is the culprit.
    assert issue.ranks == (1, 3)
    assert result.primary.worst_rank == 1
    assert issue.evidence["culprit_rank"] == 1
    assert issue.evidence["victim_rank"] == 0
    assert issue.evidence["visible_cost_ms"] == pytest.approx(40.0)
    assert issue.evidence["step_time_ms"] == pytest.approx(135.0)
    assert issue.summary == (
        "r1 and r3 waited 35.0 and 35.0 ms for input, compared with 5.0 ms "
        "on r0."
    )
    assert issue.action == "Inspect input wait on r1 and r3."
    # Neither named rank is the latest on more than half of the steps, but
    # a named rank is the latest on every step.
    assert issue.evidence["dominant_culprit_rank"] == 1
    assert issue.evidence["dominant_culprit_steps"] == 50
    assert issue.evidence["culprit_stability_fraction"] == 1.0


def test_named_reference_rank_falls_back_to_a_waiting_rank() -> None:
    built = _window(_fixed)
    # With r2's window-average Backward equal to the others', the upper
    # median by window average is r2, the named rank itself.
    window = replace(
        built,
        rank_facts=tuple(
            (
                replace(
                    facts,
                    average=replace(facts.average, backward_ms=75.0),
                )
                if facts.global_rank == 2
                else facts
            )
            for facts in built.rank_facts
        ),
    )

    result = _diagnose(window)
    issue = _straggler_issue(result)

    assert result.reference_rank == 2
    assert issue is not None
    assert issue.ranks == (2,)
    assert issue.evidence["culprit_rank"] == 2
    # Per step, ranks 0, 1 and 3 lose 30 ms each; the upper-median lost
    # time is on r1 (equal values sort by rank).
    assert issue.evidence["victim_rank"] == 1


def _two_rank_alternating_window() -> StepTimeWindow:
    events = _events(lambda step: {step % 2: 30.0})
    return window_from_events(
        {rank: events[rank] for rank in (0, 1)}, max_rows=STEPS
    )


@pytest.mark.parametrize(
    ("build", "status", "reference_rank"),
    [
        pytest.param(
            _two_rank_alternating_window,
            "two_rank_unclear",
            1,
            id="two_rank_unclear",
        ),
        pytest.param(lambda: _window(_balanced), "none", 2, id="none"),
    ],
)
def test_score_outcomes_without_a_finding_raise_no_issue(
    build: Callable[[], StepTimeWindow],
    status: str,
    reference_rank: int,
) -> None:
    window = build()
    assert score_rank_straggler(window, THRESHOLDS).status == status

    result = _diagnose(window)

    assert _straggler_issue(result) is None
    assert _context(window).rank_straggler is None
    assert result.reference_rank == reference_rank


def _host_input_delay_events(
    gpu_share: float,
) -> dict[int, dict[int, dict]]:
    """r2's host input wait is 30 ms longer on every step; its GPU-clock
    input wait shows ``gpu_share`` of that. Waiting hosts block in
    Backward, which stays below their GPU Backward."""
    per_rank: dict[int, dict[int, dict]] = {rank: {} for rank in range(RANKS)}
    for step in range(STEPS):
        for rank in range(RANKS):
            own = 30.0 if rank == 2 else 0.0
            wait = 30.0 - own
            host = {
                "input_wait": INPUT_WAIT + own,
                "h2d": H2D,
                "forward": FORWARD,
                "backward": 40.0 + wait,
                "optimizer_step": OPTIMIZER,
            }
            device = dict(
                host,
                input_wait=INPUT_WAIT + gpu_share * own,
                backward=60.0 + wait,
            )
            for values in (host, device):
                values["traced_step_time"] = (
                    H2D + FORWARD + values["backward"] + OPTIMIZER
                )
            per_rank[rank][step] = clock_step_events(host, device)
    return per_rank


def test_gpu_window_attributes_input_wait_on_the_host_clock() -> None:
    window = window_from_events(_host_input_delay_events(0.5), max_rows=STEPS)
    assert window.clock == "gpu"

    result = _diagnose(window)
    issue = _straggler_issue(result)

    # Every host Step Time is 120 ms; ranks 0, 1 and 3 wait 30 ms of it.
    assert issue is not None
    assert issue.score == pytest.approx(30.0 / 120.0)
    assert issue.score == score_rank_straggler(window, THRESHOLDS).score
    assert issue.ranks == (2,)
    assert issue.evidence["victim_rank"] == 1
    # The host clock carries the whole 30 ms input delay; the GPU-clock
    # input wait, half of it, would cover only half of the gap.
    assert issue.kind == "INPUT_STRAGGLER"
    assert issue.evidence["component_excesses_ms"]["input"] == pytest.approx(
        30.0
    )
    assert issue.evidence["component_coverage"]["input"] == pytest.approx(1.0)
    # The sentence quotes the clock the cause was read on: host input wait.
    evidence = _context(window).rank_straggler
    assert evidence.component_culprit_ms == pytest.approx(35.0)
    assert evidence.component_victim_ms == pytest.approx(5.0)
    assert issue.summary == (
        "r2 waited 35.0 ms for input, compared with 5.0 ms on r1."
    )
    # On two clocks the visible values are GPU time in the wait phases.
    assert issue.evidence["visible_culprit_ms"] == pytest.approx(60.0)
    assert issue.evidence["visible_victim_ms"] == pytest.approx(90.0)


def test_gpu_clock_factory_window_carries_both_clocks() -> None:
    per_rank = {
        0: timing_row(dataloader=0.0, forward=20.0, backward=20.0),
        1: timing_row(dataloader=0.0, forward=20.0, backward=120.0),
    }
    # Only the host clock sees r0's 100 ms input wait.
    host = {0: timing_row(dataloader=100.0, forward=20.0, backward=20.0)}

    window = window_from_rank_averages(
        per_rank,
        metrics=metrics_from_rank_timings(per_rank, steps=STEPS),
        clock="gpu",
        host_timing=host,
    )

    r0_step = window.rank(0).steps[0]
    r1_step = window.rank(1).steps[0]
    assert r0_step.gpu == r0_step.values
    assert r0_step.cpu.input_wait_ms == 100.0
    assert r1_step.cpu == r1_step.gpu == r1_step.values
    issue = _straggler_issue(_diagnose(window))
    assert issue is not None
    assert issue.ranks == (0,)
    assert issue.kind == "INPUT_STRAGGLER"
    evidence = _context(window).rank_straggler
    assert evidence.component_culprit_ms == pytest.approx(100.0)
    assert evidence.component_victim_ms == pytest.approx(0.0)
    assert issue.summary == (
        "r0 waited 100.0 ms for input, compared with 0.0 ms on r1."
    )


def test_unattributed_rotating_summary_quotes_the_lost_time() -> None:
    window = window_from_events(
        _events(_rotating, untraced=True), max_rows=STEPS
    )

    issue = _straggler_issue(_diagnose(window))

    assert issue is not None
    assert issue.kind == "STRAGGLER"
    assert issue.summary == (
        "The other ranks lost about 30.0 ms per step waiting for a late "
        "rank, and the slow rank changes from step to step; cause not "
        "measured."
    )


def _host_forward_delay_events() -> dict[int, dict[int, dict]]:
    """r2's host spends 30 ms more in Forward than its GPU on every step.
    The other ranks wait 20 ms in Backward and 10 ms in residual time on
    both clocks."""
    per_rank: dict[int, dict[int, dict]] = {rank: {} for rank in range(RANKS)}
    for step in range(STEPS):
        for rank in range(RANKS):
            late = rank == 2
            device = {
                "input_wait": INPUT_WAIT,
                "h2d": H2D,
                "forward": FORWARD,
                "backward": OWN_BACKWARD + (0.0 if late else 20.0),
                "optimizer_step": OPTIMIZER,
            }
            host = dict(device, forward=FORWARD + (30.0 if late else 0.0))
            residual = 0.0 if late else 10.0
            for values in (host, device):
                values["traced_step_time"] = (
                    H2D
                    + values["forward"]
                    + values["backward"]
                    + OPTIMIZER
                    + residual
                )
            per_rank[rank][step] = clock_step_events(host, device)
    return per_rank


def test_unattributed_named_finding_quotes_gpu_wait_time_on_two_clocks() -> (
    None
):
    window = window_from_events(_host_forward_delay_events(), max_rows=STEPS)
    assert window.clock == "gpu"

    issue = _straggler_issue(_diagnose(window))

    # Forward is attributed on the GPU clock, which shows no excess, so the
    # cause stays unmeasured. The quoted values are GPU Backward plus
    # residual: 65 + 10 ms on r1 against 45 ms on r2.
    assert issue is not None
    assert issue.kind == "STRAGGLER"
    assert issue.ranks == (2,)
    assert issue.score == pytest.approx(30.0 / 125.0)
    assert issue.summary == (
        "r1 spent 75.0 ms in GPU Backward + residual, compared with 45.0 ms "
        "on r2; cause not measured."
    )


# ---------------------------------------------------------------------------
# Evidence on the decided steps and on named sets
# ---------------------------------------------------------------------------

Causes = Callable[[int], Mapping[int, tuple[str, float]]]


def _cause_events(causes: Causes) -> dict[int, dict[int, dict]]:
    """Barrier-model events where each late rank's delay is in one phase.

    ``causes(step)`` maps a rank to ``(phase, delay)``: ``input`` or
    ``h2d`` delay the rank before the gradient synchronization, so its
    peers wait in Backward; ``untraced`` is work inside the traced step
    that no phase measures, with the same effect.
    """
    per_rank: dict[int, dict[int, dict]] = {rank: {} for rank in range(RANKS)}
    for step in range(STEPS):
        late = causes(step)

        def delay(rank: int, phase: str) -> float:
            cause = late.get(rank)
            return cause[1] if cause is not None and cause[0] == phase else 0.0

        pre = {
            rank: INPUT_WAIT + H2D + FORWARD + late.get(rank, ("", 0.0))[1]
            for rank in range(RANKS)
        }
        slowest = max(pre.values())
        for rank in range(RANKS):
            h2d = H2D + delay(rank, "h2d")
            backward = OWN_BACKWARD + (slowest - pre[rank])
            values = {
                "input_wait": INPUT_WAIT + delay(rank, "input"),
                "h2d": h2d,
                "forward": FORWARD,
                "backward": backward,
                "optimizer_step": OPTIMIZER,
                "traced_step_time": (
                    h2d
                    + FORWARD
                    + backward
                    + OPTIMIZER
                    + delay(rank, "untraced")
                ),
            }
            per_rank[rank][step] = {
                EVENT_NAMES[metric]: event_stats(cpu_ms=value)
                for metric, value in values.items()
            }
    return per_rank


def test_outlier_stalls_left_out_of_the_score_leave_attribution_alone() -> (
    None
):
    """r2 is 25 ms late on input on 98 steps and stalls 2000 ms in
    untraced work on the last two. The score leaves the two stalls out;
    so do the cause and the lost time per step."""

    def causes(step: int) -> Mapping[int, tuple[str, float]]:
        return {2: ("untraced", 2000.0) if step >= 98 else ("input", 25.0)}

    window = window_from_events(_cause_events(causes), max_rows=STEPS)

    issue = _straggler_issue(_diagnose(window))

    assert issue is not None
    assert issue.score == pytest.approx(25.0 / 120.0)
    assert issue.ranks == (2,)
    assert issue.kind == "INPUT_STRAGGLER"
    assert issue.evidence["component_coverage"]["input"] == pytest.approx(1.0)
    assert issue.evidence["visible_cost_ms"] == pytest.approx(25.0)
    assert issue.evidence["step_time_ms"] == pytest.approx(120.0)
    # Recurrence still counts every scorable step.
    assert issue.evidence["eligible_steps"] == STEPS
    assert issue.evidence["affected_steps"] == STEPS


def test_each_named_rank_is_compared_on_the_steps_it_is_late() -> None:
    """r1 is 30 ms late on input on even steps, r3 30 ms late on H2D on odd
    steps. Both are named; each step compares its own late rank with the
    victim, so both causes show and neither covers 80% of the wait."""

    def causes(step: int) -> Mapping[int, tuple[str, float]]:
        return {1: ("input", 30.0)} if step % 2 == 0 else {3: ("h2d", 30.0)}

    window = window_from_events(_cause_events(causes), max_rows=STEPS)

    issue = _straggler_issue(_diagnose(window))

    assert issue is not None
    assert issue.ranks == (1, 3)
    assert issue.evidence["victim_rank"] == 0
    assert issue.kind == "STRAGGLER"
    coverage = issue.evidence["component_coverage"]
    assert coverage["input"] == pytest.approx(0.5)
    assert coverage["h2d"] == pytest.approx(0.5)


def test_recurrence_describes_the_named_rank() -> None:
    """r0 is 12 ms late on 46 steps, r2 60 ms late on 44 steps, and 10
    steps are balanced. Only r2 leads by enough to be named, though r0 is
    the latest rank on more affected steps."""

    def delays(step: int) -> Mapping[int, float]:
        if step < 46:
            return {0: 12.0}
        if step < 90:
            return {2: 60.0}
        return {}

    issue = _straggler_issue(_diagnose(_window(delays)))

    assert issue is not None
    assert issue.ranks == (2,)
    evidence = issue.evidence
    assert evidence["affected_steps"] == 90
    assert evidence["dominant_culprit_rank"] == 2
    assert evidence["dominant_culprit_steps"] == 44
    assert evidence["culprit_stability_fraction"] == 44 / 90
    assert evidence["culprit_cost_fraction"] == pytest.approx(
        (44 * 60.0) / (44 * 60.0 + 46 * 12.0)
    )


def test_card_names_every_named_rank() -> None:
    step_time = _summary_payload(_alternating)
    diagnosis = step_time["diagnosis"]
    primary = build_primary_diagnosis(
        system_summary={},
        process_summary={},
        step_time_summary=step_time,
        step_memory_summary={},
    )

    assert diagnosis["ranks"] == [1, 3]
    assert diagnosis["summary"] == (
        "r1 and r3 waited 20.0 and 20.0 ms for input, compared with 5.0 ms "
        "on r0."
    )
    assert format_run_why(primary, step_time) == (
        "R1 waited 20.0 ms for input; R3 waited 20.0 ms for input; "
        "R0 waited 5.0 ms for input."
    )
    assert format_run_recurrence(primary, step_time) == (
        "Observed rank skew on 100/100 eligible steps; R1 and R3 were "
        "implicated on 100/100 affected steps."
    )


def test_card_names_every_rank_of_an_unattributed_set() -> None:
    step_time = _summary_payload(_alternating, untraced=True)
    primary = build_primary_diagnosis(
        system_summary={},
        process_summary={},
        step_time_summary=step_time,
        step_memory_summary={},
    )

    assert primary["kind"] == "STRAGGLER"
    assert format_run_why(primary, step_time) == (
        "The other ranks lost about 30.0 ms per step waiting for R1 and R3; "
        "no measured component explained the wait."
    )


def test_recurrence_reaches_final_summary_json(tmp_path: Path) -> None:
    db_path = tmp_path / "telemetry.db"
    create_step_time_database(
        db_path, SCENARIOS_BY_NAME["rotating_rank_straggler"]
    )
    session_root = tmp_path / "session"
    session_root.mkdir()
    payload = FinalReportGenerator(
        sections=(StepTimeSummarySection(),)
    ).generate(str(db_path), session_root=str(session_root))
    write_summary_artifacts(
        db_path=str(db_path),
        payload=payload,
        session_root=str(session_root),
    )

    stored = json.loads(
        (session_root / "final_summary.json").read_text(encoding="utf-8")
    )
    evidence = stored["step_time"]["diagnosis"]["evidence"]

    assert stored["schema_version"] == 2.1
    assert stored["primary_diagnosis"]["kind"] == "INPUT_STRAGGLER"
    # 24 aligned steps, every rank slow on 6 of them; the tie goes to r0.
    assert {key: evidence[key] for key in RECURRENCE_KEYS[:6]} == {
        "eligible_steps": 24,
        "affected_steps": 24,
        "persistence_fraction": 1.0,
        "dominant_culprit_rank": 0,
        "dominant_culprit_steps": 6,
        "culprit_stability_fraction": 0.25,
    }
    assert "culprit_rank" not in evidence
    assert (
        "Evidence: Observed rank skew on 24/24 eligible steps; the "
        "implicated rank changed" in stored["text"]
    )
