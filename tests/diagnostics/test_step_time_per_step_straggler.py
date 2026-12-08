# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Rank stragglers are scored per aligned step before averaging (#617).

Windows are built through the production analyzer from a DDP barrier model:
a rank delayed by ``D`` ms before the gradient synchronization reaches it
``D`` ms late, so every peer waits ``D`` ms longer inside Backward. Per rank
and step::

    pre_r      = input_wait_r + h2d_r + forward_r
    backward_r = own_backward + (max_k pre_k - pre_r)

With one delayed rank per step, the per-step gap is ``D`` and the reference
rank's Step Time is the balanced step plus ``D``. ``_model_score`` writes
that out, so every expected score below comes from the model, not from the
detector.
"""

from __future__ import annotations

import math
import re
from dataclasses import replace
from itertools import accumulate
from typing import Callable, Iterable, Mapping, Optional, Sequence

import pytest

from tests.step_time.factories import (
    event_stats,
    rank_average,
    window_from_events,
)
from tests.step_time.scenarios import EVENT_NAMES
from traceml_ai.diagnostics.model_diagnostics import (
    build_model_diagnostics_payload,
)
from traceml_ai.diagnostics.step_time.api import diagnose_step_time_window
from traceml_ai.diagnostics.step_time.context import build_step_time_context
from traceml_ai.diagnostics.step_time.policy import (
    SUMMARY_STEP_TIME_POLICY,
    DiagnosisThresholds,
    StepTimeDiagnosisPolicy,
)
from traceml_ai.diagnostics.step_time.rules import RankStragglerRule
from traceml_ai.renderers.step_time.renderer import format_cli_diagnosis
from traceml_ai.reporting.html import render_training_report
from traceml_ai.reporting.primary_diagnosis import build_primary_diagnosis
from traceml_ai.reporting.sections.step_time import StepTimeSummarySection
from traceml_ai.reporting.terminal_card.card import (
    build_summary_card,
    card_to_plain,
)
from traceml_ai.reporting.terminal_card.step_time import format_run_why
from traceml_ai.step_time.model import (
    StepTimeRepositorySnapshot,
    StepTimeSourceRow,
    StepTimeWindow,
)
from traceml_ai.step_time.sqlite import normalize_step_time_events

RANKS = 4
STEPS = 100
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
# Recurrence counts (#374) and step counts stay out of the payload.
ABSENT_KEYS = (
    "scorable_steps",
    "affected_steps",
    "dominant_suspect_rank",
    "dominant_suspect_steps",
)
RANK_TOKEN = re.compile(r"\br\d+\b|\bR\d+\b")

Delays = Callable[[int], Mapping[int, float]]


def _barrier_step(
    delays: Mapping[int, float],
    *,
    ranks: int,
    carriers: Sequence[str],
) -> dict[int, dict]:
    """One DDP step of the barrier model, as selected-clock metric values.

    ``carriers`` are the measured phases that report a rank's delay. With
    none, the delay is work inside the traced step that no phase measures.
    """
    pre = {
        rank: INPUT_WAIT + H2D + FORWARD + delays.get(rank, 0.0)
        for rank in range(ranks)
    }
    slowest = max(pre.values())
    out = {}
    for rank in range(ranks):
        delay = delays.get(rank, 0.0)
        backward = OWN_BACKWARD + (slowest - pre[rank])
        values = {"input_wait": INPUT_WAIT, "h2d": H2D, "forward": FORWARD}
        for carrier in carriers:
            values[carrier] += delay
        traced = values["h2d"] + values["forward"] + backward + OPTIMIZER
        out[rank] = {
            **values,
            "backward": backward,
            "optimizer_step": OPTIMIZER,
            "traced_step_time": traced + (0.0 if carriers else delay),
        }
    return out


def _events(
    delays: Delays,
    *,
    ranks: int = RANKS,
    steps: int = STEPS,
    carriers: Sequence[str] = ("input_wait",),
) -> dict[int, dict[int, dict]]:
    """Per-rank, per-step raw events for the barrier model."""
    per_rank: dict[int, dict[int, dict]] = {rank: {} for rank in range(ranks)}
    for step in range(steps):
        values = _barrier_step(delays(step), ranks=ranks, carriers=carriers)
        for rank, metrics in values.items():
            per_rank[rank][step] = {
                EVENT_NAMES[metric]: event_stats(cpu_ms=value)
                for metric, value in metrics.items()
            }
    return per_rank


def _raw_events(
    per_step: Callable[[int], Mapping[int, Mapping[str, float]]],
    *,
    ranks: int = RANKS,
    steps: int = STEPS,
) -> dict[int, dict[int, dict]]:
    """Raw events from explicit per-rank values; absent metrics are unmeasured.

    Traced Step Time is H2D + Forward + Backward + Optimizer.
    """
    per_rank: dict[int, dict[int, dict]] = {rank: {} for rank in range(ranks)}
    for step in range(steps):
        for rank, values in per_step(step).items():
            traced = sum(
                values.get(metric, 0.0)
                for metric in ("h2d", "forward", "backward", "optimizer_step")
            )
            per_rank[rank][step] = {
                EVENT_NAMES[metric]: event_stats(cpu_ms=value)
                for metric, value in {
                    **values,
                    "traced_step_time": traced,
                }.items()
            }
    return per_rank


def _window(
    delays: Delays,
    *,
    ranks: int = RANKS,
    steps: int = STEPS,
    carriers: Sequence[str] = ("input_wait",),
    training_strategy: str = "ddp",
) -> StepTimeWindow:
    return window_from_events(
        _events(delays, ranks=ranks, steps=steps, carriers=carriers),
        max_rows=steps,
        training_strategy=training_strategy,
    )


def _model_score(delays: Delays, *, steps: int = STEPS) -> float:
    """sum(per-step gap) / sum(reference Step Time) under the model.

    Valid when the reference rank of every step is not delayed.
    """
    largest = [
        max(delays(step).values(), default=0.0) for step in range(steps)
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
    value: Optional[float] = None,
) -> StepTimeWindow:
    """Set one rank's per-step value, unmeasured by default; averages stay."""
    dropped = set(steps)
    rank_facts = tuple(
        (
            replace(
                facts,
                steps=tuple(
                    (
                        replace(
                            step,
                            values=replace(step.values, **{field: value}),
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
        assert issue.evidence[key] is None
    for text in (issue.summary, issue.action):
        assert RANK_TOKEN.search(text) is None, text
        assert "culprit" not in text.lower()
        assert "victim" not in text.lower()
    assert "no single rank is named for the window" in issue.summary


def _runs(*runs: tuple[int, Mapping[int, float]]) -> Delays:
    """Delays for consecutive runs of steps, each ``(steps, {rank: ms})``."""
    table = [delays for count, delays in runs for _ in range(count)]
    return lambda step: table[step]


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


def _phases(
    input_wait: float, h2d: Optional[float], forward: float, backward: float
) -> dict[str, float]:
    """One rank's step values; ``h2d=None`` means H2D was not measured."""
    values = {
        "input_wait": input_wait,
        "forward": forward,
        "backward": backward,
        "optimizer_step": OPTIMIZER,
    }
    if h2d is not None:
        values["h2d"] = h2d
    return values


def _two_rank_component_inversion(step: int) -> Mapping[int, dict]:
    """r0 is the slow rank on 60 steps (50 ms gap) and r1 on 40 (10 ms gap).

    On its own steps r1 waits 100 ms longer for input, more than its gap,
    so r1 averages more input wait than r0 although r0 carries the gap.
    """
    if step < 60:
        return {
            0: _phases(55.0, H2D, 30.0, 45.0),
            1: _phases(5.0, H2D, 30.0, 95.0),
        }
    return {
        0: _phases(5.0, H2D, 30.0, 55.0),
        1: _phases(105.0, H2D, 30.0, 45.0),
    }


def _reference_rank_without_h2d(step: int) -> Mapping[int, dict]:
    """r2 is 45 ms late on H2D for 90 steps; r3 never measured H2D."""
    if step < 90:
        backward, h2d = (90.0, 90.0, 45.0, 95.0), (5.0, 5.0, 50.0, None)
    else:
        backward, h2d = (90.0, 150.0, 90.0, 95.0), (5.0, 5.0, 5.0, None)
    return {
        rank: _phases(INPUT_WAIT, h2d[rank], FORWARD, backward[rank])
        for rank in range(RANKS)
    }


def _zero_gap_steps_with_input_excess(step: int) -> Mapping[int, dict]:
    """Each rank is 100 ms late on input on 5 of the first 20 steps.

    On the other 80 steps every rank has the same Backward, so the gap is
    zero, while r0 waits 50 ms longer for input than the reference rank.
    """
    if step < 20:
        late = step // 5
        return {
            rank: (
                _phases(105.0, H2D, FORWARD, OWN_BACKWARD)
                if rank == late
                else _phases(INPUT_WAIT, H2D, FORWARD, 145.0)
            )
            for rank in range(RANKS)
        }
    return {
        rank: (
            _phases(55.0, H2D, 10.0, OWN_BACKWARD)
            if rank == 0
            else _phases(INPUT_WAIT, H2D, 60.0, OWN_BACKWARD)
        )
        for rank in range(RANKS)
    }


# Equal multisets of per-step gaps on r1 and r2, in different orders.
_R1_GAPS = (8.0 + 2.0**-49, 8.0 - 2.0**-49, 16.0 + 2.0**-48)
_R2_GAPS = (16.0 + 2.0**-48, 8.0 + 2.0**-49, 8.0 - 2.0**-49)


def _reordered_equal_gaps(step: int) -> Mapping[int, dict]:
    """r1 is the slow rank on steps 0 to 2 and r2 on steps 3 to 5."""
    slow, gap = (1, _R1_GAPS[step]) if step < 3 else (2, _R2_GAPS[step - 3])
    return {
        rank: _phases(
            INPUT_WAIT, H2D, FORWARD, 1.0 if rank == slow else 1.0 + gap
        )
        for rank in range(RANKS)
    }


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
    for key in ABSENT_KEYS:
        assert key not in issue.evidence

    evidence = _context(window).rank_straggler
    assert evidence is not None
    assert evidence.scorable_steps == STEPS
    for key in ABSENT_KEYS[1:]:
        assert not hasattr(evidence, key)


@pytest.mark.parametrize(
    ("delays", "average_gap", "reference_rank"),
    [
        # Every rank has the same window-average Backward: averaging first
        # scored zero. Equal averages sort by rank, so r2 is the reference.
        pytest.param(_rotating, 0.0, 2, id="rotating_all_ranks"),
        # r1 and r3 average 60 ms against 75 ms: averaging first halved the
        # gap. Their gap shares tie at 50%.
        pytest.param(_alternating, 15.0, 0, id="two_of_four_alternating"),
    ],
)
def test_rotating_delay_scores_but_names_no_rank(
    delays: Delays,
    average_gap: float,
    reference_rank: int,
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
    assert result.reference_rank == reference_rank
    assert issue.evidence["visible_cost_ms"] == pytest.approx(30.0)
    assert issue.evidence["step_time_ms"] == pytest.approx(125.0)


def _turns(steps_by_rank: Mapping[int, int]) -> Delays:
    """Each rank in turn is delayed by 30 ms for its number of steps."""
    return _runs(
        *((count, {rank: 30.0}) for rank, count in steps_by_rank.items())
    )


def _alternate(first: float, second: float) -> Delays:
    """Two ranks take turns: r0 on even steps, r1 on odd steps."""
    return lambda step: {0: first} if step % 2 == 0 else {1: second}


@pytest.mark.parametrize(
    ("ranks", "steps", "delays", "named", "reference_rank"),
    [
        # Two ranks: the window-average pair must reach the threshold too.
        (2, STEPS, lambda step: {1: 30.0}, 1, 0),
        (2, STEPS, _alternate(30.0, 30.0), None, 1),
        # r0 carries 51/101 of the gap; the average pair gap is 30/101 ms.
        (2, STEPS + 1, _alternate(30.0, 30.0), None, 1),
        # r0 carries 50.1% of the gap; the average pair gap is 0.05 ms.
        (2, STEPS, _alternate(20.1, 20.0), None, 1),
        # At 30 ms the score is 0.24, so the average pair reaches 10% only
        # from a share of 0.5 + 0.05 / 0.24 = 0.708.
        (2, STEPS, _runs((60, {0: 30.0}), (40, {1: 30.0})), None, 1),
        (2, STEPS, _runs((80, {0: 30.0}), (20, {1: 30.0})), 0, 1),
        # Four ranks: largest gap share against the 50% setting.
        (4, STEPS, _turns({2: 51, 1: 49}), 2, 0),
        (4, STEPS, _turns({2: 50, 1: 30, 3: 20}), 2, 3),
        (4, STEPS, _turns({2: 49, 1: 48, 3: 3}), None, 3),
        (4, STEPS, _turns({2: 50, 1: 50}), None, 0),
        # r2 is the suspect on 40% of the steps with 60% of the gap.
        (4, STEPS, _runs((40, {2: 45.0}), (60, {1: 20.0})), 2, 0),
        # r1 is also late on r2's steps and has the lowest window-average
        # Backward (49 ms against 75 ms), but r2 carries 4/7 of the gap.
        (4, STEPS, _runs((40, {2: 100.0, 1: 90.0}), (60, {1: 50.0})), 2, 0),
    ],
    ids=[
        "two_ranks_fixed_pair_named",
        "two_ranks_even_50_50_names_no_rank",
        "two_ranks_odd_51_50_names_no_rank",
        "two_ranks_unequal_20_1_vs_20_0_names_no_rank",
        "two_ranks_60_40_below_share_0_708_names_no_rank",
        "two_ranks_80_20_above_share_0_708_named",
        "share_0_51_just_above_named",
        "share_0_50_0_30_0_20_at_setting_named",
        "share_0_49_just_below_names_no_rank",
        "share_0_50_exact_tie_names_no_rank",
        "gap_share_beats_step_count",
        "gap_share_rank_is_not_the_average_suspect",
    ],
)
def test_naming_gate_keeps_score_and_reference_rank(
    ranks: int,
    steps: int,
    delays: Delays,
    named: Optional[int],
    reference_rank: int,
) -> None:
    result = _diagnose(_window(delays, ranks=ranks, steps=steps))
    issue = _straggler_issue(result)

    assert issue is not None
    assert issue.kind == "INPUT_STRAGGLER"
    assert issue.score == pytest.approx(_model_score(delays, steps=steps))
    assert result.reference_rank == reference_rank
    if named is None:
        _assert_no_rank_named(issue)
        return
    assert issue.ranks == (named,)
    assert issue.evidence["culprit_rank"] == named
    assert issue.evidence["victim_rank"] == reference_rank


def test_victim_falls_back_when_the_reference_rank_is_named() -> None:
    # r2 is the only suspect with a gap (20 steps). On the other steps
    # three ranks are late together, so their steps carry no gap but they
    # push r2 to the upper median of the window averages. r1 is late least
    # often, so it averages the most Backward.
    delays = _runs(
        (20, {2: 150.0}),
        (40, {0: 80.0, 1: 80.0, 3: 80.0}),
        (40, {0: 30.0, 2: 30.0, 3: 30.0}),
    )
    result = _diagnose(_window(delays))
    issue = _straggler_issue(result)

    assert result.reference_rank == 2
    assert issue is not None
    assert issue.score == pytest.approx(
        (20 * 150.0) / (20 * 245.0 + 40 * 175.0 + 40 * 125.0)
    )
    assert issue.ranks == (2,)
    # r1 is the reference of every step on which r2 is the suspect, and
    # its window averages point the same way as the finding.
    assert issue.evidence["victim_rank"] == 1
    assert issue.evidence["visible_victim_ms"] == pytest.approx(87.0)
    assert issue.evidence["visible_culprit_ms"] == pytest.approx(77.0)
    assert issue.summary == (
        "r2 waited 47.0 ms for input, compared with 37.0 ms on r1."
    )


# The fallback victim r1 averages less Backward (75 against 85 ms) and more
# input wait (57 against 47 ms) than r2, the rank that carries the gap.
_INVERTED_FALLBACK = _runs(
    (20, {2: 150.0}),
    (40, {0: 100.0, 1: 100.0, 3: 100.0}),
    (40, {0: 30.0, 1: 30.0, 2: 30.0}),
)


@pytest.mark.parametrize(
    ("build", "kind", "score"),
    [
        pytest.param(
            lambda: _window(_INVERTED_FALLBACK),
            "INPUT_STRAGGLER",
            3000.0 / 17700.0,
            id="fallback_victim_inverted",
        ),
        # Without a measured cause only the visible values are printed.
        pytest.param(
            lambda: _window(_INVERTED_FALLBACK, carriers=()),
            "STRAGGLER",
            3000.0 / 17700.0,
            id="fallback_victim_visible_inverted",
        ),
        # The victim r3 averages 64.4 ms of input wait against 45.0 ms.
        pytest.param(
            lambda: _window(
                _runs((40, {2: 100.0}), (60, {0: 100.0, 1: 99.0, 3: 99.0}))
            ),
            "INPUT_STRAGGLER",
            4060.0 / 19500.0,
            id="reference_victim_inverted",
        ),
        pytest.param(
            lambda: window_from_events(
                _raw_events(_two_rank_component_inversion, ranks=2),
                max_rows=STEPS,
            ),
            "INPUT_STRAGGLER",
            3400.0 / 12900.0,
            id="two_ranks_component_inverted",
        ),
    ],
)
def test_named_pair_must_agree_with_its_window_averages(
    build: Callable[[], StepTimeWindow],
    kind: str,
    score: float,
) -> None:
    issue = _straggler_issue(_diagnose(build()))

    assert issue is not None
    assert issue.kind == kind
    assert issue.score == pytest.approx(score)
    _assert_no_rank_named(issue)


@pytest.mark.parametrize(
    ("carriers", "kind"),
    [
        # Input wait and H2D compete for the label; forward does not.
        (("input_wait", "forward"), "INPUT_STRAGGLER"),
        (("input_wait", "h2d"), "STRAGGLER"),
        (("forward",), "COMPUTE_STRAGGLER"),
        (("h2d",), "H2D_STRAGGLER"),
        ((), "STRAGGLER"),
    ],
    ids=["input_compute", "input_h2d", "compute", "h2d", "unmeasured"],
)
def test_cause_label(carriers: tuple[str, ...], kind: str) -> None:
    issue = _straggler_issue(_diagnose(_window(_fixed, carriers=carriers)))

    assert issue is not None
    assert issue.kind == kind
    for component, carrier in (
        ("input", "input_wait"),
        ("h2d", "h2d"),
        ("compute", "forward"),
    ):
        expected = 1.0 if carrier in carriers else 0.0
        coverage = issue.evidence["component_coverage"][component]
        assert coverage == pytest.approx(expected)


@pytest.mark.parametrize(
    ("delay", "crosses_warn"),
    [
        pytest.param(30.0, False, id="below_warn"),
        pytest.param(40.0, True, id="above_warn"),
    ],
)
def test_intermittent_delay_scores_the_whole_window(
    delay: float,
    crosses_warn: bool,
) -> None:
    delays = _intermittent(delay)
    window = _window(delays)
    expected = (30 * delay) / (30 * (BALANCED_STEP_MS + delay) + 70 * 95.0)
    assert _model_score(delays) == pytest.approx(expected)
    warn = SUMMARY_STEP_TIME_POLICY.thresholds.straggler_score_warn
    assert (expected >= warn) is crosses_warn
    lowered = DiagnosisThresholds(straggler_score_warn=0.05)

    result = _diagnose(window)
    issue = _straggler_issue(result)
    # Rank 2 averages less Backward than r0, r1 and r3; r1 is the upper
    # median with or without a finding.
    assert result.reference_rank == 1
    if not crosses_warn:
        assert issue is None
        assert _context(window).rank_straggler is None
        # A lower warning threshold exposes the same window score.
        issue = _straggler_issue(_diagnose(window, lowered))

    assert issue is not None
    assert issue.score == pytest.approx(expected)
    assert issue.severity == "warn"
    # Rank 2 carries all of the gap.
    assert issue.ranks == (2,)
    assert issue.evidence["culprit_rank"] == 2


def test_single_long_stall_is_dominated_by_one_step() -> None:
    """Known limitation: the ratio of sums lets one step carry the window.

    The stalled rank carries all of the summed gap, so it is named.
    """
    window = _window(_single_stall)
    expected = 1500.0 / ((BALANCED_STEP_MS + 1500.0) + 99 * BALANCED_STEP_MS)
    assert _model_score(_single_stall) == pytest.approx(expected)

    result = _diagnose(window)
    issue = _straggler_issue(result)

    assert issue is not None
    assert issue.kind == "INPUT_STRAGGLER"
    assert issue.score == pytest.approx(expected)
    assert issue.severity == "warn"
    assert issue.ranks == (2,)
    assert issue.evidence["culprit_rank"] == 2
    assert result.reference_rank == 1


def test_balanced_window_has_no_finding_and_keeps_reference_rank() -> None:
    window = _window(_balanced)
    result = _diagnose(window)

    assert _straggler_issue(result) is None
    assert _context(window).rank_straggler is None
    # Zero summed gap. Equal averages sort by rank; the upper median of
    # four ranks is r2.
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
    ("rank", "field", "dropped", "scorable", "value"),
    [
        pytest.param(
            0, "backward_ms", range(10), 90, None, id="visible_metric"
        ),
        pytest.param(
            1, "step_time_ms", range(5), 95, None, id="reference_time"
        ),
        # A non-finite value is not a measurement either.
        pytest.param(
            0, "backward_ms", range(10), 90, math.nan, id="visible_metric_nan"
        ),
    ],
)
def test_unmeasured_step_is_not_scorable(
    rank: int,
    field: str,
    dropped: range,
    scorable: int,
    value: Optional[float],
) -> None:
    window = _without(
        _window(_fixed), rank=rank, field=field, steps=dropped, value=value
    )

    evidence = _context(window).rank_straggler

    assert evidence is not None
    assert evidence.scorable_steps == scorable
    # A zero Backward on r0 would make r0 the slow rank on those steps and
    # raise the score; skipping the steps keeps the fixed-delay score.
    assert evidence.score == pytest.approx(0.24)
    assert evidence.culprit_rank == 2


@pytest.mark.parametrize(
    ("rank", "field", "dropped", "kind", "input_coverage"),
    [
        # r2's input wait is unmeasured on 30 steps: those steps cover no
        # input gap, so input covers 70% and names no cause.
        pytest.param(
            2, "input_wait_ms", range(30), "STRAGGLER", 0.7, id="input"
        ),
        # r1, the reference of every step, never measured H2D.
        pytest.param(
            1, "h2d_ms", range(STEPS), "INPUT_STRAGGLER", 1.0, id="h2d"
        ),
    ],
)
def test_unmeasured_component_adds_no_covered_gap(
    rank: int,
    field: str,
    dropped: range,
    kind: str,
    input_coverage: float,
) -> None:
    window = _without(_window(_fixed), rank=rank, field=field, steps=dropped)

    issue = RankStragglerRule().evaluate(_context(window))

    assert issue is not None
    assert issue.kind == kind
    assert issue.score == pytest.approx(0.24)
    coverage = issue.evidence["component_coverage"]
    assert coverage["input"] == pytest.approx(input_coverage)
    # The mean excess is the covered gap over every scored step.
    assert issue.evidence["component_excesses_ms"]["input"] == (
        pytest.approx(input_coverage * 30.0)
    )
    assert ("h2d" in coverage) is (field != "h2d_ms")


@pytest.mark.parametrize(
    ("kept_steps", "expected_severity"),
    [
        pytest.param(1, None, id="below_warning_gate"),
        pytest.param(10, "warn", id="below_confident_gate"),
        pytest.param(STEPS, "crit", id="confident"),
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

    context = _context(window)
    assert context.rank_straggler is not None
    assert context.rank_straggler.scorable_steps == kept_steps
    issue = RankStragglerRule().evaluate(context)
    diagnosed = _straggler_issue(_diagnose(window))

    if expected_severity is None:
        assert issue is None
        assert diagnosed is None
        return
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


def _summary_payload(per_rank: dict[int, dict[int, dict]]) -> dict:
    """Project raw per-rank events through the final-summary section."""
    rows = []
    for rank, steps in per_rank.items():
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
        global_ranks=tuple(sorted(per_rank)),
    )
    return StepTimeSummarySection().build_from_data(snapshot).payload


def _primary(step_time: dict) -> dict:
    return build_primary_diagnosis(
        system_summary={},
        process_summary={},
        step_time_summary=step_time,
        step_memory_summary={},
    )


@pytest.mark.parametrize(
    ("carriers", "kind", "status"),
    [
        pytest.param(
            ("input_wait",), "INPUT_STRAGGLER", "INPUT STRAGGLER", id="input"
        ),
        pytest.param((), "STRAGGLER", "STRAGGLER", id="unattributed"),
    ],
)
def test_every_renderer_handles_a_finding_with_no_named_rank(
    carriers: tuple[str, ...],
    kind: str,
    status: str,
) -> None:
    window = _window(_rotating, carriers=carriers)
    diagnosis = _diagnose(window).primary
    assert diagnosis.worst_rank is None
    assert RANK_TOKEN.search(format_cli_diagnosis(diagnosis)) is None
    dashboard = build_model_diagnostics_payload(
        step_time_window=window,
        step_time_diagnosis=diagnosis,
        step_memory_metrics=(),
    ).to_dict()
    item = next(
        item for item in dashboard["items"] if item["source"] == "step_time"
    )
    assert item["kind"] == kind
    assert item["worst_rank"] is None
    assert RANK_TOKEN.search(item["reason"] + item["action"]) is None

    step_time = _summary_payload(_events(_rotating, carriers=carriers))
    summary = step_time["diagnosis"]
    assert summary["kind"] == kind
    assert summary["score"] == pytest.approx(_model_score(_rotating))
    assert summary["ranks"] == []
    for key in NAMED_KEYS:
        assert summary["evidence"][key] is None
    for key in ABSENT_KEYS:
        assert key not in summary["evidence"]

    primary = build_primary_diagnosis(
        system_summary={},
        process_summary={},
        step_time_summary=step_time,
        step_memory_summary={},
    )
    why = format_run_why(primary, step_time)
    assert primary["kind"] == kind
    assert why == summary["summary"]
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
    for token in ("None", "rNone", "null"):
        assert token not in card
    html = render_training_report(
        {"primary_diagnosis": primary, "step_time": step_time}
    )
    assert status in html


_UNNAMED = "on an average step, and no single rank is named for the window"


@pytest.mark.parametrize(
    ("carriers", "kind", "summary"),
    [
        pytest.param(
            ("input_wait",),
            "INPUT_STRAGGLER",
            "The slowest rank waited 30.0 ms longer for input than the "
            f"reference rank {_UNNAMED}.",
            id="input",
        ),
        pytest.param(
            ("h2d",),
            "H2D_STRAGGLER",
            "The slowest rank spent 30.0 ms longer on H2D transfers than the "
            f"reference rank {_UNNAMED}.",
            id="h2d",
        ),
        pytest.param(
            ("forward",),
            "COMPUTE_STRAGGLER",
            "The slowest rank spent 30.0 ms longer in Forward than the "
            f"reference rank {_UNNAMED}.",
            id="compute",
        ),
        pytest.param(
            (),
            "STRAGGLER",
            f"Ranks differed by 30.0 ms in Backward {_UNNAMED}; "
            "cause not measured.",
            id="unattributed",
        ),
        pytest.param(
            ("input_wait", "h2d"),
            "STRAGGLER",
            f"Ranks differed by 30.0 ms in Backward {_UNNAMED}; "
            "input wait and H2D both cover the gap.",
            id="input_and_h2d",
        ),
    ],
)
def test_unnamed_finding_text(
    carriers: tuple[str, ...],
    kind: str,
    summary: str,
) -> None:
    issue = _straggler_issue(_diagnose(_window(_rotating, carriers=carriers)))

    assert issue is not None
    assert issue.kind == kind
    assert issue.summary == summary
    _assert_no_rank_named(issue)


@pytest.mark.parametrize(
    ("delays", "carriers", "note"),
    [
        # r2 is named against r3; the pair differs by 9 ms while the mean
        # per-step gap is 30 ms.
        pytest.param(
            _turns({2: 50, 1: 30, 3: 20}),
            (),
            "cause not measured",
            id="share_0_50_0_30_0_20",
        ),
        pytest.param(
            _fixed,
            ("input_wait", "h2d"),
            "input wait and H2D both cover the gap",
            id="input_and_h2d_both_cover",
        ),
    ],
)
def test_generic_straggler_card_prints_the_named_pair_gap(
    delays: Delays,
    carriers: tuple[str, ...],
    note: str,
) -> None:
    step_time = _summary_payload(_events(delays, carriers=carriers))
    primary = _primary(step_time)
    summary = step_time["diagnosis"]["summary"]
    why = format_run_why(primary, step_time)

    assert primary["kind"] == "STRAGGLER"
    assert summary.endswith(f"; {note}.")
    victim_ms, culprit_ms = map(float, re.findall(r"(\d+\.\d) ms", summary))
    (gap_ms,) = map(float, re.findall(r"(\d+\.\d) ms", why))
    assert gap_ms == pytest.approx(victim_ms - culprit_ms)
    assert why.endswith("No single measured component explained the gap.")


def test_reference_rank_without_h2d_prints_no_zero_measurement() -> None:
    step_time = _summary_payload(_raw_events(_reference_rank_without_h2d))
    diagnosis = step_time["diagnosis"]
    why = format_run_why(_primary(step_time), step_time)

    assert diagnosis["kind"] == "H2D_STRAGGLER"
    assert diagnosis["ranks"] == []
    for text in (diagnosis["summary"], diagnosis["action"], why):
        assert re.search(r"(?<![\d.])0\.0 ms", text) is None, text


def test_unnamed_component_excess_never_exceeds_the_mean_gap() -> None:
    window = window_from_events(
        _raw_events(_zero_gap_steps_with_input_excess), max_rows=STEPS
    )
    issue = _straggler_issue(_diagnose(window))

    assert issue is not None
    assert issue.kind == "INPUT_STRAGGLER"
    assert issue.ranks == ()
    (printed_ms,) = map(float, re.findall(r"(\d+\.\d) ms", issue.summary))
    assert printed_ms <= issue.evidence["visible_cost_ms"]


def test_tied_gap_shares_name_no_rank_in_any_summation_order() -> None:
    # Summed left to right, the gaps give 32.0 and 32.00000000000001.
    assert [*accumulate(_R1_GAPS)][-1] != [*accumulate(_R2_GAPS)][-1]
    window = window_from_events(
        _raw_events(_reordered_equal_gaps, steps=6), max_rows=6
    )
    issue = _straggler_issue(_diagnose(window))

    assert issue is not None
    assert issue.kind == "STRAGGLER"
    _assert_no_rank_named(issue)


@pytest.mark.parametrize(
    "delays",
    [
        pytest.param(_fixed, id="fixed"),
        pytest.param(_rotating, id="rotating"),
        pytest.param(_single_stall, id="single_stall"),
    ],
)
def test_primary_diagnosis_reproduces_the_detector_score(
    delays: Delays,
) -> None:
    step_time = _summary_payload(_events(delays))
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
