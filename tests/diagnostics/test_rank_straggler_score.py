# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Lost-time rank-straggler score on windows built per rank and step.

Windows come from the production analyzer. A rank delayed by ``own`` ms
before the gradient synchronization makes every peer wait; with ``late``
the largest delay on the step, rank ``r`` waits ``late - own`` ms. That
wait is the rank's lost time, so the delayed rank loses nothing.

Single-clock windows use the DDP barrier model: the wait shows in host
Backward. Dual-clock windows set both clocks per phase, and each test
chooses where the host clock shows the wait. Every expected score below is
written from the construction, not read from the scorer.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Callable, Iterable, Mapping, Optional

import pytest

from tests.step_time.factories import (
    clock_step_events,
    window_from_events,
    window_from_rank_averages,
)
from traceml_ai.diagnostics.step_time.policy import SUMMARY_STEP_TIME_POLICY
from traceml_ai.diagnostics.step_time.rank_straggler import (
    RankStragglerScore,
    score_rank_straggler,
)
from traceml_ai.step_time.model import StepTimeStepFacts, StepTimeWindow

RANKS = 4
STEPS = 100
INPUT_WAIT = 5.0
H2D = 5.0
FORWARD = 30.0
OWN_BACKWARD = 45.0
OPTIMIZER = 10.0
# Step Time of a step on which no rank is delayed.
BALANCED_STEP_MS = INPUT_WAIT + H2D + FORWARD + OWN_BACKWARD + OPTIMIZER
DELAY = 30.0
THRESHOLDS = SUMMARY_STEP_TIME_POLICY.thresholds

Delays = Callable[[int], Mapping[int, float]]
# (step, rank, own delay, wait) -> (host phases, GPU phases or None)
Clocks = Callable[[int, int, float, float], tuple[dict, Optional[dict]]]


def _phases(
    *,
    input_wait: float = INPUT_WAIT,
    h2d: Optional[float] = H2D,
    forward: float = FORWARD,
    backward: float = OWN_BACKWARD,
    optimizer: float = OPTIMIZER,
) -> dict[str, float]:
    """One clock's phases; the traced step has no untraced residual."""
    values = {
        "input_wait": input_wait,
        "forward": forward,
        "backward": backward,
        "optimizer_step": optimizer,
        "traced_step_time": (h2d or 0.0) + forward + backward + optimizer,
    }
    if h2d is not None:
        values["h2d"] = h2d
    return values


def _window(
    delays: Delays,
    clocks: Clocks,
    *,
    ranks: int = RANKS,
    steps: int = STEPS,
    training_strategy: str = "ddp",
) -> StepTimeWindow:
    per_rank: dict[int, dict[int, dict]] = {rank: {} for rank in range(ranks)}
    for step in range(steps):
        delay = delays(step)
        late = max(delay.get(rank, 0.0) for rank in range(ranks))
        for rank in range(ranks):
            own = delay.get(rank, 0.0)
            host, device = clocks(step, rank, own, late - own)
            per_rank[rank][step] = clock_step_events(host, device)
    return window_from_events(
        per_rank,
        max_rows=steps,
        training_strategy=training_strategy,
    )


# ---------------------------------------------------------------------------
# Clock models: where each clock shows a rank's own delay and its wait.
# ---------------------------------------------------------------------------


def _barrier(step: int, rank: int, own: float, wait: float):
    """Single clock: the delay is input wait, the wait is in Backward."""
    return (
        _phases(input_wait=INPUT_WAIT + own, backward=OWN_BACKWARD + wait),
        None,
    )


def _host_blocks_below_gpu(step: int, rank: int, own: float, wait: float):
    """A waiting host blocks in Backward, yet its Backward stays below the
    GPU's: the host launches Backward early and the GPU runs long."""
    host = _phases(input_wait=INPUT_WAIT + own, backward=40.0 + wait)
    device = _phases(input_wait=INPUT_WAIT + own, backward=60.0 + wait)
    return host, device


def _hosts_blocked_in_optimizer(step: int, rank: int, own: float, wait: float):
    """Every host blocks on its GPU in the optimizer step, so each host
    spends far longer than its GPU there; host Backward only launches."""
    host = _phases(
        input_wait=INPUT_WAIT + own,
        backward=20.0,
        optimizer=100.0 + wait,
    )
    device = _phases(
        input_wait=INPUT_WAIT + own,
        backward=OWN_BACKWARD + wait,
    )
    return host, device


def _late_in_host_forward(step: int, rank: int, own: float, wait: float):
    """The late rank's own delay is host work inside Forward; its GPU
    Forward does not grow. Waiting hosts block in Backward."""
    host = _phases(forward=FORWARD + own, backward=OWN_BACKWARD + wait)
    device = _phases(backward=OWN_BACKWARD + wait)
    return host, device


def _waits_in_forward(step: int, rank: int, own: float, wait: float):
    """FSDP-like: the wait is inside Forward on both clocks."""
    values = _phases(input_wait=INPUT_WAIT + own, forward=FORWARD + wait)
    return values, dict(values)


def _h2d_unmeasured_on(ranks: Iterable[int]) -> Clocks:
    """``_host_blocks_below_gpu`` with H2D unmeasured on both clocks of
    ``ranks``."""
    missing = set(ranks)

    def clocks(step: int, rank: int, own: float, wait: float):
        h2d = None if rank in missing else H2D
        host = _phases(
            input_wait=INPUT_WAIT + own, h2d=h2d, backward=40.0 + wait
        )
        device = _phases(
            input_wait=INPUT_WAIT + own, h2d=h2d, backward=60.0 + wait
        )
        return host, device

    return clocks


def _host_only(clocks: Clocks) -> Clocks:
    """The same host phases on a single-clock window."""
    return lambda step, rank, own, wait: (
        clocks(step, rank, own, wait)[0],
        None,
    )


# ---------------------------------------------------------------------------
# Delay patterns
# ---------------------------------------------------------------------------


def _fixed(step: int) -> Mapping[int, float]:
    return {2: DELAY}


def _rotating(step: int) -> Mapping[int, float]:
    return {step % RANKS: DELAY}


def _rotating_two(step: int) -> Mapping[int, float]:
    return {step % 2: DELAY}


def _rotating_pairs(step: int) -> Mapping[int, float]:
    """Ranks 0 and 1 are late together on even steps, 2 and 3 on odd."""
    return {0: DELAY, 1: DELAY} if step % 2 == 0 else {2: DELAY, 3: DELAY}


def _single_stall(step: int) -> Mapping[int, float]:
    return {2: 1500.0} if step == 50 else {}


def _noise(step: int) -> Mapping[int, float]:
    """Healthy jitter: every rank 0 to 2 ms late, changing every step."""
    return {rank: ((step * 7 + rank * 3) % 5) * 0.5 for rank in range(RANKS)}


def _close_pair(latest_steps: int) -> Delays:
    """Rank 2 is the latest on ``latest_steps`` of every 20 steps; one
    other rank, rotating, is 3 ms behind the latest on every step."""
    others = (0, 1, 3)

    def delays(step: int) -> Mapping[int, float]:
        if step % 20 < latest_steps:
            return {2: DELAY, others[step % 3]: DELAY - 3.0}
        return {others[step % 3]: DELAY, 2: DELAY - 3.0}

    return delays


def _alternating_halves(step: int) -> Mapping[int, float]:
    """Rank 1 is the latest on the first half, rank 3 on the second; one
    of ranks 0 and 2 is 3 ms behind the latest on every step."""
    latest = 1 if step < STEPS // 2 else 3
    return {latest: DELAY, (0, 2)[step % 2]: DELAY - 3.0}


def _latest_on(latest_steps: int, *, delay: float, stalled: int) -> Delays:
    """Steps 0 and 1: rank ``stalled`` alone is ten times ``delay`` late,
    the largest gap, so the trim leaves out exactly these two. Steps 2 to
    99: rank 2 is the latest on the first ``latest_steps``, one other rank
    3 ms behind it; on the rest one other rank is the latest, another 3 ms
    behind, and rank 2 waits the whole delay."""
    others = (0, 1, 3)

    def delays(step: int) -> Mapping[int, float]:
        if step < 2:
            return {stalled: 10 * delay}
        if step - 2 < latest_steps:
            return {2: delay, others[step % 3]: delay - 3.0}
        return {others[step % 3]: delay, others[(step + 1) % 3]: delay - 3.0}

    return delays


def _score(
    window: StepTimeWindow, thresholds=THRESHOLDS
) -> RankStragglerScore:
    return score_rank_straggler(window, thresholds)


def _without(
    window: StepTimeWindow,
    *,
    rank: int,
    steps: Iterable[int],
    field: str,
    clock: str,
) -> StepTimeWindow:
    """Make one rank's per-step value unmeasured on one clock."""
    dropped = set(steps)

    def blank(facts: StepTimeStepFacts) -> StepTimeStepFacts:
        if facts.step not in dropped:
            return facts
        if clock == "gpu":
            device = replace(facts.gpu, **{field: None})
            return replace(facts, values=device, gpu=device)
        host = replace(facts.cpu, **{field: None})
        if facts.gpu is None:
            return replace(facts, values=host, cpu=host)
        return replace(facts, cpu=host)

    return replace(
        window,
        rank_facts=tuple(
            (
                replace(facts, steps=tuple(blank(s) for s in facts.steps))
                if facts.global_rank == rank
                else facts
            )
            for facts in window.rank_facts
        ),
    )


# ---------------------------------------------------------------------------
# Single clock
# ---------------------------------------------------------------------------


def test_fixed_slow_rank_is_named_with_its_constructed_loss() -> None:
    result = _score(_window(_fixed, _barrier))

    assert result.status == "fixed"
    assert result.ranks == (2,)
    assert result.score == pytest.approx(DELAY / (BALANCED_STEP_MS + DELAY))
    assert result.persistent == pytest.approx(result.score)
    assert result.rescued is False
    assert result.dual_clock is False
    assert result.scorable_steps == STEPS
    assert result.trimmed_steps == 2
    assert result.steps == tuple(range(STEPS))
    assert set(result.lost_time_ms) == {0, 1, 2, 3}
    assert result.lost_time_ms[2] == (0.0,) * STEPS
    for rank in (0, 1, 3):
        assert result.lost_time_ms[rank] == (DELAY,) * STEPS
    assert result.reference_step_ms == (BALANCED_STEP_MS + DELAY,) * STEPS


@pytest.mark.parametrize(
    "clocks",
    [
        pytest.param(_barrier, id="single_clock"),
        pytest.param(_host_blocks_below_gpu, id="dual_clock"),
    ],
)
def test_healthy_noise_is_none(clocks: Clocks) -> None:
    result = _score(_window(_noise, clocks))

    assert result.status == "none"
    assert result.ranks == ()
    assert result.score is not None
    assert result.score < THRESHOLDS.straggler_score_warn
    assert result.scorable_steps == STEPS


@pytest.mark.parametrize(
    ("ranks", "steps"),
    [
        pytest.param(RANKS, 19, id="fewer_than_20_steps"),
        pytest.param(1, STEPS, id="one_rank"),
    ],
)
def test_too_little_evidence_is_unavailable(ranks: int, steps: int) -> None:
    result = _score(_window(_fixed, _barrier, ranks=ranks, steps=steps))

    assert result.status == "unavailable"
    assert result.ranks == ()
    assert result.score is None
    assert result.persistent is None
    assert result.moving is None
    assert result.trimmed_steps == 0
    assert result.scorable_steps == steps


def test_two_slow_ranks_are_multi_fixed_ordered_by_lead() -> None:
    delays = {1: 20.0, 3: 40.0}
    result = _score(_window(lambda step: delays, _barrier))

    # Rank 3 is the latest (lead 40 ms), rank 1 next (20 ms); the
    # persistent part is the 40 ms both save over the others.
    assert result.status == "multi_fixed"
    assert result.ranks == (3, 1)
    assert result.score == pytest.approx(40.0 / (BALANCED_STEP_MS + 40.0))


def test_rank_changing_every_step_is_changing() -> None:
    result = _score(_window(_rotating, _barrier))

    assert result.status == "changing"
    assert result.ranks == ()
    assert result.rescued is False
    assert result.score == pytest.approx(DELAY / (BALANCED_STEP_MS + DELAY))
    assert result.moving == pytest.approx(result.score)


def test_two_ranks_alternating_is_unclear() -> None:
    result = _score(_window(_rotating_two, _barrier, ranks=2))

    assert result.status == "two_rank_unclear"
    assert result.ranks == ()
    assert result.score == pytest.approx(DELAY / (BALANCED_STEP_MS + DELAY))


@pytest.mark.parametrize(
    ("clocks", "status", "moving"),
    [
        # One clock: the moving part is the next-latest rank's lost time
        # above the latest's, which a pair late together leaves at zero.
        pytest.param(_barrier, "none", 0.0, id="single_clock"),
        # Two clocks: it is the upper-median rank's lost time.
        pytest.param(
            _host_blocks_below_gpu,
            "changing",
            DELAY / (90.0 + DELAY),
            id="dual_clock",
        ),
    ],
)
def test_moving_part_of_ranks_late_in_rotating_pairs(
    clocks: Clocks,
    status: str,
    moving: float,
) -> None:
    result = _score(_window(_rotating_pairs, clocks))

    assert result.status == status
    assert result.ranks == ()
    assert result.rescued is False
    assert result.persistent == 0.0
    assert result.moving == pytest.approx(moving)


def test_one_stalled_step_is_one_off() -> None:
    result = _score(_window(_single_stall, _barrier))

    # Only the untrimmed window carries the stall; its score is the
    # stalled step's gap over the sum of reference Step Times.
    expected = 1500.0 / (99 * BALANCED_STEP_MS + (BALANCED_STEP_MS + 1500.0))
    assert result.status == "one_off"
    assert result.ranks == ()
    assert result.score == pytest.approx(expected)
    assert result.persistent == pytest.approx(expected)


# ---------------------------------------------------------------------------
# Dual clock
# ---------------------------------------------------------------------------


def test_gpu_gap_without_a_host_wait_is_none() -> None:
    """Host-bound loop: ranks 0, 1 and 3 spend 30 ms more in GPU Backward
    than rank 2, but every host spends the same time and never more than
    its GPU, so no host waits for a peer."""

    def clocks(step: int, rank: int, own: float, wait: float):
        extra = 0.0 if rank == 2 else DELAY
        return _phases(), _phases(backward=OWN_BACKWARD + extra)

    window = _window(_fixed, clocks)
    gpu_backward = {
        facts.global_rank: facts.steps[0].gpu.backward_ms
        for facts in window.rank_facts
    }
    assert max(gpu_backward.values()) - min(gpu_backward.values()) == DELAY

    result = _score(window)

    assert result.dual_clock is True
    assert result.status == "none"
    assert result.ranks == ()
    assert result.score == 0.0
    for rank in range(RANKS):
        assert result.lost_time_ms[rank] == (0.0,) * STEPS


def test_host_blocked_below_gpu_backward_still_reads_the_wait() -> None:
    """Host time above GPU time is zero in every phase here, so only the
    host-clock time in H2D and the wait phases shows the waiting."""
    result = _score(_window(_fixed, _host_blocks_below_gpu))

    step_ms = 90.0 + DELAY
    assert result.dual_clock is True
    assert result.status == "fixed"
    assert result.ranks == (2,)
    assert result.score == pytest.approx(DELAY / step_ms)
    assert result.reference_step_ms == (step_ms,) * STEPS
    assert result.lost_time_ms[2] == (0.0,) * STEPS
    assert result.lost_time_ms[0] == (DELAY,) * STEPS


def test_blocked_hosts_leave_the_signal_to_the_gpu_gap() -> None:
    result = _score(_window(_fixed, _hosts_blocked_in_optimizer))

    # Each host spends at least 90 ms beyond its GPU, so the GPU's wait
    # (30 ms on ranks 0, 1 and 3) caps the lost time.
    assert result.status == "fixed"
    assert result.ranks == (2,)
    assert result.score == pytest.approx(DELAY / (160.0 + DELAY))
    assert result.lost_time_ms[1] == (DELAY,) * STEPS


def test_late_rank_host_forward_delay_is_not_cancelled() -> None:
    result = _score(_window(_fixed, _late_in_host_forward))

    # Rank 2's host exceeds its GPU by 30 ms in Forward, but its GPU never
    # waits, so its lost time stays 0.
    assert result.status == "fixed"
    assert result.ranks == (2,)
    assert result.lost_time_ms[2] == (0.0,) * STEPS
    assert result.score == pytest.approx(DELAY / (BALANCED_STEP_MS + DELAY))


@pytest.mark.parametrize(
    "clocks",
    [
        pytest.param(_host_only(_waits_in_forward), id="single_clock"),
        pytest.param(_waits_in_forward, id="dual_clock"),
    ],
)
def test_fsdp_reads_forward_as_a_wait_phase(clocks: Clocks) -> None:
    fsdp = _score(_window(_fixed, clocks, training_strategy="fsdp"))
    ddp = _score(_window(_fixed, clocks, training_strategy="ddp"))

    assert fsdp.status == "fixed"
    assert fsdp.ranks == (2,)
    assert fsdp.score == pytest.approx(DELAY / (BALANCED_STEP_MS + DELAY))
    assert ddp.status == "none"
    assert ddp.ranks == ()


def test_unmeasured_h2d_everywhere_reads_as_zero() -> None:
    window = _window(_fixed, _h2d_unmeasured_on(range(RANKS)))
    assert all(
        step.cpu.h2d_ms is None and step.gpu.h2d_ms is None
        for facts in window.rank_facts
        for step in facts.steps
    )

    result = _score(window)

    assert result.scorable_steps == STEPS
    assert result.status == "fixed"
    assert result.ranks == (2,)
    assert result.score == pytest.approx(DELAY / (85.0 + DELAY))


# ---------------------------------------------------------------------------
# Single-rank rescue on a changing window
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("delays", "rescued"),
    [
        # 73 of the 98 trimmed steps: at least two thirds.
        pytest.param(_close_pair(15), True, id="latest_on_three_quarters"),
        # 58 of 98: rank 2 still carries most of the loss, but is the
        # latest on fewer than two thirds of the loss steps.
        pytest.param(_close_pair(12), False, id="latest_on_three_fifths"),
        # Ranks 1 and 3 are each the latest on half the steps.
        pytest.param(_alternating_halves, False, id="alternating_halves"),
    ],
)
def test_rescue_names_a_rank_latest_on_most_loss_steps(
    delays: Delays,
    rescued: bool,
) -> None:
    result = _score(_window(delays, _host_blocks_below_gpu))

    step_ms = 90.0 + DELAY
    moving = DELAY / step_ms
    assert result.moving == pytest.approx(moving)
    assert result.persistent < THRESHOLDS.straggler_score_warn
    assert result.rescued is rescued
    if not rescued:
        assert result.status == "changing"
        assert result.ranks == ()
        assert result.score == pytest.approx(moving)
        return
    # The trim drops steps 0 and 1 (equal gaps, lowest steps first), on
    # which rank 2 is the latest. Rank 2's own loss on the 98 kept steps:
    # 30 ms when it is the latest (73 steps), 27 ms otherwise (25 steps).
    own = (73 * DELAY + 25 * (DELAY - 3.0)) / (98 * step_ms)
    assert result.status == "fixed"
    assert result.ranks == (2,)
    assert result.score == pytest.approx(min(moving, own))


def _refused_on(
    step_set: str,
    latest_steps: int,
    *,
    delay: float,
    stalled: int,
) -> tuple[float, float]:
    """Score ``_latest_on`` and check that the rescue floor alone keeps
    rank 2 unnamed, on ``step_set`` ("trimmed" or "all") only. Return rank
    2's own loss and the moving part on that step set.

    Each waiting rank loses the latest rank's delay, so a step's moving
    loss is that delay and its reference Step Time is 90 ms plus it. Rank
    2's own loss is the delay on the steps it is the latest, else 0.
    """
    warn = THRESHOLDS.straggler_score_warn
    share = THRESHOLDS.straggler_rescue_moving_share
    stall = 10 * delay
    kept = STEPS - 2
    kept_ms = kept * (90.0 + delay)
    all_ms = kept_ms + 2 * (90.0 + stall)
    own_ms = latest_steps * delay
    moving_ms = kept * delay
    # On its own stalls rank 2 loses the stall; on rank 0's, nothing.
    stall_own_ms = 2 * stall if stalled == 2 else 0.0
    parts = {
        "trimmed": (own_ms / kept_ms, moving_ms / kept_ms),
        "all": (
            (own_ms + stall_own_ms) / all_ms,
            (moving_ms + 2 * stall) / all_ms,
        ),
    }
    # Rank 2 is the latest on at least two thirds of the kept steps, each a
    # loss step with the same moving loss, and clears the floor on the
    # other step set.
    assert latest_steps / kept >= THRESHOLDS.straggler_culprit_stability_min
    assert delay >= THRESHOLDS.straggler_rescue_loss_step_min * (90.0 + delay)
    other = "all" if step_set == "trimmed" else "trimmed"
    other_own, other_moving = parts[other]
    assert other_own >= max(warn, share * other_moving)

    window = _window(
        _latest_on(latest_steps, delay=delay, stalled=stalled),
        _host_blocks_below_gpu,
    )
    result = _score(window)

    moving = parts["trimmed"][1]
    assert result.decided[:2] == (False, False)
    assert result.moving == pytest.approx(moving)
    assert result.status == "changing"
    assert result.ranks == ()
    assert result.rescued is False
    assert result.score == pytest.approx(moving)
    return parts[step_set]


@pytest.mark.parametrize(
    ("step_set", "latest_steps", "stalled"),
    [
        # Latest on 67 of the 98 kept steps: own loss 0.171 there, under
        # 0.7 of the moving part 0.25. Rank 2's own stalls lift it over
        # that share on all steps.
        pytest.param("trimmed", 67, 2, id="trimmed_steps"),
        # Latest on 72 of 98: own loss 0.184, over the share. Rank 0's
        # stalls add moving loss but none of rank 2's, so on all steps its
        # own loss 0.172 falls under 0.7 of the moving part 0.282.
        pytest.param("all", 72, 0, id="all_steps"),
    ],
)
def test_rescue_refuses_an_own_loss_under_the_moving_share(
    step_set: str,
    latest_steps: int,
    stalled: int,
) -> None:
    own, moving = _refused_on(
        step_set, latest_steps, delay=DELAY, stalled=stalled
    )

    # At or above the warn level: only the moving share refuses.
    assert THRESHOLDS.straggler_score_warn <= own
    assert own < THRESHOLDS.straggler_rescue_moving_share * moving


@pytest.mark.parametrize(
    ("step_set", "latest_steps", "stalled"),
    [
        # A 12 ms delay: moving part 12 / 102 = 0.118 on the kept steps.
        # Latest on 76 of 98: own loss 0.091, over 0.7 of the moving part
        # but under the warn level. Rank 2's own stalls lift it over the
        # warn level on all steps.
        pytest.param("trimmed", 76, 2, id="trimmed_steps"),
        # Latest on 85 of 98: own loss 0.102 on the kept steps. Rank 0's
        # stalls lower it to 0.098 on all steps, still over the share.
        pytest.param("all", 85, 0, id="all_steps"),
    ],
)
def test_rescue_refuses_an_own_loss_under_the_warn_level(
    step_set: str,
    latest_steps: int,
    stalled: int,
) -> None:
    own, moving = _refused_on(
        step_set, latest_steps, delay=12.0, stalled=stalled
    )

    # Over the moving share: only the warn level refuses.
    assert THRESHOLDS.straggler_rescue_moving_share * moving <= own
    assert own < THRESHOLDS.straggler_score_warn


def _assert_own_loss_clears_the_floor(own: float, moving: float) -> None:
    """Rank 2's own loss on one step set passes the rescue floor."""
    warn = THRESHOLDS.straggler_score_warn
    share = THRESHOLDS.straggler_rescue_moving_share
    assert own >= max(warn, share * moving)


def _latest_on_lighter_steps(step: int) -> Mapping[int, float]:
    """Seven steps of every ten: rank 2 is the latest, one other rank 3 ms
    behind. The other three: another rank is 80 ms late, rank 2 3 ms
    behind it."""
    others = (0, 1, 3)
    if step % 10 < 7:
        return {2: DELAY, others[step % 3]: DELAY - 3.0}
    return {others[step % 3]: 80.0, 2: 77.0}


def test_rescue_weighs_the_loss_steps_by_their_moving_loss() -> None:
    result = _score(_window(_latest_on_lighter_steps, _host_blocks_below_gpu))

    # The trim drops steps 7 and 8, the earliest 80 ms steps. Every kept
    # step is a loss step. Rank 2 is the latest on 70 of the 98, over two
    # thirds, but those steps carry 70 * 30 of the 70 * 30 + 28 * 80 ms
    # moving loss, under two thirds. Rank 2's own loss is 30 ms on its
    # steps and 80 - 3 ms on the others.
    stability = THRESHOLDS.straggler_culprit_stability_min
    assert 70 / 98 >= stability
    assert 70 * DELAY / (70 * DELAY + 28 * 80.0) < stability
    kept_ms = 70 * (90.0 + DELAY) + 28 * (90.0 + 80.0)
    all_ms = kept_ms + 2 * (90.0 + 80.0)
    moving = (70 * DELAY + 28 * 80.0) / kept_ms
    _assert_own_loss_clears_the_floor(
        (70 * DELAY + 28 * 77.0) / kept_ms, moving
    )
    _assert_own_loss_clears_the_floor(
        (70 * DELAY + 30 * 77.0) / all_ms,
        (70 * DELAY + 30 * 80.0) / all_ms,
    )

    assert result.status == "changing"
    assert result.ranks == ()
    assert result.rescued is False
    assert result.score == pytest.approx(moving)


def _latest_on_light_steps(step: int) -> Mapping[int, float]:
    """Four steps of every ten: rank 2 is 30 ms late, one other rank 3 ms
    behind. Three: another rank is 15 ms late, rank 2 3 ms behind. Three:
    rank 2 alone is 3 ms late."""
    others = (0, 1, 3)
    if step % 10 < 4:
        return {2: DELAY, others[step % 3]: DELAY - 3.0}
    if step % 10 < 7:
        return {others[step % 3]: 15.0, 2: 12.0}
    return {2: 3.0}


def test_rescue_counts_only_steps_over_the_loss_step_floor() -> None:
    result = _score(_window(_latest_on_light_steps, _host_blocks_below_gpu))

    # The trim drops steps 0 and 1, two 30 ms steps. A 3 ms moving loss is
    # under 5% of its 93 ms step, so the 30 light steps are no loss steps:
    # rank 2 is the latest on 38 of 68, under two thirds. Counting them,
    # it would be the latest on 68 of 98, over two thirds. By moving loss
    # it is the latest on 38 * 30 + 30 * 3 of 38 * 30 + 30 * 15 + 30 * 3 ms.
    floor = THRESHOLDS.straggler_rescue_loss_step_min
    stability = THRESHOLDS.straggler_culprit_stability_min
    assert 3.0 < floor * 93.0
    assert 15.0 >= floor * 105.0
    assert 38 / 68 < stability
    assert 68 / 98 >= stability
    assert 1230.0 / 1680.0 >= stability
    kept_ms = 38 * (90.0 + DELAY) + 30 * 105.0 + 30 * 93.0
    all_ms = kept_ms + 2 * (90.0 + DELAY)
    moving = 1680.0 / kept_ms
    _assert_own_loss_clears_the_floor(
        (38 * DELAY + 30 * 12.0 + 30 * 3.0) / kept_ms, moving
    )
    _assert_own_loss_clears_the_floor(
        (40 * DELAY + 30 * 12.0 + 30 * 3.0) / all_ms,
        (40 * DELAY + 30 * 15.0 + 30 * 3.0) / all_ms,
    )

    assert result.status == "changing"
    assert result.ranks == ()
    assert result.rescued is False
    assert result.score == pytest.approx(moving)


def _few_loss_steps(step: int) -> Mapping[int, float]:
    """Steps 0 to 20: 80 ms delays; rank 2 is the latest, one other rank
    3 ms behind, except on steps 4, 7, 10, 13, 16 and 19, where another
    rank is the latest and rank 2 3 ms behind. Steps 21 to 99: rank 2 alone
    is 3 ms late."""
    others = (0, 1, 3)
    if step > 20:
        return {2: 3.0}
    if step >= 2 and (step - 2) % 3 == 2:
        return {others[step % 3]: 80.0, 2: 77.0}
    return {2: 80.0, others[step % 3]: 77.0}


def test_rescue_needs_the_minimum_loss_steps_after_trimming() -> None:
    result = _score(_window(_few_loss_steps, _host_blocks_below_gpu))

    # The trim drops steps 0 and 1. The 19 kept 80 ms steps are the only
    # loss steps, one short of the minimum, though rank 2 is the latest on
    # 13 of them and the 79 light steps keep 98 steps with a moving loss.
    # By moving loss it is the latest on 13 * 80 + 79 * 3 of
    # 19 * 80 + 79 * 3 ms.
    stability = THRESHOLDS.straggler_culprit_stability_min
    assert 19 < THRESHOLDS.straggler_min_scorable_steps
    assert 13 / 19 >= stability
    assert (13 * 80.0 + 79 * 3.0) / (19 * 80.0 + 79 * 3.0) >= stability
    assert 3.0 < THRESHOLDS.straggler_rescue_loss_step_min * 93.0
    kept_ms = 19 * (90.0 + 80.0) + 79 * 93.0
    all_ms = kept_ms + 2 * (90.0 + 80.0)
    moving = (19 * 80.0 + 79 * 3.0) / kept_ms
    _assert_own_loss_clears_the_floor(
        (13 * 80.0 + 6 * 77.0 + 79 * 3.0) / kept_ms, moving
    )
    _assert_own_loss_clears_the_floor(
        (15 * 80.0 + 6 * 77.0 + 79 * 3.0) / all_ms,
        (21 * 80.0 + 79 * 3.0) / all_ms,
    )

    assert result.status == "changing"
    assert result.ranks == ()
    assert result.rescued is False
    assert result.score == pytest.approx(moving)


# ---------------------------------------------------------------------------
# Missing values, thresholds, determinism
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("clocks", "field", "clock"),
    [
        pytest.param(_barrier, "backward_ms", "cpu", id="single_backward"),
        pytest.param(
            _host_blocks_below_gpu, "backward_ms", "gpu", id="gpu_backward"
        ),
        pytest.param(
            _host_blocks_below_gpu, "residual_ms", "cpu", id="host_residual"
        ),
        pytest.param(
            _host_blocks_below_gpu, "step_time_ms", "cpu", id="host_step_time"
        ),
    ],
)
def test_step_with_a_missing_value_is_skipped(
    clocks: Clocks,
    field: str,
    clock: str,
) -> None:
    missing = (10, 11, 12)
    window = _without(
        _window(_fixed, clocks),
        rank=0,
        steps=missing,
        field=field,
        clock=clock,
    )

    result = _score(window)

    assert result.scorable_steps == STEPS - len(missing)
    assert set(result.steps) == set(range(STEPS)) - set(missing)
    assert all(
        len(values) == len(result.steps)
        for values in result.lost_time_ms.values()
    )
    assert len(result.reference_step_ms) == len(result.steps)
    assert result.status == "fixed"
    assert result.ranks == (2,)
    assert result.lost_time_ms[0] == (DELAY,) * len(result.steps)


def test_thresholds_drive_the_decision() -> None:
    window = _window(_fixed, _barrier)
    score = DELAY / (BALANCED_STEP_MS + DELAY)

    fewer = replace(THRESHOLDS, straggler_min_scorable_steps=STEPS + 1)
    assert _score(window, fewer).status == "unavailable"
    higher = replace(THRESHOLDS, straggler_score_warn=score + 0.01)
    assert _score(window, higher).status == "none"


def test_rule_constants_are_threshold_defaults() -> None:
    assert THRESHOLDS.straggler_score_warn == 0.10
    assert THRESHOLDS.straggler_culprit_stability_min == 2.0 / 3.0
    assert THRESHOLDS.straggler_min_scorable_steps == 20
    assert THRESHOLDS.straggler_trim_fraction == 0.02
    assert THRESHOLDS.straggler_trim_min_steps == 2
    assert THRESHOLDS.straggler_candidate_lead_min == 0.05
    assert THRESHOLDS.straggler_prune_keep == 0.9
    assert THRESHOLDS.straggler_persistent_share_min == 0.5
    assert THRESHOLDS.straggler_rescue_moving_share == 0.70
    assert THRESHOLDS.straggler_rescue_loss_step_min == 0.05


def test_ties_resolve_to_the_lower_rank_whatever_the_input_order() -> None:
    window = _window(lambda step: {1: DELAY, 3: DELAY}, _barrier)
    reordered = replace(
        window,
        rank_facts=tuple(reversed(window.rank_facts)),
        straggler_ranks=tuple(reversed(window.straggler_ranks)),
    )

    result = _score(window)

    assert result.status == "multi_fixed"
    assert result.ranks == (1, 3)
    assert _score(window) == result
    assert _score(reordered) == result


# ---------------------------------------------------------------------------
# Inputs with missing clocks or phases
# ---------------------------------------------------------------------------


def test_gpu_window_without_host_clock_scores_on_one_clock() -> None:
    built = _window(_fixed, _host_blocks_below_gpu)
    window = replace(
        built,
        rank_facts=tuple(
            replace(
                facts,
                steps=tuple(replace(step, cpu=None) for step in facts.steps),
            )
            for facts in built.rank_facts
        ),
    )
    assert window.clock == "gpu"

    result = _score(window)

    # One clock: GPU Backward above the smallest, over the GPU Step Time of
    # the upper-median rank (35 + 105 ms on rank 2, 5 + 135 ms elsewhere).
    assert result.dual_clock is False
    assert result.status == "fixed"
    assert result.ranks == (2,)
    assert result.scorable_steps == STEPS
    assert result.score == pytest.approx(DELAY / 140.0)


@pytest.mark.parametrize(
    ("missing_ranks", "status", "scorable"),
    [
        # A rank without H2D on a clock where others measured it has no
        # comparable host wait, so its steps are not scorable.
        pytest.param({1}, "unavailable", 0, id="one_rank"),
        # A clock that measured H2D on no rank reads it as 0 everywhere.
        pytest.param({0, 1, 2, 3}, "fixed", STEPS, id="every_rank"),
    ],
)
def test_h2d_missing_on_some_ranks_is_not_read_as_zero(
    missing_ranks: set[int],
    status: str,
    scorable: int,
) -> None:
    window = _window(_fixed, _h2d_unmeasured_on(missing_ranks))
    assert all(
        step.cpu.h2d_ms is None and step.gpu.h2d_ms is None
        for step in window.rank(1).steps
    )

    result = _score(window)

    assert result.scorable_steps == scorable
    assert result.status == status


def test_gpu_window_without_optimizer_timing_still_scores() -> None:
    def row(input_wait: float, backward: float) -> dict[str, float]:
        traced = H2D + FORWARD + backward
        return {
            "input_wait": input_wait,
            "h2d": H2D,
            "forward": FORWARD,
            "backward": backward,
            "residual_proxy": 0.0,
            "traced_step_time": traced,
            "step_time": input_wait + traced,
        }

    per_rank = {
        rank: (
            row(INPUT_WAIT + DELAY, OWN_BACKWARD)
            if rank == 2
            else row(INPUT_WAIT, OWN_BACKWARD + DELAY)
        )
        for rank in range(RANKS)
    }
    window = window_from_rank_averages(per_rank, clock="gpu", steps_used=STEPS)
    assert window.rank(0).steps[0].gpu.optimizer_step_ms is None

    result = _score(window)

    assert result.dual_clock is True
    assert result.scorable_steps == STEPS
    assert result.status == "fixed"
    assert result.ranks == (2,)
    assert result.score == pytest.approx(DELAY / (115.0))


# ---------------------------------------------------------------------------
# Pruning keeps a finding at the warn level
# ---------------------------------------------------------------------------


def _eight_rank_sets(step: int) -> Mapping[int, float]:
    """Ranks 1 and 3 late together on 36 steps; rank 2 late with one of
    ranks 0, 4, 5 and 6 (15 steps each) on 60 steps, alone on 4."""
    if step < 36:
        return {1: 33.0, 3: 33.0}
    if step < 96:
        return {2: 22.0, (0, 4, 5, 6)[(step - 36) // 15]: 22.0}
    return {2: 22.0}


def test_pruning_stops_before_the_set_drops_below_warn() -> None:
    result = _score(_window(_eight_rank_sets, _barrier, ranks=8))

    # The trim drops two of the 33 ms steps. Ranks 2, 1 and 3 lead; the set
    # saves 33 ms on the 34 kept steps of ranks 1 and 3 and 22 ms on the 4
    # steps rank 2 is late alone, over 34 * 128 + 64 * 117 ms. Dropping
    # rank 2 would keep 90% of that but fall below the warn level.
    expected = (34 * 33.0 + 4 * 22.0) / (34 * 128.0 + 64 * 117.0)
    assert expected >= THRESHOLDS.straggler_score_warn
    assert (34 * 33.0) / (34 * 128.0 + 64 * 117.0) < (
        THRESHOLDS.straggler_score_warn
    )
    assert result.status == "multi_fixed"
    assert result.ranks == (2, 1, 3)
    assert result.score == pytest.approx(expected)


def _late_only_with_a_peer(step: int) -> Mapping[int, float]:
    """Rank 2 is late alone on three steps of every five. On the other two,
    rank 1 is 40 ms late together with rank 0, then with rank 3."""
    if step % 5 < 3:
        return {2: DELAY}
    return {1: 40.0, (0, 3)[step % 5 - 3]: 40.0}


def test_pruning_drops_a_candidate_that_saves_nothing_more() -> None:
    result = _score(_window(_late_only_with_a_peer, _barrier))

    # The trim drops steps 3 and 4, the earliest 40 ms steps. Rank 1 leads
    # the upper-median rank enough to be a candidate, but a peer is always
    # as late as it, so the set {2, 1} saves only what rank 2 saves alone:
    # 30 ms on its 60 steps, over 60 * 125 + 38 * 135 ms.
    kept = [i for i, used in enumerate(result.decided) if used]
    lost = {
        rank: sum(result.lost_time_ms[rank][i] for i in kept)
        for rank in range(RANKS)
    }
    step_ms = sum(result.reference_step_ms[i] for i in kept)
    upper_median = sorted(lost.values())[RANKS // 2]
    assert (upper_median - lost[1]) / step_ms >= (
        THRESHOLDS.straggler_candidate_lead_min
    )
    expected = (60 * DELAY) / (
        60 * (BALANCED_STEP_MS + DELAY) + 38 * (BALANCED_STEP_MS + 40.0)
    )
    assert result.status == "fixed"
    assert result.ranks == (2,)
    assert result.score == pytest.approx(expected)


# ---------------------------------------------------------------------------
# Steps the status was decided on
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("delays", "steps", "status", "left_out"),
    [
        # Equal gaps: the trim leaves out the two earliest steps.
        pytest.param(_fixed, STEPS, "fixed", {0, 1}, id="trimmed"),
        # A one-off is decided on the untrimmed window.
        pytest.param(_single_stall, STEPS, "one_off", set(), id="one_off"),
    ],
)
def test_decided_marks_the_steps_the_status_used(
    delays: Delays,
    steps: int,
    status: str,
    left_out: set[int],
) -> None:
    result = _score(_window(delays, _barrier, steps=steps))

    assert result.status == status
    assert len(result.decided) == len(result.steps)
    assert {
        step for step, kept in zip(result.steps, result.decided) if not kept
    } == left_out


def test_unavailable_window_decides_on_no_step() -> None:
    result = _score(_window(_fixed, _barrier, steps=19))

    assert result.status == "unavailable"
    assert result.decided == ()
