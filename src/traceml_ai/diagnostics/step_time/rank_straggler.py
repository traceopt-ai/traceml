"""Lost-time score for ranks that hold the others back.

A late rank makes its peers wait at the next synchronization. Per step,
each rank's lost time is that wait: about the delay on a waiting rank,
little on the late one. On one clock it is the rank's Backward (plus
Forward for FSDP) above the smallest rank's. With both clocks it is the
larger host view of the wait (host time beyond GPU time per phase, or host
time in H2D and the wait phases above the smallest rank's), capped by the
GPU's (GPU time in the wait phases above the smallest rank's). A
persistent part names a fixed rank or set, a moving part reports a
changing straggler, a finding only before trimming the largest-gap steps
is a one-off, and a changing window still names a rank that is the latest
on most loss steps.

Known limits: a slowdown inside GPU Backward before the collective, a
clock-capped GPU, a loop that synchronizes outside the traced step, and
collectives inside Forward on DDP (SyncBatchNorm) hide or misplace the
wait. With both clocks, a late rank's own delay inside host H2D, Backward,
optimizer or residual time cancels against its peers' wait when no host
runs behind its GPU, so the window reads no loss. A loss split into
persistent and moving parts, each under the warn level, is not reported.
"changing" also covers uneven per-step work.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field, replace
from typing import Iterable, Literal, Mapping, Optional, Sequence

from traceml_ai.step_time.model import (
    StepTimeStepFacts,
    StepTimeValues,
    StepTimeWindow,
)
from traceml_ai.utils.training_strategy import normalize_training_strategy

from .policy import DiagnosisThresholds

RankStragglerStatus = Literal[
    "fixed",
    "multi_fixed",
    "changing",
    "two_rank_unclear",
    "one_off",
    "none",
    "unavailable",
]
"""Outcome of one window's lost-time rank-straggler score."""

# Outcomes of one step set that count as a straggler finding.
_FINDINGS = frozenset(("fixed", "multi_fixed", "changing"))
_NAMED = frozenset(("fixed", "multi_fixed"))

# Per step: lost time and Step Time per rank, None where unmeasured.
_Row = tuple[list[Optional[float]], list[Optional[float]]]


@dataclass(frozen=True, slots=True)
class RankStragglerScore:
    """One window's rank-straggler outcome and the per-step data behind it.

    ``ranks`` holds the named ranks, largest lead first and ties to the
    lower rank; it is empty unless ``status`` is fixed or multi_fixed.
    ``persistent`` and ``moving`` are the window's persistent and moving
    parts on the step set the status was decided on. ``score`` is the
    persistent part when ranks are named (when ``rescued``, the named
    rank's own loss capped by the moving part), the moving part for
    changing and two_rank_unclear, the untrimmed window's score for
    one_off, and the larger part for none. ``steps`` lists the
    scorable steps; ``lost_time_ms`` maps each cohort rank to its lost
    time on those steps and ``reference_step_ms`` holds each step's
    reference Step Time. ``decided`` marks, per scorable step, whether the
    status was decided on it: every step for one_off, the steps left after
    trimming otherwise, and none when unavailable. ``None`` means not
    measured or not applicable, never zero.
    """

    status: RankStragglerStatus
    ranks: tuple[int, ...] = ()
    score: Optional[float] = None
    rescued: bool = False
    dual_clock: bool = False
    scorable_steps: int = 0
    trimmed_steps: int = 0
    persistent: Optional[float] = None
    moving: Optional[float] = None
    steps: tuple[int, ...] = ()
    lost_time_ms: Mapping[int, tuple[float, ...]] = field(default_factory=dict)
    reference_step_ms: tuple[float, ...] = ()
    decided: tuple[bool, ...] = ()


@dataclass(frozen=True)
class _Steps:
    """Scorable steps of one window; rank columns in ascending rank order.

    Per step: ``order`` sorts the columns by lost time, ties to the lower
    rank, so ``order[0]`` is the latest rank. ``reference`` is the Step
    Time of the upper-median column, ``trim_gap`` the upper-median lost
    time above the latest rank's, and ``moving_gap`` the step's moving
    loss: the next-latest rank's lost time above the latest's on a single
    clock, the upper-median lost time on two clocks.
    """

    ranks: tuple[int, ...]
    steps: tuple[int, ...]
    dual_clock: bool
    lost: tuple[tuple[float, ...], ...]
    step_ms: tuple[tuple[float, ...], ...]
    order: tuple[tuple[int, ...], ...]
    reference: tuple[float, ...]
    trim_gap: tuple[float, ...]
    moving_gap: tuple[float, ...]


@dataclass(frozen=True)
class _Decision:
    """Status of one step set, with its parts and named columns."""

    status: RankStragglerStatus
    score: float
    persistent: float
    moving: Optional[float]
    named: tuple[int, ...]


def score_rank_straggler(
    window: StepTimeWindow,
    thresholds: DiagnosisThresholds,
) -> RankStragglerScore:
    """Score how much one window's ranks lose waiting for a late rank.

    The cohort is ``window.straggler_ranks``. A GPU-clock window whose steps
    carry the host clock is read on both clocks; any other window is read
    on its selected values. Fewer scorable steps than
    ``thresholds.straggler_min_scorable_steps``, or fewer than two ranks, is
    unavailable.
    """
    view = _scorable_steps(window)
    count = len(view.steps)
    unavailable = RankStragglerScore(
        status="unavailable",
        dual_clock=view.dual_clock,
        scorable_steps=count,
        steps=view.steps,
        lost_time_ms={
            rank: tuple(row[j] for row in view.lost)
            for j, rank in enumerate(view.ranks)
        },
        reference_step_ms=view.reference,
    )
    trimmed = max(
        thresholds.straggler_trim_min_steps,
        math.ceil(thresholds.straggler_trim_fraction * count),
    )
    if (
        count < thresholds.straggler_min_scorable_steps
        or count <= trimmed
        or len(view.ranks) < 2
    ):
        return unavailable

    # Largest gaps first; equal gaps drop the earlier step.
    by_gap = sorted(range(count), key=lambda i: -view.trim_gap[i])
    dropped = set(by_gap[:trimmed])
    full_keep = list(range(count))
    trim_keep = [i for i in full_keep if i not in dropped]
    full = _decide(view, full_keep, thresholds)
    trim = _decide(view, trim_keep, thresholds)

    if trim.status in _FINDINGS:
        decided, status = trim, trim.status
    elif full.status in _FINDINGS:
        decided, status = full, "one_off"
    else:
        decided, status = trim, trim.status
    result = replace(
        unavailable,
        status=status,
        ranks=(
            tuple(view.ranks[j] for j in decided.named)
            if status in _NAMED
            else ()
        ),
        score=decided.score,
        trimmed_steps=trimmed,
        persistent=decided.persistent,
        moving=decided.moving,
        decided=tuple(
            status == "one_off" or i not in dropped for i in range(count)
        ),
    )
    if status != "changing":
        return result
    rescued = _rescue(
        view,
        full_keep,
        trim_keep,
        full_moving=full.moving or 0.0,
        trim_moving=trim.moving or 0.0,
        thresholds=thresholds,
    )
    if rescued is None:
        return result
    column, score = rescued
    return replace(
        result,
        status="fixed",
        ranks=(view.ranks[column],),
        score=score,
        rescued=True,
    )


# ---------------------------------------------------------------------------
# Lost time per clock
# ---------------------------------------------------------------------------


def _scorable_steps(window: StepTimeWindow) -> _Steps:
    """Lost time and Step Time on every step the cohort can score.

    The cohort is the window's straggler ranks and the steps they all
    carry. A step is scorable when every rank has a lost time and a
    positive Step Time; a missing value makes the step unscorable.
    """
    cohort = [
        facts
        for rank in sorted({int(rank) for rank in window.straggler_ranks})
        if (facts := window.rank(rank)) is not None
    ]
    ranks = tuple(facts.global_rank for facts in cohort)
    by_rank = [{step.step: step for step in facts.steps} for facts in cohort]
    common = set(by_rank[0]).intersection(*by_rank[1:]) if by_rank else set()
    grid = [[steps[step] for steps in by_rank] for step in sorted(common)]
    fsdp = normalize_training_strategy(window.training_strategy) == "fsdp"
    # A GPU window without the host clock on any step is read on one clock.
    dual_clock = window.clock == "gpu" and any(
        facts.cpu is not None for row in grid for facts in row
    )
    if dual_clock:
        rows = _dual_clock_rows(grid, fsdp=fsdp)
    else:
        rows = _single_clock_rows(grid, fsdp=fsdp)

    steps, lost, step_ms = [], [], []
    for facts_row, (lost_row, step_row) in zip(grid, rows):
        if any(value is None for value in lost_row):
            continue
        if any(value is None or value <= 0.0 for value in step_row):
            continue
        steps.append(facts_row[0].step)
        lost.append(tuple(lost_row))
        step_ms.append(tuple(step_row))
    middle = len(ranks) // 2
    order = [
        tuple(sorted(range(len(row)), key=lambda j, row=row: (row[j], j)))
        for row in lost
    ]
    return _Steps(
        ranks=ranks,
        steps=tuple(steps),
        dual_clock=dual_clock,
        lost=tuple(lost),
        step_ms=tuple(step_ms),
        order=tuple(order),
        reference=tuple(row[o[middle]] for row, o in zip(step_ms, order)),
        trim_gap=tuple(
            row[o[middle]] - row[o[0]] for row, o in zip(lost, order)
        ),
        moving_gap=tuple(
            (
                row[o[middle]]
                if dual_clock
                else (row[o[1]] - row[o[0]] if len(row) > 1 else 0.0)
            )
            for row, o in zip(lost, order)
        ),
    )


def _single_clock_rows(
    grid: Sequence[Sequence[StepTimeStepFacts]],
    *,
    fsdp: bool,
) -> list[_Row]:
    """Visible time above the step's smallest, and each rank's Step Time."""
    return [
        (
            _above_smallest(
                [_visible(facts.values, fsdp=fsdp) for facts in facts_row]
            ),
            [_finite(facts.values.step_time_ms) for facts in facts_row],
        )
        for facts_row in grid
    ]


def _visible(values: StepTimeValues, *, fsdp: bool) -> Optional[float]:
    """Backward, plus Forward for FSDP."""
    backward = _finite(values.backward_ms)
    if not fsdp or backward is None:
        return backward
    forward = _finite(values.forward_ms)
    return None if forward is None else forward + backward


def _dual_clock_rows(
    grid: Sequence[Sequence[StepTimeStepFacts]],
    *,
    fsdp: bool,
) -> list[_Row]:
    """Lost time from both clocks, and the step's median host Step Time.

    Per rank, the host terms are the host time beyond GPU time summed over
    the phases both clocks measured (H2D, Forward, Backward, optimizer and
    residual), and the host time in H2D and the wait phases above the
    step's smallest. The larger of the two is capped by the GPU time in the
    wait phases above the step's smallest. The wait phases are Backward and
    residual, plus Forward for FSDP, and must be measured. A clock that
    measured H2D on no rank and step reads it as 0; on a clock that
    measured it, a rank and step without it is not scorable.
    """
    host_h2d = _measures_h2d(facts.cpu for row in grid for facts in row)
    device_h2d = _measures_h2d(facts.gpu for row in grid for facts in row)
    rows: list[_Row] = []
    for facts_row in grid:
        excess, host_wait, device_wait, step_ms = [], [], [], []
        for facts in facts_row:
            host, device = facts.cpu, facts.gpu
            excess.append(
                _host_excess(
                    host, device, host_h2d=host_h2d, device_h2d=device_h2d
                )
            )
            host_wait.append(_host_wait(host, fsdp=fsdp, h2d=host_h2d))
            device_wait.append(_device_wait(device, fsdp=fsdp))
            step_ms.append(
                None if host is None else _finite(host.step_time_ms)
            )
        lost = [
            (
                None
                if hb is None or hg is None or dg is None
                else min(max(hb, hg), dg)
            )
            for hb, hg, dg in zip(
                excess,
                _above_smallest(host_wait),
                _above_smallest(device_wait),
            )
        ]
        reference = (
            statistics.median(step_ms)
            if all(value is not None and value > 0.0 for value in step_ms)
            else None
        )
        rows.append((lost, [reference] * len(facts_row)))
    return rows


def _measures_h2d(clock: Iterable[Optional[StepTimeValues]]) -> bool:
    """Whether any rank and step measured H2D on this clock."""
    return any(
        values is not None and _finite(values.h2d_ms) is not None
        for values in clock
    )


def _h2d(values: StepTimeValues, *, measured: bool) -> Optional[float]:
    """H2D on one clock: 0 when the clock never measured it."""
    return _finite(values.h2d_ms) if measured else 0.0


# Phases besides H2D compared between the host and GPU clocks.
_PHASE_FIELDS = (
    "forward_ms",
    "backward_ms",
    "optimizer_step_ms",
    "residual_ms",
)


def _host_excess(
    host: Optional[StepTimeValues],
    device: Optional[StepTimeValues],
    *,
    host_h2d: bool,
    device_h2d: bool,
) -> Optional[float]:
    """Host time beyond GPU time: H2D, then every other phase both clocks
    measured; a phase one clock did not measure adds nothing."""
    if host is None or device is None:
        return None
    pairs = [
        (_h2d(host, measured=host_h2d), _h2d(device, measured=device_h2d))
    ]
    if pairs[0][0] is None or pairs[0][1] is None:
        return None
    pairs.extend(
        (_finite(getattr(host, name)), _finite(getattr(device, name)))
        for name in _PHASE_FIELDS
    )
    return sum(
        max(0.0, a - b) for a, b in pairs if a is not None and b is not None
    )


def _host_wait(
    values: Optional[StepTimeValues],
    *,
    fsdp: bool,
    h2d: bool,
) -> Optional[float]:
    """Host time in H2D and the wait phases."""
    if values is None:
        return None
    transfer = _h2d(values, measured=h2d)
    backward = _finite(values.backward_ms)
    residual = _finite(values.residual_ms)
    if fsdp:
        forward = _finite(values.forward_ms)
        return _total((transfer, forward, backward, residual))
    return _total((transfer, backward, residual))


def _device_wait(
    values: Optional[StepTimeValues],
    *,
    fsdp: bool,
) -> Optional[float]:
    """GPU time in the wait phases."""
    if values is None:
        return None
    backward = _finite(values.backward_ms)
    residual = _finite(values.residual_ms)
    if fsdp:
        return _total((backward, residual, _finite(values.forward_ms)))
    return _total((backward, residual))


def _total(parts: Sequence[Optional[float]]) -> Optional[float]:
    return None if any(part is None for part in parts) else sum(parts)


def _above_smallest(
    values: Sequence[Optional[float]],
) -> list[Optional[float]]:
    """Each value minus the smallest; all None when any value is None."""
    if any(value is None for value in values):
        return [None] * len(values)
    smallest = min(values)
    return [value - smallest for value in values]


def _finite(value: Optional[float]) -> Optional[float]:
    """A measured finite value as float; None otherwise."""
    if value is None:
        return None
    out = float(value)
    return out if math.isfinite(out) else None


# ---------------------------------------------------------------------------
# Window decision
# ---------------------------------------------------------------------------


def _decide(
    view: _Steps,
    keep: Sequence[int],
    thresholds: DiagnosisThresholds,
) -> _Decision:
    """Persistent and moving parts of one step set, and its status.

    The persistent part is what removing a candidate set would save: per
    step, the smallest lost time outside the set above the smallest inside
    it, summed and divided by the summed reference Step Time. Candidates
    lead the upper-median rank on window averages by at least the
    candidate lead, at most half the ranks; members are pruned while the
    set keeps its share of the starting persistent part and stays at or
    above the warn level. The moving part is the summed moving loss over
    the same reference.
    """
    n = len(view.ranks)
    warn = thresholds.straggler_score_warn
    reference = moving_loss = 0.0
    for i in keep:
        reference += view.reference[i]
        moving_loss += view.moving_gap[i]
    moving = moving_loss / reference if reference else None
    leads = _leads(view, keep)

    def saving(members: Sequence[int]) -> float:
        if not members or len(members) >= n or not reference:
            return 0.0
        outside = [j for j in range(n) if j not in members]
        total = 0.0
        for i in keep:
            row = view.lost[i]
            total += max(
                0.0,
                min(row[j] for j in outside) - min(row[j] for j in members),
            )
        return total / reference

    lead_min = thresholds.straggler_candidate_lead_min
    members = sorted(
        (j for j in range(n) if leads[j] >= lead_min),
        key=lambda j: (-leads[j], j),
    )[: n // 2]
    start = saving(members)
    if start >= warn:
        while members:
            # The member whose removal keeps the most; ties to the smaller
            # lead, then the higher rank.
            kept, member = min(
                ((saving([x for x in members if x != j]), j) for j in members),
                key=lambda option: (-option[0], leads[option[1]], -option[1]),
            )
            # Never prune a set below its share or below the warn level.
            if kept < thresholds.straggler_prune_keep * start or kept < warn:
                break
            members = [x for x in members if x != member]
    persistent = saving(members)

    loss = max(persistent, moving if moving is not None else persistent)
    if (
        members
        and persistent >= warn
        and persistent >= thresholds.straggler_persistent_share_min * loss
    ):
        return _Decision(
            status="fixed" if len(members) == 1 else "multi_fixed",
            score=persistent,
            persistent=persistent,
            moving=moving,
            named=tuple(sorted(members, key=lambda j: (-leads[j], j))),
        )
    if moving is not None and moving >= warn:
        return _Decision(
            status="changing" if n >= 3 else "two_rank_unclear",
            score=moving,
            persistent=persistent,
            moving=moving,
            named=(),
        )
    return _Decision(
        status="none",
        score=loss,
        persistent=persistent,
        moving=moving,
        named=(),
    )


def _leads(view: _Steps, keep: Sequence[int]) -> list[float]:
    """Each rank's average lost time below the upper-median rank's, as a
    share of that rank's average Step Time."""
    n = len(view.ranks)
    lost = [statistics.fmean(view.lost[i][j] for i in keep) for j in range(n)]
    step = [
        statistics.fmean(view.step_ms[i][j] for i in keep) for j in range(n)
    ]
    middle = sorted(range(n), key=lambda j: (lost[j], j))[n // 2]
    if not step[middle]:
        return [0.0] * n
    return [(lost[middle] - lost[j]) / step[middle] for j in range(n)]


# ---------------------------------------------------------------------------
# Naming one rank on a changing window
# ---------------------------------------------------------------------------


def _rescue(
    view: _Steps,
    full_keep: Sequence[int],
    trim_keep: Sequence[int],
    *,
    full_moving: float,
    trim_moving: float,
    thresholds: DiagnosisThresholds,
) -> Optional[tuple[int, float]]:
    """The one column to name on a changing window, and its score.

    The candidate is the rank with the largest own loss on the trimmed
    steps: per step, the median lost time of the other ranks above its
    own. It is named when its own loss reaches the warn level and the
    rescue share of the moving part on both step sets, and it is the
    latest rank on at least the culprit stability share of the trimmed
    steps twice over: counted over the loss steps (moving loss of at least
    the loss-step share of the reference Step Time), and weighted by
    moving loss over every trimmed step with a moving loss above 0. Both
    sets need at least ``straggler_min_scorable_steps`` steps, so a window
    needs that many loss steps after trimming to name a rank this way.
    """
    n = len(view.ranks)
    own = [_own_loss(view, trim_keep, j) for j in range(n)]
    best = max(range(n), key=lambda j: (own[j], -j))
    warn = thresholds.straggler_score_warn
    share = thresholds.straggler_rescue_moving_share
    if own[best] < max(warn, share * trim_moving):
        return None
    if _own_loss(view, full_keep, best) < max(warn, share * full_moving):
        return None

    floor = thresholds.straggler_rescue_loss_step_min
    hits = loss_steps = positive = 0
    weight = weight_hit = 0.0
    for i in trim_keep:
        gap = view.moving_gap[i]
        latest = view.order[i][0] == best
        if gap > 0.0:
            positive += 1
            weight += gap
            weight_hit += gap if latest else 0.0
        if view.reference[i] and gap >= floor * view.reference[i]:
            loss_steps += 1
            hits += latest
    least = thresholds.straggler_min_scorable_steps
    stability = thresholds.straggler_culprit_stability_min
    if not loss_steps or loss_steps < least:
        return None
    if not weight or positive < least:
        return None
    if hits / loss_steps < stability or weight_hit / weight < stability:
        return None
    return best, min(trim_moving, own[best])


def _own_loss(view: _Steps, keep: Sequence[int], column: int) -> float:
    rest = [j for j in range(len(view.ranks)) if j != column]
    own = reference = 0.0
    for i in keep:
        row = view.lost[i]
        reference += view.reference[i]
        own += max(0.0, statistics.median(row[j] for j in rest) - row[column])
    return own / reference if reference else 0.0


__all__ = [
    "RankStragglerScore",
    "RankStragglerStatus",
    "score_rank_straggler",
]
