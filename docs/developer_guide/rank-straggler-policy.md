# Rank Straggler Policy

This page documents how TraceML decides that a distributed job has rank skew,
which rank it names, if any, and how confident it is. It is the developer
reference behind the Step Time rank-straggler diagnoses. For the user-facing
walkthrough of a slow rank, see
[Diagnosing a slow rank in DDP](../guides/ddp-slow-training-rank-straggler.md).
For the shared timing definitions, see the
[Step Time glossary](../user_guide/reading-output.md#step-time-glossary).

The implementation lives in `src/traceml_ai/diagnostics/` (rule evaluation and
culprit/victim context) and `src/traceml_ai/reporting/primary_diagnosis.py`
(evidence assembly). The canonical policy summary is
`src/traceml_ai/diagnostics/DIAGNOSIS.md` (Step Time section); this page expands
on it.

## Diagnosis kinds

Rank-straggler diagnoses describe skew *across ranks* in a single analyzed
window, as opposed to the single-rank bottleneck kinds (`INPUT_BOUND`,
`COMPUTE_BOUND`, `RESIDUAL_HEAVY`).

| Kind | Meaning |
|---|---|
| `STRAGGLER` | Visible rank skew exists, but no single measured component explains enough of the visible wait to name a cause. |
| `INPUT_STRAGGLER` | On each step, the slow rank has materially higher selected-clock input wait than the reference rank. |
| `COMPUTE_STRAGGLER` | DDP / default strategy only: on each step, the slow rank has materially higher forward time than the reference rank. |
| `H2D_STRAGGLER` | On each step, the slow rank has materially higher host-to-device transfer time than the reference rank. |

## Selected clock and eligibility

Step Time diagnosis analyzes one *selected clock* for the window. It uses GPU
event timing when every rank and step has complete GPU timing for Traced Step
Time and the traced phases present in the window. Input Wait is also required
when any row measures it; if no row measures it, Input Wait remains unavailable
without forcing CPU fallback. Otherwise it falls back to explicit `cpu_ms`
timing. All rank-straggler comparisons below are in that selected clock.

TraceML first picks one visible synchronization phase per rank:

```text
visible_r = backward_r              # DDP / default
visible_r = forward_r + backward_r  # FSDP
```

Only ranks with a measured visible-phase anchor, measured Traced Step Time,
and measured Input Wait are eligible:

```text
DDP / default: input_wait measured and backward_r > 0 and step_time_r > 0
FSDP:          input_wait measured and forward_r > 0 and backward_r > 0
               and step_time_r > 0
```

If fewer than two ranks are eligible, TraceML does not report a rank straggler.
Missing instrumentation makes the rule abstain rather than treat a zero as a
fast rank; when that abstention leaves the whole window without any finding,
Step Time reports `INCOMPLETE_DATA` with the missing signal names instead of
`BALANCED`. Component values of `input_wait == 0` and `h2d == 0` are still
valid measurements and are kept: a metric measured somewhere in the window is
never confused with one that was never measured at all.

## Per-step rank pairs

TraceML pairs ranks on every aligned step, with one rule:

- The **slow rank** of a step is the rank with the minimum visible value on
  that step. It most likely arrived late at the synchronization phase and
  therefore waited least in it.
- The **reference rank** of a step is the upper actual median rank by visible
  value on that step. Using the upper median rather than the maximum keeps the
  reference representative of the group instead of a single outlier.

A step is scorable when every eligible rank measured its visible value on that
step and the step's reference rank has a positive Step Time. Other steps are
skipped; a missing value is never read as a measured zero. If any eligible
rank has no per-step timings, or no step is scorable, TraceML reports no rank
straggler and does not fall back to window averages.

The diagnosis `reference_rank` is separate from these per-step pairs. It stays
the upper actual median rank by window-average visible value, and it is
reported whether or not a rank-straggler finding fires.

## Straggler score

The score sums the per-step visible gaps and divides by the summed Step Time
of each step's reference rank:

```text
gap_i            = visible_reference_i - visible_slow_i
reference_time_i = step_time_reference_i
score            = sum(gap_i) / sum(reference_time_i)   # scorable steps
```

Pairing before averaging keeps a gap that moves between ranks. Averaging each
rank first lets such gaps cancel: when every rank is the slow rank on a
quarter of the steps, every rank has the same average and the average gap is
zero.

If `score < 0.10`, TraceML does not report a rank straggler. At 10% it emits a
warning; at 20% it emits critical severity when the confidence gates below
permit it. The gap below 10% is treated as normal run-to-run variation rather
than a real straggler.

The finding's `visible_cost_ms` and `step_time_ms` evidence are the mean gap
and the mean reference Step Time over the scorable steps, so
`visible_cost_ms / step_time_ms` equals the score.

## Naming a rank

Each scorable step adds its gap to its slow rank. A rank's gap share is its
summed gap divided by the summed gap of all scorable steps, the numerator of
the score:

```text
gap_share_r = sum(gap_i for steps whose slow rank is r) / sum(gap_i)
```

The finding names the rank with the largest gap share only when that share is
at least 50% (`straggler_culprit_gap_share_min`) and no other rank has the same
share. Each rank's gaps are summed exactly with `math.fsum`, and a rank whose
sum is equal to the largest under `math.isclose` (relative tolerance 1e-9)
counts as tied, so the order of the steps cannot break a tie. A rank that is
slow on few steps with large gaps can be named over a rank that is slow on
more steps with small gaps.

With exactly two eligible ranks, the pair built from window averages must also
report the same rank: the named rank must have the smaller window-average
visible value, and the difference between the two values, divided by the other
rank's window-average Step Time, must reach the 10% score threshold. Over the
same steps, the rank with the larger gap share always has the smaller window
average, so the threshold is what keeps a near-even two-rank rotation unnamed:
with equal gaps alternating over 51 and 50 steps, the window-average gap is
1/101 of one step's gap.

When a rank is named, the issue `ranks` holds it and the evidence carries
`culprit_rank` (the named rank), `victim_rank` (the diagnosis reference
rank), and their window-average visible values `visible_culprit_ms` and
`visible_victim_ms`. If the named rank is also the diagnosis reference rank,
`victim_rank` is the reference rank that carries the most gap on the steps
where the named rank is the slow rank; a tie goes to the lowest rank.

The summary prints the pair's window averages, so the pair is named only when
they point the same way as the finding. All four printed values must be
measured, and `visible_victim_ms` must be larger than `visible_culprit_ms`.
For `INPUT_STRAGGLER`, `H2D_STRAGGLER`, and `COMPUTE_STRAGGLER`, the named
rank's window-average input wait, H2D, or forward must also be larger than the
victim's. Otherwise the finding names no rank.

When no rank is named, `ranks` is empty, those four evidence keys are `null`,
and the summary says that no single rank is named for the window. It prints
the cause's `component_excesses_ms`, or `visible_cost_ms` for `STRAGGLER`. The
score, severity, and cause are computed the same way.

One long stall can carry the ratio of sums. In a 100-step window whose
balanced step takes 95 ms, a single 1,500 ms input stall on one rank scores
0.136, and that rank carries all of the summed gap, so a warning names it.

## Attribution

Each scorable step compares its slow rank with its reference rank, using the
same pair for every component:

```text
component_gap_i = max(0, component_slow_i - component_reference_i)
covered_gap_i   = min(gap_i, component_gap_i)
cause_coverage  = sum(covered_gap_i) / sum(gap_i)
```

The components are input wait, H2D, and, for DDP / default only, forward. A
forward gap counts only when both forward values are positive. A step whose
pair did not measure a component on both ranks adds no covered gap for it, so
an unmeasured phase can never name the cause. A component that no scorable
pair measured is absent from both evidence maps.

A cause needs at least 80% coverage. If exactly one of input wait and H2D
reaches it, the label is `INPUT_STRAGGLER` or `H2D_STRAGGLER`, whatever forward
covers. If neither does and forward does (DDP / default only), the label is
`COMPUTE_STRAGGLER`. Otherwise the diagnosis stays `STRAGGLER` with a
sync-or-unattributed component. The issue evidence includes
`component_excesses_ms` and `component_coverage`, both keyed by `input`, `h2d`,
and `compute`. A component's excess is `sum(covered_gap_i)` divided by the
number of scorable steps, so it never exceeds `visible_cost_ms`.

Cause coverage chooses the diagnosis label. The straggler score above remains
the sole source of warning or critical severity. Generic residual attribution
can cover validation, checkpointing, logging, framework orchestration, CPU
stalls, or unobserved transfer stalls inside the timed step. It is not direct
NCCL, all-reduce, or synchronization timing.

## Training strategy context

When runtime environment metadata is available, Step Time diagnosis receives an
advisory training strategy such as `ddp` or `fsdp`. This context only chooses
attribution behavior; it is not a public Step Time metric. Missing or
unrecognized strategy metadata defaults to `ddp` to preserve the DDP / default
visible-backward straggler behavior.

- DDP / default stays eligible for critical rank-straggler diagnoses once
  thresholds and confidence gates are met.
- FSDP diagnoses are capped at warning, because collective masking can make
  cross-rank attribution under-confident.

## Confidence gates

Shared Step Time diagnosis needs at least 2 steps to emit warning-only
diagnoses, and at least 20 steps before a critical diagnosis is allowed. The
live CLI table, dashboard, and final summary use the same gates and the same
global-rank window loader; they differ only by the selected timing window size.

The rank-straggler rule applies the same two gates to its scorable steps: it
reports nothing with fewer than 2 scorable steps, and caps its severity at
warning with fewer than 20.

## See also

- [Diagnosing a slow rank in DDP](../guides/ddp-slow-training-rank-straggler.md)
- [Reading Output](../user_guide/reading-output.md)
- `src/traceml_ai/diagnostics/DIAGNOSIS.md` (canonical Step Time policy)
