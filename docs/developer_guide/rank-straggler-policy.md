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
| `STRAGGLER` | Ranks appear to lose time waiting for a late rank, but no measured component covers enough of that wait to name a cause. |
| `INPUT_STRAGGLER` | The late rank's extra input wait covers at least 80% of the time the other ranks wait. |
| `COMPUTE_STRAGGLER` | DDP / default strategy only: the late rank's extra forward time covers at least 80% of the time the other ranks wait. |
| `H2D_STRAGGLER` | The late rank's extra host-to-device transfer time covers at least 80% of the time the other ranks wait. |

## Selected clock and eligibility

Step Time diagnosis analyzes one *selected clock* for the window. It uses GPU
event timing when every rank and step has complete GPU timing for Traced Step
Time and the traced phases present in the window. Input Wait is also required
when any row measures it; if no row measures it, Input Wait remains unavailable
without forcing CPU fallback. Otherwise it falls back to explicit `cpu_ms`
timing.
A GPU-selected window also carries the host clock for every step, and the rank-straggler score reads both clocks.
A GPU-selected window whose steps carry no host clock is read on the selected clock alone.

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

## Per-step lost time

A rank that reaches a synchronization late makes the other ranks wait there.
On each aligned step, a rank's lost time is that wait.
It is about the late rank's delay on a waiting rank, and little on the late rank itself.

On a CPU-selected window, lost time is the visible value above the step's smallest:

```text
lost_r_i              = visible_r_i - min_k(visible_k_i)
reference_step_time_i = Step Time of the rank with the upper-median lost time
```

On a window with both clocks, lost time combines them.
The wait phases are Backward and residual, plus Forward for FSDP.

```text
host_excess_r_i = sum over H2D, Forward, Backward, optimizer, residual
                  measured on both clocks, of max(0, host_r_i - gpu_r_i)
host_wait_r_i   = host (H2D + wait phases)_r_i, above the step's smallest
gpu_wait_r_i    = GPU (wait phases)_r_i, above the step's smallest
lost_r_i        = min(max(host_excess_r_i, host_wait_r_i), gpu_wait_r_i)
reference_step_time_i = median host Step Time across ranks
```

The GPU wait caps the host terms, so a rank's lost time never exceeds the extra time its GPU spent in the wait phases.
A phase that one clock did not measure adds nothing to the host excess.
The wait phases must be measured on both clocks.
A clock that measured H2D on no rank and step reads H2D as zero.
On a clock that measured H2D, a rank without H2D on a step leaves that step unscorable.

A step is scorable when every eligible rank has a lost time and a positive Step Time on the clock the reference uses.
Other steps are skipped; a missing value is never read as a measured zero.
If any eligible rank has no per-step timings, TraceML reports no rank straggler and does not fall back to window averages.
With fewer than 20 scorable steps, the rule raises no finding.

The diagnosis `reference_rank` is separate from the score.
It stays the upper actual median rank by window-average visible value, and it is reported whether or not a rank-straggler finding fires.

## Straggler score

A step's gap is its upper-median lost time minus its smallest.
The score first leaves out the steps with the largest gaps: 2% of the scorable steps, rounded up and at least 2.
Between equal gaps, the earlier step is left out first.
The status is decided on the remaining steps, so one or two long stalls cannot carry the window.
TraceML splits the loss on those steps into a persistent part and a moving part:

```text
lead_r      = (mean lost of the upper-median rank - mean lost_r)
              / mean Step Time of the upper-median rank
saving(S)_i = max(0, min lost outside S - min lost inside S) on step i
persistent  = sum(saving(S)_i) / sum(reference_step_time_i)
moving_i    = next-smallest lost - smallest lost  # CPU-selected
moving_i    = upper-median lost                   # both clocks
moving      = sum(moving_i) / sum(reference_step_time_i)
```

The persistent part is what removing a set of ranks `S` would save.
The candidate set holds the ranks with a lead of at least 5%, at most half of the ranks.
When the candidates' persistent part reaches 10%, TraceML drops candidates one at a time.
Each time it drops the one whose removal keeps the most.
It stops before the rest would keep less than 90% of the starting part, or less than 10%.

The outcome is one of these:

| Outcome | Rule | Score |
|---|---|---|
| Named ranks | The persistent part reaches 10% and is at least half of the larger part. | The persistent part. |
| Slow rank changes | Otherwise, the moving part reaches 10% and there are at least three ranks. | The moving part. |
| No finding | Two ranks with only a moving loss, a loss under 10%, or fewer than 20 scorable steps. | None. |
| One-off stall | A loss found only with the left-out steps included. | No finding. |

Every finding scores at least 10%.
At 10% TraceML emits a warning; at 20% it emits critical severity when the confidence gates below permit it.
The score is decided on the steps left after trimming, or on every scorable step for a one-off.
The finding's `step_time_ms` is the mean reference Step Time over those decided steps.
`visible_cost_ms` is the lost time per step behind the score, `score * step_time_ms`, so `visible_cost_ms / step_time_ms` equals the score.

## Naming ranks

A finding that names ranks lists them in the issue `ranks`, largest lead first.
Two or more named ranks mean that the set holds the run back together, while no single member does.
`culprit_rank` is the first named rank.
`victim_rank` is the diagnosis reference rank.
When that rank is itself named, `victim_rank` is the unnamed rank that most often has the upper-median lost time on the affected steps.
A tie goes to the lowest rank, and with no affected step every scorable step counts.

On a CPU-selected window, `visible_culprit_ms` and `visible_victim_ms` are the two ranks' window-average visible values.
On a window with both clocks, they are each rank's GPU time in Backward plus residual (plus Forward for FSDP), averaged over the decided steps.

A window whose slow rank changes can still name one rank.
A rank's own loss is, per step, the median lost time of the other ranks above its own.
The rank with the largest own loss is named when that loss reaches 10% and 70% of the moving part, with and without the left-out steps.
It must also be the latest rank on at least two thirds of the loss steps by count.
A loss step has a moving loss of at least 5% of its reference Step Time.
By weight, it must carry two thirds of the moving loss summed over every step with a moving loss above zero.
Both counts use the steps left after trimming, and each needs at least 20 steps.
A window whose slow rank changes therefore needs at least 20 loss steps to name a rank.
The score of such a finding is the smaller of its own loss and the moving part.

When no rank is named, `ranks` is empty, the four rank evidence keys above are absent, and the summary says that the slow rank changes from step to step.

## Recurrence and culprit stability

Every rank-straggler finding also reports how often the rank skew recurred across all scorable steps.
On each step, the latest rank has the smallest lost time, a tie going to the lowest rank.
A step is affected when its gap reaches 10% of its reference Step Time.
These counts describe observed rank skew.
They are not causal attribution, and they never change the finding's kind, cause, score, or severity.

| Evidence key | Finding names ranks | Finding names no rank |
|---|---|---|
| `eligible_steps` | Scorable aligned steps. | Same. |
| `affected_steps` | Scorable steps whose gap reaches 10% of their reference Step Time. | Same. |
| `persistence_fraction` | `affected_steps / eligible_steps`. | Same. |
| `dominant_culprit_rank` | The named rank that is the latest on the most affected steps. | The rank that is the latest on the most affected steps. |
| `dominant_culprit_steps` | The affected steps on which that rank is the latest. | Same. |
| `culprit_stability_fraction` | The share of affected steps whose latest rank is any named rank. | `dominant_culprit_steps / affected_steps`. |
| `culprit_cost_fraction` | The share of the affected steps' summed gap on steps whose latest rank is any named rank. | The share of that gap on the steps the dominant rank led. |
| `affected_step_score_median` | Median of the affected steps' gaps as shares of their reference Step Time. | Same. |
| `affected_step_score_p90` | 90th percentile of the same shares. | Same. |

Ties go to the lowest rank.
Both percentiles interpolate linearly between the closest ranks of the sorted shares, as `numpy.percentile` does by default.
The six keys from `dominant_culprit_rank` on are omitted when no step is affected.
The Run card adds one `Evidence` line with these counts and names every named rank.

## Attribution

Each decided step compares a culprit rank with a victim rank, using the same pair for every component.
A finding that names ranks compares the named rank with the smallest lost time on that step with `victim_rank`.
A finding whose slow rank changes compares each step's latest rank with its upper-median rank.

```text
gap_i           = max(0, lost_victim_i - lost_culprit_i)
component_gap_i = max(0, component_culprit_i - component_victim_i)
covered_gap_i   = min(gap_i, component_gap_i)
cause_coverage  = sum(covered_gap_i) / sum(gap_i)
```

The components are input wait, H2D, and, for DDP / default only, forward.
Input wait and H2D are read on the host clock when the window carries both clocks, and on the selected clock otherwise.
Forward is read on the selected clock, and a forward gap counts only when both forward values are positive.
A step whose pair did not measure a component on both ranks adds no covered gap for it, so an unmeasured phase can never name the cause.
A component that no decided pair measured is absent from both evidence maps.

A cause is named only when exactly one component reaches 80% coverage: `INPUT_STRAGGLER`, `H2D_STRAGGLER`, or (DDP / default only) `COMPUTE_STRAGGLER`.
Otherwise the diagnosis stays `STRAGGLER` with a sync-or-unattributed component.
The issue evidence includes `component_excesses_ms`, the mean per-step component gap over the decided steps that measured it, and `component_coverage`, both keyed by `input`, `h2d`, and `compute`.
The summary quotes input wait and H2D on the clock they were attributed on, averaged over the decided steps.
When several ranks are named, it quotes each of them.

Cause coverage chooses the diagnosis label.
The straggler score above remains the sole source of warning or critical severity.
Generic residual attribution can cover validation, checkpointing, logging, framework orchestration, CPU stalls, or unobserved transfer stalls inside the timed step.
It is not direct NCCL, all-reduce, or synchronization timing.

The finding names ranks that the other ranks appear to wait for, from step timing alone.
It does not prove a hardware fault.
Known limits:

- A slowdown inside GPU Backward before the gradient synchronization can hide the wait or place it on the wrong rank.
- So can a GPU running at a capped clock.
- So can a training loop that synchronizes outside the traced step.
- So can collectives inside Forward on DDP, such as SyncBatchNorm.
- With both clocks, a late rank's own delay inside host H2D, Backward, optimizer, or residual time can cancel against the other ranks' wait and read as no loss, when no rank's host runs behind its GPU.
- A loss split between a persistent part and a moving part, each under 10%, raises no finding.
- "The slow rank changes from step to step" also covers ranks that get uneven amounts of work per step.
- Windows with fewer than 20 scorable steps, and one-off stalls, raise no rank-straggler finding.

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

The rank-straggler score needs at least 20 scorable steps of its own, so a window that passes it also passes both gates by default.
The rule still applies the two gates to its scorable steps, for thresholds that lower the score's minimum: it reports nothing with fewer than 2 scorable steps, and caps its severity at warning with fewer than 20.

## See also

- [Diagnosing a slow rank in DDP](../guides/ddp-slow-training-rank-straggler.md)
- [Reading Output](../user_guide/reading-output.md)
- `src/traceml_ai/diagnostics/DIAGNOSIS.md` (canonical Step Time policy)
