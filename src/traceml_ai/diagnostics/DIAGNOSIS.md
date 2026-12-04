# Final Summary Diagnoses

TraceML emits a sorted list of `DiagnosticIssue` findings or states per final
summary section. `issues[0]` is the primary diagnosis, and final-summary JSON
also copies that same item to `diagnosis`.

The final summary also includes a top-level `primary_diagnosis`. That field is
a run-level performance finding promoted from existing section diagnoses. It is
not a replacement for section diagnoses and it is not a health-warning rollup.
Since schema `1.8`, Step Time drives the top-level primary diagnosis; System GPU
utilization can appear as supporting evidence or as an unexplained-utilization
fallback. System, Process, and Step Memory resource findings remain canonical
inside their sections.

Three `primary_diagnosis` kinds are top-level only. No section emits them:

- `INSUFFICIENT_STEP_TIME_DATA`: the Step Time diagnosis is `NO_DATA`,
  `WARMUP`, or `INCOMPLETE_DATA`, so no performance cause is available.
- `LOW_GPU_UTILIZATION_UNEXPLAINED`: Step Time is `BALANCED` and System
  reports `LOW_GPU_UTILIZATION` or `MODERATE_GPU_UTILIZATION`.
- `NO_CLEAR_PERFORMANCE_BOTTLENECK`: Step Time is `BALANCED` and GPU
  utilization is not low or moderate. It is also the fallback for a Step
  Time kind the policy does not recognize.

For the full field shape and the selection policy, see
[Primary Diagnosis Shape](../reporting/SCHEMA.md#primary-diagnosis-shape).

Use `kind` as the stable internal key for logic and comparisons. Use `status`
as the user-facing display label. In many cases they are similar, but they are
not required to match; System statuses intentionally use compact labels such as
`HIGH GPU MEM` and `MODERATE GPU UTIL`.

Diagnoses are conservative. They identify likely bottleneck categories, not a
complete root-cause proof.

## System

Host/node pressure and GPU-utilization symptoms.

- `NO_DATA`: no system telemetry.
- `NORMAL`: no CPU, RAM, or available GPU pressure.
- `VERY_HIGH_GPU_MEMORY`: critical GPU memory pressure.
- `HIGH_GPU_MEMORY`: elevated GPU memory pressure.
- `HIGH_GPU_TEMPERATURE`: elevated GPU temperature.
- `HIGH_GPU_POWER`: elevated GPU power use.
- `HIGH_HOST_MEMORY`: elevated host RAM use.
- `HIGH_CPU`: elevated host CPU use.
- `LOW_GPU_UTILIZATION`: average GPU utilization is below 30%. The GPU was
  mostly idle.
- `MODERATE_GPU_UTILIZATION`: average GPU utilization is between 30% and 70%,
  inclusive. The GPU was only partly utilized.

`LOW_GPU_UTILIZATION` and `MODERATE_GPU_UTILIZATION` are observed System
symptoms, not root-cause proof. Use Step Time to identify whether the likely
cause is input loading, compute balance, residuals, synchronization, or other
training behavior. Average GPU utilization above 70% does not emit a
GPU-utilization issue and can remain `NORMAL` when no pressure rules fire.

## Process

Traced process pressure.

- `NO_DATA`: no process telemetry.
- `NORMAL`: no process CPU, RSS, or available GPU memory pressure.
- `VERY_HIGH_PROCESS_GPU_MEMORY`: critical process GPU memory pressure.
- `HIGH_PROCESS_GPU_MEMORY`: elevated process GPU memory pressure.
- `GPU_MEMORY_RESERVED_OVERHANG` with status
  `HIGH CUDA ALLOCATOR RESERVED/ALLOCATED RATIO`: PyTorch CUDA allocator
  reserved memory is much higher than allocated tensor memory.
- `RANK_GPU_MEMORY_IMBALANCE`: GPU memory differs materially across ranks.
- `HIGH_PROCESS_RSS`: elevated process RSS.
- `HIGH_PROCESS_CPU`: elevated process CPU relative to CPU capacity.

## Step Time

Training-step timing.

- `NO_DATA`: no usable step-time data.
- `WARMUP`: some data exists, but not enough for diagnosis.
- `INCOMPLETE_DATA` with status `INCOMPLETE DATA`: timing exists, but one or
  more phase signals were not measured on every observed rank and no rule
  could reach a reliable conclusion. The evidence lists `missing_signals`
  (metric names) and per-signal `signal_coverage` (`measured ranks /
  observed ranks`).
- `BALANCED`: no clear timing bottleneck or rank straggler.
- `STRAGGLER`: ranks appear to lose time waiting for a late rank, but input
  wait, H2D, and DDP forward do not cover that wait.
- `INPUT_STRAGGLER`: the late rank's extra input wait covers at least 80% of
  the time the other ranks wait.
- `COMPUTE_STRAGGLER`: in DDP/default strategy, the late rank's extra
  Forward time covers at least 80% of the time the other ranks wait.
- `H2D_STRAGGLER`: the late rank's extra host-to-device transfer time covers
  at least 80% of the time the other ranks wait.
- `INPUT_BOUND`: selected-clock input wait is a material typical Step Time cost.
- `H2D_BOUND`: selected-clock GPU H2D transfer is a material typical Step Time
  cost.
- `COMPUTE_BOUND`: forward/backward/optimizer time dominates the typical Step
  Time;
  this is informational when no material overhead is visible.
- `RESIDUAL_HEAVY`: unattributed residual time is a material typical Step Time
  cost.

Missing signals and measured zeros are different things. A timing event that
was never observed in the window stays an absent metric (it is not converted
to `0.0`), while a phase measured at `0.0` stays a valid zero. Availability
is metric-specific. Occurrence-driven metrics (`optimizer_step`, `h2d`)
legitimately skip steps: the optimizer under gradient accumulation, and H2D
when a step performs no host-to-device copies. They are available for a rank
when measured in at least one aligned step, and their absent steps count as
zero work. Every other metric (`input_wait`, `forward`, `backward`,
`traced_step_time`) must occur on every bracketed step, so it is available only
when measured in every aligned step of the rank's window; intermittent
presence means the instrumentation dropped out mid-window and drops
availability instead of synthesizing zeros that would leak the missing work
into the residual. An absent H2D means "no observed transfers", contributes
zero to derived metrics, and is never reported as a missing signal. Derived
metrics exist only when their inputs are available: `compute` needs forward,
backward, and optimizer; outer `step_time` needs Input Wait plus Traced Step
Time; `residual_proxy` needs Traced Step Time plus every compute phase.

The canonical `StepTimeWindow` carries the expected rank universe and sparse
per-rank metrics. A metric's measured-rank population and any multi-metric
eligible cohort are derived directly from those facts. Diagnosis, reporting,
and presentation layers must not reconstruct a separate availability policy
from aggregate values.

The public final-summary projection preserves absence rather than
re-deriving declined values. Each rule abstains when
its required signals are unavailable: input needs input wait + outer Step
Time; H2D needs GPU-clock H2D + outer Step Time; compute and residual need
every compute phase + outer Step Time; rank stragglers need their visible-phase
anchors + outer Step Time. Rules still fire from the
ranks that measured their signals, so one dark rank does not silence an
otherwise measured finding. When no rule fires and at least one abstained
for missing signals, Step Time reports `INCOMPLETE_DATA` instead of
`BALANCED`.

Step-time diagnosis uses one selected clock for the analyzed window. It uses
GPU event timing when every rank/step has complete GPU timing for Traced Step
Time and the traced phases present in the window. Input Wait is also required
when any row measures it; if no row measures it, Input Wait remains unavailable
without forcing CPU fallback. Otherwise diagnosis uses explicit `cpu_ms`
timing. The live CLI Step Time table, dashboard, and final
summary use the same global-rank SQLite loader and selected-clock window
builder for diagnosis-facing timing; they differ only by row window sizing.
The canonical model exposes selected-clock `input_wait_ms`, outer
`step_time_ms`, and inner `traced_step_time_ms`. Summary JSON also publishes
explicit CPU and GPU Step Time and Traced Step Time aggregates.
`dataloader_fetch_cpu_ms` remains supplemental CPU fetch evidence and is not a
selected-clock phase-share denominator or a second Step Time component.
`duration_ms` stays stored compatibility timing and is not used for Step Time
display or diagnosis. In the final text report, selected-clock phase shares
are divided directly by public `step_time_ms`. These report-table shares are
observational and do not replace the median per-rank diagnosis score.

Typical overhead diagnoses use selected-clock per-rank Step Time shares:

```text
step_time_r = input_wait_r + traced_step_time_r
component_share_r = component_r / step_time_r
typical_component_share = median(component_share_r across ranks)
```

`INPUT_BOUND` uses `input_wait`, `H2D_BOUND` uses H2D transfer, and
`RESIDUAL_HEAVY` uses residual as the component. They warn at 10% and are
critical at 20%. `H2D_BOUND` requires GPU-selected timing, so asynchronous CPU
host-call duration is not reported as transfer cost. Cross-rank skew remains
evidence in a typical-bottleneck finding, but does not suppress one. In
contrast, `H2D_STRAGGLER` identifies one rank's excess H2D time.
`COMPUTE_BOUND` remains an informational finding when the median per-rank
compute share reaches 90% of selected-clock Step Time and no material
input, H2D, or residual overhead is visible. Built-in live and summary policies
use this same threshold; their analyzed window sizes differ.

Step Time uses `DiagnosticIssue.score` as normalized Step Time impact for
`INPUT_BOUND`, `H2D_BOUND`, `RESIDUAL_HEAVY`, and all rank-straggler findings.
Typical findings use the median per-rank share above; stragglers use the
lost-time score below. `COMPUTE_BOUND` has no score because its
informational context is excluded from impact-based primary ordering.

When several Step Time findings qualify, TraceML orders them by severity, then
score. A rank straggler wins only an exact severity-and-score tie with a
typical finding; ties within the same scope preserve rule order. The primary
diagnosis is always the first ordered issue.

The Step Time summary card reuses the selected issue summary for its reason
text. It does not recompute phase shares or rank-straggler attribution from
display rollups.

Shared Step Time diagnosis needs at least 2 steps to emit warning-only
bottleneck diagnoses. Critical diagnoses are allowed once the window has at
least 20 steps. Live and summary use the same diagnosis gates; they differ by
the selected timing window size.

When runtime environment metadata is available, Step Time diagnosis also
receives an advisory training strategy such as `ddp` or `fsdp`. This context is
used only to choose diagnosis attribution behavior; it is not a public Step
Time metric. Missing or unrecognized strategy metadata defaults to `ddp` to
preserve the DDP/default visible-backward straggler behavior. DDP remains
eligible for critical Step Time diagnoses once thresholds and confidence gates
are met. FSDP Step Time diagnoses are capped at warning because collective
masking can make attribution under-confident.

`RESIDUAL_HEAVY` is not a communication diagnosis. `residual_ms` is residual
unattributed step time averaged from per-step clamped residuals:

```text
compute_ms = forward_ms + backward_ms + optimizer_ms
known_step_ms = h2d_ms + compute_ms
traced_step_time_ms = selected Traced Step Time
step_time_ms = selected input_wait_ms + selected traced_step_time_ms
residual_ms = average(max(0, traced_step_time_ms - known_step_ms))
```

Rank stragglers are scored from the time each rank loses waiting for a late rank.
A rank that reaches a synchronization late makes its peers wait there.
On each aligned step, a rank's lost time is that wait.
It is about the late rank's delay on a waiting rank, and little on the late rank itself.
The visible synchronization phase is:

```text
visible_r = backward_r              # DDP/default
visible_r = forward_r + backward_r  # FSDP
```

Only ranks with measured visible-phase anchors and measured outer Step Time are eligible:

```text
DDP/default: input_wait measured and backward_r > 0 and step_time_r > 0
FSDP:        input_wait measured and forward_r > 0 and backward_r > 0
             and step_time_r > 0
```

If fewer than two ranks are eligible, TraceML does not report a rank straggler.
Missing visible instrumentation causes this rule to abstain instead of treating zero as a fast rank.
`input_wait == 0` and `h2d == 0` remain valid component values.

On a CPU-selected window, lost time is read on that one clock:

```text
lost_r_i = visible_r_i - min_k(visible_k_i)
reference_step_time_i = Step Time of the rank with the upper-median lost time
```

A GPU-selected window carries both clocks per step, and lost time combines them.
A GPU-selected window whose steps carry no host clock is read on its selected clock alone, as above.
The wait phases are Backward and residual, plus Forward for FSDP.

```text
host_excess_r_i = sum over H2D, Forward, Backward, optimizer, residual
                  measured on both clocks, of max(0, host_r_i - gpu_r_i)
host_wait_r_i   = host (H2D + wait phases)_r_i, above the step's smallest
gpu_wait_r_i    = GPU (wait phases)_r_i, above the step's smallest
lost_r_i        = min(max(host_excess_r_i, host_wait_r_i), gpu_wait_r_i)
reference_step_time_i = median host Step Time across ranks
```

A phase that one clock did not measure adds nothing to the host excess.
The wait phases must be measured on both clocks.
A clock that measured H2D on no rank and step reads H2D as zero.
On a clock that measured H2D, a rank without H2D on a step leaves that step unscorable.
A step is scorable when every eligible rank has a lost time and a positive Step Time on the clock the reference uses.
Other steps are skipped, never read as zero.
With fewer than 20 scorable steps, the rule raises no finding.

The window is decided without its largest per-step gaps.
A step's gap is its upper-median lost time minus its smallest.
The score leaves out 2% of the scorable steps, rounded up and at least 2, taking the largest gaps first.
Between equal gaps, the earlier step is left out first.
On the remaining steps, TraceML splits the loss into a persistent part and a moving part:

```text
lead_r      = (mean lost of the upper-median rank - mean lost_r)
              / mean Step Time of the upper-median rank
saving(S)_i = max(0, min lost outside S - min lost inside S) on step i
persistent  = sum(saving(S)_i) / sum(reference_step_time_i)
moving_i    = next-smallest lost - smallest lost  # CPU-selected
moving_i    = upper-median lost                   # GPU-selected
moving      = sum(moving_i) / sum(reference_step_time_i)
```

The candidate set `S` holds the ranks with a lead of at least 5%, at most half of the ranks.
When the candidates' persistent part reaches 10%, TraceML drops candidates one at a time.
Each time it drops the one whose removal keeps the most, as long as the rest keeps 90% of the starting part and stays at 10% or more.
The persistent part names ranks when it reaches 10% and is at least half of the larger part.
The score is then the persistent part, and the finding names one rank or a set of ranks.
Otherwise, a moving part of at least 10% means the slow rank changes from step to step.
The score is then the moving part.
With only two ranks, a moving loss raises no finding, because it cannot show which rank is late.
A loss found only with the left-out steps included is a one-off stall and raises no finding.

A window whose slow rank changes can still name one rank.
A rank's own loss is, per step, the median lost time of the other ranks above its own.
The rank with the largest own loss is named when that loss reaches 10% and 70% of the moving part.
Both must hold with and without the left-out steps.
It must also be the latest rank on at least two thirds of the loss steps by count.
A loss step has a moving loss of at least 5% of its reference Step Time.
By weight, it must carry two thirds of the moving loss summed over every step with a moving loss above zero.
Both counts use the steps left after trimming, and each needs at least 20 such steps.
A window whose slow rank changes therefore needs at least 20 loss steps to name a rank.
The score of such a finding is the smaller of its own loss and the moving part.

Every finding scores at least 10%.
It is a warning from 10% and critical from 20% when the confidence gates permit it.
The score is decided on the steps left after trimming, or on every scorable step for a one-off.
The evidence `step_time_ms` is the mean reference Step Time over those decided steps.
`visible_cost_ms` is the lost time per step behind the score, `score * step_time_ms`, so their ratio is the score.

A finding that names ranks carries them in `ranks`, largest lead first.
`culprit_rank` is the first named rank.
`victim_rank` is the diagnosis `reference_rank`, the upper-median rank by window-average visible value.
When that rank is itself named, `victim_rank` is the unnamed rank that most often has the upper-median lost time on the affected steps.
A tie goes to the lowest rank, and with no affected step all scorable steps count.
On a CPU-selected window, `visible_culprit_ms` and `visible_victim_ms` are the two ranks' window-average visible values.
On a window with both clocks, they are each rank's GPU time in the wait phases, averaged over the decided steps.
When the slow rank changes from step to step, `ranks` is empty and the summary says so.
`culprit_rank`, `victim_rank`, `visible_culprit_ms`, and `visible_victim_ms` are then absent.
The diagnosis `reference_rank` is reported with or without a finding.

The finding's evidence also reports observed rank-skew recurrence over all scorable steps.
It supports the finding and never changes its kind, cause, score, or severity.
On each step, the latest rank has the smallest lost time, a tie going to the lowest rank.
A step is affected when its gap reaches 10% of its reference Step Time.
The keys are `eligible_steps`, `affected_steps`, `persistence_fraction`, `dominant_culprit_rank`, `dominant_culprit_steps`, `culprit_stability_fraction`, `culprit_cost_fraction`, `affected_step_score_median`, and `affected_step_score_p90`.
When the finding names ranks, these keys describe the named set.
`dominant_culprit_rank` is then the named rank that is the latest on the most affected steps, and `dominant_culprit_steps` that count.
`culprit_stability_fraction` is the share of affected steps whose latest rank is any named rank.
`culprit_cost_fraction` is the share of the affected steps' summed gap on those same steps.
When no rank is named, `dominant_culprit_rank` is the most common latest rank on the affected steps.
`culprit_stability_fraction` and `culprit_cost_fraction` are then that rank's share of the affected steps and of their summed gap.
A tie goes to the lowest rank.
The last two keys are the median and 90th percentile of the affected steps' gap shares.
The keys from `dominant_culprit_rank` on are omitted when no step is affected.

Each decided step then compares a culprit rank with a victim rank, using the same pair for every component.
A finding that names ranks compares the named rank with the smallest lost time on that step with `victim_rank`.
A finding whose slow rank changes compares each step's latest rank with its upper-median rank.

```text
gap_i = max(0, lost_victim_i - lost_culprit_i)
component_gap_i = max(0, component_culprit_i - component_victim_i)
coverage = sum(min(gap_i, component_gap_i)) / sum(gap_i)
```

The components are input wait, H2D, and, for DDP/default only, Forward.
Input wait and H2D are read on the host clock when the window carries both clocks, and on the selected clock otherwise.
The summary quotes input wait and H2D on that same clock, averaged over the decided steps.
Forward is read on the selected clock.
A step whose pair did not measure a component on both ranks adds no covered gap for it, so an unmeasured phase can never name the cause.
A component names the cause only when it is the one component that covers at least 80% of the summed gap.
It is then `INPUT_STRAGGLER`, `H2D_STRAGGLER`, or, for DDP/default only, `COMPUTE_STRAGGLER`.
Otherwise the diagnosis stays `STRAGGLER` with a sync-or-unattributed component and coverage evidence.
Coverage chooses the label; the score alone chooses severity.

The finding names ranks that the other ranks appear to wait for, from step timing alone.
It does not prove a hardware fault, and it is not collective timing.
Known limits:

- A slowdown inside GPU Backward before the gradient synchronization can hide the wait or place it on the wrong rank.
- So can a GPU running at a capped clock.
- So can a training loop that synchronizes outside the traced step.
- So can collectives inside Forward on DDP, such as SyncBatchNorm.
- With both clocks, a late rank's own delay inside host H2D, Backward, optimizer, or residual time can cancel against the other ranks' wait and read as no loss, when no rank's host runs behind its GPU.
- A loss split between a persistent part and a moving part, each under 10%, raises no finding.
- "The slow rank changes from step to step" also covers ranks that get uneven amounts of work per step.
- Windows with fewer than 20 scorable steps, and one-off stalls, raise no rank-straggler finding.

`residual_ms` can include validation, checkpointing, logging, framework orchestration, CPU
stalls, unobserved transfer stalls, or other work inside the timed step but
outside the traced H2D and compute phases. It is not direct NCCL, all-reduce,
or synchronization timing.

## Step Memory

Per-step peak allocated/reserved memory.

- `NO_DATA`: no usable step-memory data.
- `NO_GPU` with status `NO GPU`: no GPU telemetry or CPU-only run.
- `BALANCED`: no clear memory pressure, imbalance, or rising trend.
- `HIGH_PRESSURE`: peak memory is near device capacity.
- `IMBALANCE`: peak memory differs materially across ranks.
- `CREEP_EARLY` with status `MEMORY RISING`: memory is rising, but below the
  confirmed-growth threshold.
- `CREEP_CONFIRMED` with status `MEMORY CREEP`: memory is rising and crossed
  the confirmed-growth threshold.

`HIGH_PRESSURE` requires known GPU capacity. If capacity is unavailable,
TraceML does not guess pressure.
