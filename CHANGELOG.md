# Changelog

All notable changes to TraceML are documented here. This file follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions here
should match the tags on [GitHub Releases](https://github.com/traceopt-ai/traceml/releases),
which carry the full historical notes for versions predating this file.

## [Unreleased]

- `TRACEML_DISABLED` turned TraceML off only for the exact value `1`; `true` and
  `yes`, in any letter case, were ignored without a word, although the other
  boolean `TRACEML_*` variables accept them. Every check now reads the variable
  through one helper, so those spellings turn TraceML off too, and the message
  names the value it read.

- Dashboard: a plain HTTP request (curl, health check, link preview) to the
  dashboard URL no longer freezes live updates on every open page. A page
  deleted before its websocket connects is now dropped from the update loop
  (#822).

- `traceml --version` prints the installed version and exits 0, without importing PyTorch.
- Dashboard: a page that reconnects after a short connection drop now keeps
  updating. It used to stay frozen until a reload, with “Live” still in the
  header (#830).

- When all ranks stop reporting, the Trainer process dashboard now shows
  “No recent samples” and keeps the last readings visible.

- `traceml compare` now also writes a Markdown report, `<base>.md`, next to the
  JSON and text files. It starts with the verdict and the CI policy result, if
  any, and shows the same section diagnoses and rows as the text report, for
  pull requests and GitHub Actions step summaries. A Markdown failure is reported
  on stderr and never affects the other two files or the exit code.
  `--output report.md` now names `report.json`, `report.txt` and `report.md`.

- `traceml.final_summary(through_step=N)` reports on the steps up to N and adds
  `step_coverage`, which says whether every expected rank completed step N and
  lists the steps and ranks included. The printed report has a line that says
  so when coverage is incomplete. Calls without it are unchanged. (#646)

- Backward and optimizer timing now records only the calls made inside a
  traced step. Optimizer steps and `wrap_backward` calls between traced steps
  used to be added to the next step, so these times can now be lower for
  scripts that trace only some updates. An `optimizer.step()` placed after the
  `trace_step` block is no longer timed, and Compute is then unavailable.
- `traceml.wrap_h2d()` now times only transfers made inside `trace_step`.
  Transfers between steps, such as in an evaluation loop, used to pile up
  and count toward the next step, so `h2d_ms` can now be lower. A script
  that moves every batch before the step no longer reports `h2d_ms`; move
  the batch inside the step to time it.

- Host-to-device timing now records transfers that name the GPU by its
  ordinal, such as `batch.to(rank)` or `batch.to(device=0)`. These calls
  were not timed before, so `h2d_ms` can now be higher for such scripts.

- Dashboard: the Diagnostics card no longer names a worst rank or a rank gap
  in the Step Time details of a single-process run. Both entries appear only
  when more than one rank is reporting (#839).

- With automatic DataLoader timing, fetches made under
  `torch.inference_mode()` or `torch.no_grad()` are no longer timed. An
  inference or validation loop between training steps used to pile up timing
  events and add its whole pass to the next step's Input Wait. A loop with
  `no_grad` only around the forward call still counts, because it fetches
  with grad on. A script that fetches its training batch with grad off, before
  or inside `trace_step`, no longer reports Input Wait for that fetch and can
  lose its verdict.
- A `LightningModule` deep-copied during `fit` now runs its own
  `training_step`. The forward observer keeps no reference to modules after
  their forward call. A copy that outlives the fit no longer keeps the
  original module and its trainer in memory.
- DataLoader loops that run after a Lightning `fit`, `validate`, `test` or
  `predict` (for example plain inference) no longer pile up timing events that
  are never published. Once `TraceMLCallback` has run, fetches on that thread
  are timed only during Lightning training, also in a later manual
  `trace_step` loop.

- A training loop that catches an error from the `DataLoader` and asks for the
  next batch now gets it, as in plain PyTorch. TraceML used to end the epoch
  there without an error. PyTorch's iterator is now created by `iter(loader)`,
  not by the first `next()`. If a script does other work in between, the
  workers start earlier and Input Wait for the first batch can be lower.

- Live Step Time now shares the final report's one-step startup policy.
  Startup step IDs are excluded after rank alignment, before calculating
  timing metrics and trends. A window containing only one step keeps it;
  pruned or resumed windows do not lose their first retained step. Final-report
  startup overrides and timestamp bounds are unchanged.

- Trend calculation now compares the first and last 10% of the caller's
  selected window, rounded up with at least two observations per endpoint,
  and defaults to a minimum of 10 usable observations. It no longer applies
  an additional warmup trim or history limit. This makes the live Step Time
  trend usable within its 100-step window. Calculations behind the dashboard
  Step Memory `TREND` tile and Diagnostics `trend` percentage also become
  eligible from 10 observations instead of 222. Memory growth diagnosis
  retains its 50-step minimum and middle-band checks, but its earlier
  reference changes from 15–25% to 0–10%, so findings near existing growth
  thresholds can change.

- Fixed dashboard Step Memory trend percentages: a fractional change of
  `0.10` now displays as `+10.0%`. The card and Diagnostics metadata use
  consistent signed percentages with one decimal place. Unavailable trends
  display as `—` instead of a fabricated zero; valid zero changes remain
  `+0.0%`.

- Memory growth notes now read the same in the terminal, the dashboard and the
  final summary, for example `peak reserved: 4.01 GiB -> 4.18 GiB (+180 MiB,
  +4.4%, ~1.00 MiB/step) over 100 steps, 99 missing`. The rate divides the
  growth between the compared bands by their distance in step IDs. Before, it
  was twice as high as the real growth when every second step was recorded, and
  a peak in the first step could hide it. A note starts with `Stale metrics:`
  while the terminal or the dashboard shows figures from an earlier read, and
  the dashboard evidence belongs to the metric that the note names.

- **Breaking (advanced Python trend helpers):** The exported types in
  `traceml_ai.analytics.trends` no longer accept or expose
  `TrendBands.warmup_frac`, `TrendComputationConfig.history_limit`, or
  `TrendEvidence.points_seen` and `TrendEvidence.truncated`. Compatibility
  exports in `traceml_ai.diagnostics.trends`, including the `TrendConfig`
  alias, are affected too. Select the analysis range and exclude any startup
  observations before calling the trend helper. Read `TrendEvidence.points_used`
  for the number of finite
  observations analyzed; track original counts or truncation at the call
  site if needed. The stable instrumentation API is unchanged.

- When ranks do not report finished, the `traceml run` telemetry line now
  names the missing ranks and points at `aggregator/finalization_warning.json`
  instead of the aggregator stderr log. Other finalization warnings show their
  message there too.

- The final summary now reports p50, p95 and max Step Time across the aligned
  steps, so occasional slow steps are no longer hidden by the averages. Each
  step is first averaged across the ranks that measured it. The values are in
  `step_time.distributions.step_time_ms` (final-summary schema `2.1`) and in
  the final text report under "Across aligned steps (mean across ranks)". The
  block is omitted when Step Time is unavailable; older summaries still render.

- Added `Dockerfile.gpu`, a CUDA variant of the demo image for hosts with the
  NVIDIA Container Toolkit. The README shows how to build and run it.

- `code_manifest.json` now detects `backward()`, `.to(...)`, `.item()`,
  `.cpu()` and `.numpy()` when they are called on an expression, such as
  `scaler.scale(loss).backward()`, `batch["x"].to(device)` or
  `loss.detach().item()`.

- `traceml compare` now scales Process RSS and System RAM deltas like the
  Peak reserved delta, so a small change reads as `+45.6 MiB (+11.6%)`
  instead of `+0.0 GiB (+11.6%)`.

- `traceml compare` now scales Process RSS and System RAM A/B values with
  `fmt_mem_new`, so sub-GiB footprints display in MiB (e.g. `105 MiB` vs
  `136 MiB`) instead of rounding both columns to `0.1 GiB`, while values of
  1 GiB and above stay in GiB.

- `traceml compare` now prints each section diagnosis on its own line, such as
  `System diagnosis: NORMAL -> MODERATE GPU UTIL (changed)`, so a long one
  stays readable instead of running across the table columns.

## [0.5.2] - Unreleased

- Fixed home-directory expansion in `logs_dir` values supplied through YAML,
  environment variables, CLI flags, or `traceml.init()`.

- **Breaking (JSONL export):** `step_time.jsonl` now uses schema version 2.
  Each event has an explicit `device`, built-in names use `traceml:` instead
  of `_traceml_internal:`, and `duration_ms` is omitted. Read `cpu_ms` for
  host wall time and `gpu_ms` for CUDA event time. Other JSONL streams remain
  at version 1; internal records and other exporters are unchanged. See the
  [migration guide](docs/user_guide/live-export.md#migrating-from-schema-version-1).

- The dashboard's Diagnostics card now sits beside run information at the
  top, so findings and next steps show without scrolling. The two cards share
  the row equally and stack, run information first, on narrow screens. Step
  Memory takes its row alone, and a `watch` session keeps run information at
  full width.

- The dashboard's System card now shows CPU utilization, GPU power and GPU
  details as three independent collapsible sections. CPU utilization and GPU
  power start collapsed; GPU details keeps its default and still opens on its
  own when the spread across GPUs crosses the bar. Each header says
  "click to open" or "click to close" as soon as it is toggled.

- With `--enable-logging`, raw logs also flush when unwritten rows reach half
  the table capacity (1,500 rows by default), reducing losses between
  scheduled writes. Bursts that overflow the table within one sampler tick
  can still lose rows.

## [0.5.1] - 2026-11-09

- Added opt-in live telemetry export to JSON Lines files or a custom
  `module:factory` exporter. One bounded background worker prepares and
  delivers records; export failures and dropped data are reported without
  failing training.
- Added `export_streams` through CLI, environment, YAML, and Ray configuration.
  Export remains disabled by default. When enabled, it selects `step_time`;
  users can also select `step_memory`, `process`, `system` (host and GPU
  records), or `all`. JSONL creates one file per selected stream.
- Built-in final-report sections now read one consistent SQLite snapshot.
  Shared measurement readers replace the superseded reporting loaders while
  preserving calculations, alignment, and diagnosis policies.
- Corrected aggregation of CPU-only and GPU-timed calls within the same phase.
  An incomplete GPU measurement remains unavailable rather than becoming a
  partial total.
- Added a bounded drain for pending step measurements during normal shutdown
  and serialized on-demand and shutdown summary generation to prevent overlap.
- Made distributed process identity explicit with `global_rank`, `local_rank`,
  and `node_rank`. Missing observed GPU counts remain unknown rather than
  being inferred from the number of training processes.
- Invalid ports and non-positive or non-finite sampling intervals now fail
  before launch with a clear error.
- `traceml inspect` now exits with status 1 for truncated MessagePack logs,
  after printing all complete records.
- Preserved fractional Hugging Face logging, saving, and evaluation intervals
  in `code_manifest.json`.
- Removed the always-null `trend_worst_delta_bytes` compare metric.
- Added an executable MLflow summary example and a self-contained RF-DETR
  demo, published measured LeRobot regression results, and updated export
  and CLI documentation.
- Fixed documentation dependency compatibility.
- Pinned GitHub Actions to commit SHAs and updated development tooling.
- Step Time now uses complete GPU phase timing when Input Wait is absent from
  the entire analysis window. Input Wait and outer Step Time remain unavailable
  rather than being treated as zero.
- Memory byte counts now render consistently in binary units (`GiB`, `MiB`,
  `KiB`, and `TiB`) across the dashboard, terminal, HTML, and comparison text.
  Values on surfaces that previously used decimal `GB` read about 6.9% lower;
  stored byte values and the legacy compare JSON keys remain unchanged.
  Values that round to 1024 now display in the next unit instead.
- **Breaking (raw telemetry and summary):** Raw telemetry uses integer Unix
  nanoseconds. `timestamp_unix_ns` records the source measurement, including
  stdout/stderr capture, and `observed_timestamp_unix_ns` records when the
  aggregator processes an envelope. Final-summary schema `2.0` replaces
  float-second bounds with integer Unix nanoseconds:

  - `analysis_window`: `start_ts_s` / `end_ts_s` become
    `start_time_unix_ns` / `end_time_unix_ns`.
  - `analysis_window.sections.*`: `observed_start_ts_s` / `observed_end_ts_s`
    become `first_sample_time_unix_ns` / `last_sample_time_unix_ns`.
  - Section `metadata`: `analysis_start_ts_s` / `analysis_end_ts_s` become
    `analysis_start_time_unix_ns` / `analysis_end_time_unix_ns`.

  Raw SQLite histories are not migrated. Start a fresh run after upgrading and
  use the same TraceML version for workers and the aggregator. Saved summaries
  remain readable by `traceml view` and `traceml compare`.

Existing limitations remain in aggregator cleanup after launcher death
([#573](https://github.com/traceopt-ai/traceml/issues/573)) and optional raw-log
placement and final flushing
([#580](https://github.com/traceopt-ai/traceml/issues/580)). These are separate
follow-ups; the raw-log issues do not affect the new JSONL exporter.

## [0.5.0] - 2026-10-07

- The browser dashboard is now installed with
  `pip install "traceml-ai[dashboard]"`; the default install remains focused on
  summary and terminal output.
- `traceml run train.py` now attaches the existing Hugging Face Trainer
  integration automatically for standard training. Compatible manual setup is
  reused; `watch`, disabled launches, and unrelated scripts install no
  Hugging Face hooks.
- `traceml run train.py` now activates the existing RF-DETR adapter for standard
  eager detection training. Compatible manual `rfdetr.init()` calls are reused;
  `watch` and disabled launches install no RF-DETR hooks.
- **Breaking:** The `traceml` Python import path is no longer supported and
  raises `ImportError`. Use `import traceml_ai as traceml` instead.
- `traceml run train.py` now attaches the existing Lightning callback
  automatically when the standard training loop is used. Existing compatible
  manual setup is reused, and disabled runs install no framework hooks.
- Lightning automatic attachment supports common eager CPU/CUDA single-device
  and ordinary DDP training. It keeps RF-DETR on its dedicated adapter and
  skips DeepSpeed, compiled models, and unsupported launch strategies. Forward
  timing observes the selected module and its direct children without placing
  hooks on every layer.
- `traceml watch` remains resource-only and does not install Lightning training
  instrumentation.

See the [0.5.0 release notes](https://github.com/traceopt-ai/traceml/pull/543)
for the complete release summary.

## [0.4.2] - 2026-10-02

- Added an experimental local performance guard, portable run context, and
  optional Step Time thresholds with CI-friendly exit codes in
  `traceml compare`. Comparisons without a threshold retain their existing
  behavior.
- Improved run isolation: reject reused run directories, occupied aggregator
  ports, and telemetry stamped for another run. Finalization no longer waits
  unnecessarily for ranks whose connections have closed.
- Improved System and Trainer Process dashboard cards, missing-rank
  indicators, CPU-only presentation, and HTML coverage context.
- Expanded CPU/Gloo distributed validation and packaged regression checks,
  while retaining Ubuntu and Windows installation and teardown coverage.

See the [0.4.2 release notes](https://github.com/traceopt-ai/traceml/pull/520)
for the complete release summary and qualification limits.

## [0.4.1] - 2026-09-24

- Added `traceml_ai.integrations.monai` for MONAI's `SupervisedTrainer`
  (`pip install 'traceml-ai[monai]'`). `TraceMLHandler` publishes one step
  per optimizer update with step time, Input Wait from the engine's own fetch
  events, step memory, and H2D on CUDA. Other engines warn and are not traced.
  The guide, the support-matrix row and the example follow.
- MONAI steps now carry forward, backward and optimizer time. Forward is the
  model call MONAI makes, so `zero_grad` stays outside it, and the optimizer is
  timed on the trainer's own optimizer, once per update group.
- Documented the MONAI integration: a guide, a support-matrix row, an entry in
  the public API reference, and `examples/integrations/monai_minimal.py`, which
  trains a small UNet on synthetic volumes and downloads nothing. CI runs that
  example under `traceml run`, with and without gradient accumulation, and
  fails if the summary loses Input Wait, forward, backward or optimizer time,
  or if its step count disagrees with the optimizer updates the trainer made.
- Added a MONAI case study: `notebooks/monai_dataloading_bottleneck.ipynb` and
  its script, `examples/integrations/monai_dataloading_bottleneck.py`. It
  trains a 3D UNet on the Medical Segmentation Decathlon spleen task six times,
  changing one data-loading or compute setting per run, and compares each
  adjacent pair with `traceml compare`. A `--smoke` mode sends synthetic
  volumes through the same transforms and patch sampler, and the notebook smoke
  job runs it on CPU. The support matrix now lists MONAI on CUDA as a
  documented recipe, citing the notebook's T4 results.
- **Breaking:** Public manual wrappers now require `traceml.init(...)` first
  and reject phases already owned by automatic instrumentation. Move `init()`
  before wrapper creation; custom non-PyTorch input iterators remain wrappable
  in auto mode because the PyTorch DataLoader patch cannot observe them. The
  TraceML kill switch remains unconditional: disabled wrappers return their
  inputs unchanged, including before initialization. When tracing is enabled,
  invalid wrapper targets retain their documented `TypeError`.
- Hugging Face checkpoint resume no longer attributes lazily skipped iterable
  batches to the first resumed optimizer group. That entire group's step
  timing and memory telemetry is omitted; training runs normally and recording
  resumes with the next group. Fresh runs and sampler-level skips are unaffected.
- Hugging Face Trainer now captures the host-to-device transfers performed
  while collecting an optimizer group's training microbatches. The transfers
  contribute to Traced Step Time alongside forward, backward and optimizer
  work, while DataLoader waiting remains separate Input Wait. Evaluation and
  prediction input work stays excluded, and one TraceML step still represents
  one optimizer-update group.
- Added opt-in RF-DETR instrumentation for eager detection. Unsupported
  configurations or adapter failures warn and leave native training intact.
  Skipped instrumentation no longer accumulates DataLoader timing records.
- RF-DETR and Lightning diagnostics cannot interrupt training when stderr fails.
- Lightning timing excludes pre-fit loader previews and out-of-batch forwards;
  forward instrumentation attaches after EMA initialization.
- Corrected Step Time and Step Memory `training_total_steps`: three completed
  steps now report `3`, previously `4`. The count uses the completed-step
  counter even when history is pruned. Existing summary files are unchanged;
  regenerated summaries use the corrected count. JSON schema remains `1.8`.

## [0.4.0] - 2026-09-16

- With the lifecycle guard installed by Hugging Face `init()`, Trainer
  discards unfinished step captures when training raises, including before
  automatic batch-size retries, and selects one TraceML callback per run to
  prevent duplicate step counting. Callback ownership is reset after each
  attempt so instances remain reusable.
- **Removed:** `traceml_ai.integrations.huggingface.TraceMLTrainer` and its
  `traceml_enabled` argument. The wrapper only installed the callback. Call
  `traceml_ai.integrations.huggingface.init()` and register
  `TraceMLTrainerCallback()` with standard `transformers.Trainer` instead.
  For optional tracing, register the callback conditionally. See the
  [HF migration instructions](docs/user_guide/integrations/huggingface.md#advanced-manual-setup)
  for the replacement setup.
- PyTorch Lightning: tracing now starts before batch transfer, excludes
  non-training loader fetches, and groups accumulated micro-batches into one
  TraceML step per optimizer update. Timings are summed within the group, CUDA
  memory reports its peak, and incomplete groups are discarded. Non-update
  optimizer calls are omitted, missing fetch or H2D patches produce a warning,
  and real `Trainer.fit()` tests cover both Lightning namespaces.
- PyTorch Lightning: new example `examples/integrations/lightning_dataloading_bottleneck.py`
  (ResNet-18 on 320px Imagenette, `--profile` changes only the DataLoader) and
  Colab notebook `notebooks/lightning_dataloading_bottleneck.ipynb`, which
  compares the two runs and reads the per-step fetch wait to show the cold
  first batch of every epoch; the notebook runs in the CPU notebook smoke job.
- Step timing and memory now share one pending `StepCapture`. Successful steps
  publish once through the existing queues; exceptions propagated through
  `trace_step` discard partial measurements without advancing or reusing the
  previous step number. Framework-specific failure detection remains separate.
- Memory events and wire records no longer include `model_id`. The previous
  per-model pending keying is replaced by one process-local memory snapshot,
  published through the shared step-event handoff. Device metadata,
  peak-counter boundaries, timestamps, byte units, and the SQLite schema are
  unchanged.
- Timing event types and queue access now live in
  `instrumentation/step_events.py`. Producers and the timing sampler share an
  explicit handoff; measurement boundaries, CUDA FIFO processing, and stored
  output are unchanged.
- **Breaking:** TraceML implementation errors now have one structured owner:
  `rank_<global_rank>/traceml_errors.log`,
  `aggregator/traceml_errors.log`, or
  `nodes/node_<node_rank>/launcher_errors.log`. New runs no longer create the
  duplicate `torchrun_error.log`, `runtime_error.log`, or
  `aggregator_error.log` files.
- Launcher-owned aggregator stderr is now saved separately at
  `logs/<run-name>/aggregator/process.stderr.log`. Summary and dashboard modes
  mirror it live; CLI mode preserves the Rich display and reports the saved
  path if telemetry fails.
- Training stdout and stderr are now saved by default in separate node-scoped
  files under `logs/<run-name>/nodes/node_<node-rank>/`. Summary and dashboard
  modes mirror them live; CLI mode keeps the Rich display clean and prints a
  bounded stderr excerpt when training fails. Use
  `--no-save-training-output` to inherit terminal descriptors instead. Capture
  preserves application buffering, so abrupt termination cannot recover
  stdout bytes the application has not flushed.
- **Breaking:** Removed `--capture-stderr` and
  `TRACEML_CAPTURE_STDERR`. The default two-stream launcher capture supersedes
  the optional bounded `crash_stderr.log` tail.
- **Breaking:** New runs no longer replace Python stdout/stderr or produce
  per-rank `stdout_stderr.log` telemetry. Existing artifacts remain readable.
- Root `system_manifest.json` writes now come only from global rank 0, avoiding
  nondeterministic node ownership on shared filesystems.
- **Breaking:** `--summary-window-rows` and
  `TRACEML_SUMMARY_WINDOW_ROWS` were removed. Use
  `--history-retention`, `history_retention`, or
  `TRACEML_HISTORY_RETENTION`; row counts are not converted to durations.
- Step Time now has one typed `load -> analyze -> diagnose -> present`
  pipeline. CLI and dashboard share the live profile, the dashboard fans one
  analysis to both views, and final summary runs the summary profile once
  before a pure JSON/text projection.
- Step Time SQLite reads are set-based and rank-independent, and unchanged
  live source cursors reuse the existing analysis instead of decoding and
  diagnosing the same window again.
- **Breaking:** `traceml_ai.utils.step_time_window` and
  `traceml_ai.utils.step_time_sqlite` were removed. Use
  `traceml_ai.step_time.model`, `traceml_ai.step_time.sqlite`,
  `traceml_ai.step_time.analysis`, and `traceml_ai.step_time.pipeline`.
- **Breaking:** internal mapping diagnosis builders and the reporting-only
  `RankStepSummary` facade were removed with the displaced Step Time pipeline.
  Internal integrations now pass a canonical `StepTimeWindow` to
  `diagnose_step_time_window(window, policy=...)` and project
  `StepTimeRankFacts` / `StepTimeValues` directly.
- NumPy 2 is supported: the `numpy<2` cap is removed, so installing
  TraceML no longer downgrades NumPy in a modern environment and
  resolvers no longer fall back to old TraceML releases.
- The aggregator starts on Windows: `SO_REUSEPORT` is applied only on
  platforms that have it.
- `plotly` is no longer a dependency; nothing imported it, and its
  absence no longer blocks dashboard mode.
- `nicegui` carries a version floor covering the dashboard's API use,
  so resolvers can no longer select a version that breaks at runtime.
- Runtime dependencies are guarded against undocumented upper bounds,
  and a scheduled CI leg resolves the newest published dependencies.
- CONTRIBUTING documents the dependency policy behind these changes.
- Cutting a release now also creates the GitHub Release entry, so a
  published version is never missing its release notes.
- The release workflow accepts four-component patch versions
  (for example 0.3.5.1).

## [0.3.5] - 2026-07-26

- DeepSpeed training is supported alongside DDP and FSDP.
- Telemetry export moved to a dedicated exporter thread, keeping TCP
  sends off the training thread's critical path.
- Runtime metadata (training strategy, environment) is captured and
  carried into the final summary.
- Step Time diagnosis refinements across straggler, input-bound, and
  H2D paths, including FSDP warm-step filtering.
- Package version is now derived from the git tag (`setuptools-scm`)
  instead of a hand-edited string in `pyproject.toml`.
- Releases publish to PyPI automatically on a `v*` tag push, via PyPI
  Trusted Publishing (OIDC, no stored token).
- CI now smoke-tests a clean install of the built wheel against the
  documented CLI surface.
