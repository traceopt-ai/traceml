# Public API

Use `traceml run train.py` for standard Hugging Face Trainer, Lightning,
RF-DETR, or MONAI `SupervisedTrainer` scripts. The launcher attaches the
integration automatically. See [Integrations](integrations.md) for supported
paths and explicit setup in other frameworks.

Use this reference for custom-loop instrumentation, summary export, and
advanced launches. Import the stable core API from `traceml_ai`:

```python
import traceml_ai as traceml
```

The reference below documents every symbol in `traceml_ai.__all__`.

## Stable Core API

### `traceml.__version__`

A string identifying the installed TraceML version. It is useful when recording
the environment for a run or bug report.

### Lifecycle

::: traceml_ai.api.init
    options:
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: traceml_ai.api.start
    options:
      show_root_heading: true
      show_root_full_path: false
      show_source: false

### Step boundary

::: traceml_ai.api.trace_step
    options:
      show_root_heading: true
      show_root_full_path: false
      show_source: false

### End-of-run summaries

During training, `traceml.final_summary()` requests a best-effort snapshot of
the data the aggregator has received. TraceML tries to send pending
measurements from the calling rank first. For example, a call at step 400
might report 395 steps analyzed if CUDA events for the last five steps are
still pending or their measurements have yet to reach the aggregator.

To ask about one step, pass `through_step`:

```python
report = traceml.final_summary(through_step=400)
if report is not None:  # None on ranks other than 0
    coverage = report["step_coverage"]
    if not coverage["complete"]:
        print(coverage["included_end_step"], coverage["ranks"])
```

The step is TraceML's own count, which starts again in a resumed run. A
trainer's `global_step` can be higher there, and a report requested through it
would never be complete.

The report leaves out later steps. `complete` is true only when every expected
rank completed step 400 and it is still in the retained history. It does not
check for gaps at earlier steps. When it is false, `included_start_step` and
`included_end_step` give the steps used, and `ranks` gives each rank's last
completed step up to 400. The report printed with `print_text=True` also says
when coverage is incomplete. The call does not wait for missing measurements.
It saves `final_summary_step_400.json` and leaves `final_summary.json`
unchanged.

Each session shares one request and response file, so call it from one rank,
as the default `rank0_only=True` does. Regenerating the report adds overhead,
so request it outside the training loop.

After shutdown, calls without `through_step` reuse the saved
`final_summary.json` when available. Calls with `through_step` always ask the
aggregator, so make them before the run ends.

::: traceml_ai.api.summary
    options:
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: traceml_ai.api.final_summary
    options:
      show_root_heading: true
      show_root_full_path: false
      show_source: false

### Manual instrumentation helpers

Use these for manual or selective instrumentation. `init(mode="auto")` already
owns the matching PyTorch paths, so wrappers reject duplicate instrumentation.
The exception is `wrap_dataloader_fetch(...)` for a custom non-PyTorch iterator
that automatic DataLoader instrumentation cannot observe. When TraceML is
disabled, each wrapper is an identity no-op. Otherwise, invalid targets raise
their documented `TypeError` before initialization and ownership are checked.

#### Validation loaders in a plain PyTorch loop

With `mode="auto"`, TraceML times every PyTorch `DataLoader` in the process
and charges a fetch to the next training step, except for fetches made under
`torch.inference_mode()` or `torch.no_grad()`. Keep the validation loop,
including its `for` line, inside one of the two and it stays out of Input
Wait. A validation loader iterated with grad enabled looks like training and
adds its whole pass to the next step's Input Wait. That includes a loop with
`torch.no_grad()` only around the forward call:

```python
for batch in val_loader:  # grad is on here, so the fetch counts
    with torch.no_grad():
        model(batch)

with torch.no_grad():  # the whole loop is inside, so no fetch counts
    for batch in val_loader:
        model(batch)
```

Training follows the same rule. A batch fetched with grad off, for example in
one `no_grad` block with a frozen encoder, is not timed, whether the fetch
runs before `trace_step` opens or inside it. Input Wait is then missing and
the report can say `INSUFFICIENT STEP-TIME DATA`. Fetch with grad enabled to
keep it.

The Hugging Face and Lightning integrations keep evaluation fetches out on
their own; a plain loop that can't disable grad can use selective mode
instead. Turn the automatic DataLoader patch off, keep the other phases on,
and wrap only the training loader and the optimizer, which selective mode does
not time on its own. With the patch off, `wrap_dataloader_fetch` accepts a
PyTorch `DataLoader`:

```python
traceml.init(
    mode="selective",
    patch_dataloader=False,
    patch_forward=True,
    patch_backward=True,
    patch_h2d=True,
)
train_loader = traceml.wrap_dataloader_fetch(train_loader)
optimizer = traceml.wrap_optimizer(optimizer)
```

The loop itself stays as it was, with each training step inside
`traceml.trace_step(model)`. The validation loader is then not timed at all,
and Input Wait covers only the training loader. The DataLoader patch is off
for the whole process, so wrap every other loader a training step draws from
as well.

::: traceml_ai.api.wrap_dataloader_fetch
    options:
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: traceml_ai.api.wrap_forward
    options:
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: traceml_ai.api.wrap_backward
    options:
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: traceml_ai.api.wrap_optimizer
    options:
      show_root_heading: true
      show_root_full_path: false
      show_source: false

::: traceml_ai.api.wrap_h2d
    options:
      show_root_heading: true
      show_root_full_path: false
      show_source: false

## CLI

TraceML installs the `traceml` command:

```bash
traceml run train.py                  # training diagnosis and saved reports
traceml run train.py --mode=cli       # live terminal view
traceml run train.py --mode=dashboard # live browser view
traceml run train.py --mode telemetry --exporter jsonl # export without local analysis
traceml watch train.py                # system/process visibility
traceml serve                         # standalone aggregator for direct launches
```

Dashboard mode requires `pip install "traceml-ai[dashboard]"`.

Summary mode is the default for every topology. Live CLI and dashboard modes
are intended for single-node runs. `watch` does not install automatic trainer
instrumentation or provide step timing.

`run` and `serve` also support `telemetry` mode. It requires an exporter and
always disables SQLite history, local diagnostics, rendering, and summaries.
It rejects HTML reports and regression guards. See
[Live Export](live-export.md#export-without-local-analysis) for telemetry-only
and export-plus-summary examples, including separately launched workers.

Use `traceml run --help` for launch flags. See
[Distributed Training](distributed-training.md) for multi-node commands,
[Compare Runs](compare.md) for saved report comparison, and
[Regression Guard](regression-guard.md) for CI thresholds.

### Training output

`run` and `watch` save training stdout and stderr by default under
`logs/<run-name>/nodes/node_<node-rank>/`. Summary and dashboard modes mirror
both streams; CLI mode shows a bounded stderr excerpt after failure.

Use `--no-save-training-output` to inherit the terminal instead. Captured
streams are pipes, so `isatty()` is false. TraceML does not replace Python's
`sys.stdout` or `sys.stderr`. Aggregator diagnostics are saved separately.
See [Training Crashes](training-crashes.md) for artifact paths and failure
behavior.

### NCCL collective timing

Collection is off by default. Use `traceml run --collective-timing train.py`,
set `TRACEML_COLLECTIVE_TIMING=1` in the training environment, or set
`collective_timing: true` in the launcher's `traceml.yaml`. Training code
and the trace step API stay unchanged.

For each traced step the Step Communication sampler emits a
`StepCommunicationTable` row per rank. With [raw logging](#raw-sampler-logs)
enabled, look under `data/StepCommunicationSampler/StepCommunicationTable.msgpack`.
The row may arrive after Step Time. Match by rank and step.

- `collective_count` counts observed collective calls.
- `untimed_count` counts calls without a usable duration.
- `communication_work_ms` sums the durations or is null if any are missing.
  Calls may overlap compute or each other, so this sum can exceed step time.

The collector observes supported eager c10d operations. It enables NCCL
timing for the process group's lifetime. The sampler polls completed Work
without waiting on the training thread. For synchronous calls returning no
Work, CUDA events on the caller stream can include launch gaps and waits.
Up to 256 outstanding timings per process can retain output tensors.
Large workloads, especially FSDP with gradient accumulation, can exceed
this limit within a single step. Further calls count as untimed until
capacity becomes available. Missing hooks can leave a rank without samples.
CUDA graph replay and direct NCCL calls are outside this scope.

### Raw sampler logs

`--enable-logging` enables best-effort raw logs from the sampler writers in
each training rank. Each sampler appends length-prefixed MessagePack records
to `rank_<N>/data/<Sampler>/<Table>.msgpack` inside the run's session folder
under the logs directory, beside `final_summary.json`. Writers append every
100 sampler ticks, when any table's unwritten rows reach half its capacity
(1,500 rows by default), and once more when TraceML stops normally.
A killed process loses records since the last write. Each table holds its
most recent 3,000 rows by default; a burst that overflows the table within
one sampler tick can still evict unwritten rows before they reach disk.
The same setting comes from
`enable_logging: true` in `traceml.yaml` or `TRACEML_ENABLE_LOGGING=1`; when
it is off, no `.msgpack` files are written.

The training processes write these files, so with `traceml serve` the flag
does not reach them. Set `TRACEML_ENABLE_LOGGING=1` in the training
environment or pass `enable_logging=True` to `traceml.init()` instead.

`traceml inspect <file>` prints each record as JSON. If the file ends in a
cut-off frame, for example because the process was killed while writing, it
prints the complete records first and then exits with status 1. A file that
is still being written can end mid-frame too, so inspect it after the run
finishes. A file that ends exactly between two records reads as complete, so
a run killed between writes still exits 0.

### History and configuration

`run`, `watch`, and `serve` accept `--history-retention DURATION`. The default
is `30m`; bare values are seconds, with `s`, `m`, `h`, and `d` suffixes accepted.
Use `--no-history` on `run` or `watch` with a live display mode; telemetry mode
already forces history off.
Summary mode, HTML reports, and summary APIs require history.

The retention setting is also available as `history_retention` in
`traceml.yaml` and `TRACEML_HISTORY_RETENTION`. CLI settings take precedence
over environment variables, YAML, and built-in defaults, in that order.

<details markdown="1">
<summary>How history retention works</summary>

Step Time and Step Memory are pruned through a shared step boundary aligned
across every expected rank in both streams and older than the chosen duration.
System, Process, and GPU history use that step's timestamp. Later arrivals at
or before a deleted step or timestamp are dropped before insertion.

</details>

## Direct Launch with `traceml serve`

For a direct `python` or `torchrun` launch, start the aggregator separately
and use the [manual setup for your integration](integrations.md) in the script.
Custom PyTorch loops use `traceml.init()` and `traceml.trace_step()`; framework
integrations may require their own initializer and callback or handler.

```bash
# terminal 1
traceml serve --aggregator-host 127.0.0.1 --aggregator-port 29765

# terminal 2: script already contains its explicit TraceML setup
python train.py
```

`serve` does not launch training or attach framework callbacks. Stop it after
training to finalize its reports. Training stdout/stderr remain owned by your
terminal, scheduler, or container runtime.

<details markdown="1">
<summary>Multi-node direct launches and serve flags</summary>

Bind the aggregator on a reachable address and set its endpoint on every
training node:

```bash
traceml serve --aggregator-bind-host 0.0.0.0 --aggregator-host <node0-ip> \
  --aggregator-port 29765 --nnodes <N> --nproc-per-node <M>

TRACEML_AGGREGATOR_HOST=<node0-ip> TRACEML_AGGREGATOR_PORT=29765 \
  torchrun ... train.py
```

Workers default to `127.0.0.1`, so non-aggregator nodes need the reachable
node-0 endpoint. Configure the expected world size to match your workers.

| Flag | Meaning |
| --- | --- |
| `--aggregator-host` | Worker connection address; default `127.0.0.1`. |
| `--aggregator-bind-host` | Bind address; use `0.0.0.0` for multi-node. |
| `--aggregator-port` | Telemetry port; default `29765`. |
| `--nnodes` / `--nproc-per-node` | Expected world size for finalization. |
| `--mode` | `summary` (default), `cli`, `dashboard`, or `telemetry` (requires an exporter). |
| `--logs-dir` | Session log directory. |
| `--run-name` / `--session-id` | Shared run identity; choose a fresh name. |
| `--history-retention` | History duration; default `30m`. |
| `--interval` | Aggregator render interval in seconds. |
| `--enable-logging` | Does not reach the training processes; see [Raw sampler logs](#raw-sampler-logs). |

`serve` is the low-level entry point, so it has no flags for launching or
wrapping training. Settings that belong to the aggregator still work through
`traceml.yaml` or environment variables:

| `run` / `watch` flag | With `serve` |
| --- | --- |
| `--dashboard-port` | `dashboard_port` or `TRACEML_DASHBOARD_PORT` |
| `--no-dashboard-auto-open` | `dashboard_auto_open: false` or `TRACEML_DASHBOARD_AUTO_OPEN=0` |
| `--finalize-timeout-sec` | `finalize_timeout_sec` or `TRACEML_FINALIZE_TIMEOUT_SEC` |
| `--no-history` | `history_enabled: false` or `TRACEML_HISTORY_ENABLED=0` |
| `--html-report` | Not available; run `traceml view <summary.json> --html` afterwards. |
| `--disable-traceml`, `--trace-max-steps` | Set `TRACEML_DISABLED=1` or `TRACEML_TRACE_MAX_STEPS` in the training process. |
| `--args`, `--master-addr`, `--master-port`, `--node-rank` | Not applicable; pass them to your own `torchrun`. |
| `--save-training-output`, `--no-save-training-output`, `--on-missing-aggregator` | Not applicable; training output stays with your terminal, and `traceml.init()` handles a missing aggregator as described below. |

An existing run folder is not overwritten. Telemetry with a different
explicit worker session ID is ignored. Workers that generate their own ID,
such as a plain `python train.py`, are still admitted.

</details>

### Missing-aggregator behavior

Launcher startup and in-script initialization have different defaults:

| Entry point | Default if the aggregator is unavailable |
| --- | --- |
| `traceml run` / `traceml watch` | Stop before launching training. |
| Explicit `traceml.init()` | Retry within a bounded timeout, warn, and continue with tracing disabled. |

`traceml.init()` also asks the listener on the port whether it is a TraceML
aggregator that accepts this run. A program that is not TraceML, an
aggregator serving another explicit session ID, or one serving another
launch of the same run (a different `TRACEML_RUN_NONCE`) is handled like a
missing aggregator. An aggregator from a release before this check does not
answer, so `init()` prints one warning and keeps tracing.

To let the launcher continue without telemetry:

```bash
traceml run train.py --on-missing-aggregator=warn
```

To require telemetry during explicit setup:

```python
traceml.init(on_missing_aggregator="raise")
```

The policy resolves from the explicit flag or argument, then
`TRACEML_ON_MISSING_AGGREGATOR`, then the entry point's default. It is not a
`traceml.yaml` setting. Calls that require an aggregator, including
`traceml.summary()`, still fail when telemetry is unavailable.

An occupied telemetry endpoint is also a startup failure. Stop the earlier
aggregator or choose another `--aggregator-port`.

After training starts, telemetry failures are reported separately and do not
replace the training exit code. Only the aggregator-owning launcher reports
final telemetry health; in multi-node runs this is node 0. See
[Training Crashes](training-crashes.md) for the manifest and diagnostics.

### Direct-launch configuration

Runtime settings resolve from explicit `init()` arguments, environment
variables, `traceml.yaml`, then built-in defaults. For execution mode, the Python
argument is `ui_mode`; `init(mode=...)` selects instrumentation behavior.

`ui_mode="telemetry"` disables local history even when inherited settings enable
it. Configure an exporter on the aggregator process; workers do not
need exporter configuration. Summary APIs fail immediately when local history
is disabled, before writing a request or polling the aggregator. Their default
`rank0_only=True` behavior still returns `None` on non-primary ranks.

Aggregator host and port resolve from explicit arguments, environment
variables, then defaults. Run identity and aggregator endpoints are not read
from YAML. See the function references above for accepted arguments.

## Framework Integrations

Framework integrations are separate from the stable core API above. Use the
matching integration guide for installation and runtime requirements.

### Hugging Face

For a standard `transformers.Trainer`, use `traceml run train.py`; the launcher
attaches `TraceMLTrainerCallback` when training starts. Direct launches and
custom training loops can still call the integration `init()` and register the
callback manually. See the [Hugging Face guide](integrations/huggingface.md)
for setup and limitations.

::: traceml_ai.integrations.huggingface.init
    options:
      show_root_heading: true
      show_source: false

::: traceml_ai.integrations.huggingface.TraceMLTrainerCallback
    options:
      show_root_heading: true
      show_source: false

### PyTorch Lightning

Run a standard Lightning script with `traceml run train.py` for automatic
initialization and callback attachment. Both Lightning namespaces are supported.
For direct launches, the manual path uses both `init()` and `TraceMLCallback()`.
Compatible existing setup is reused under automatic launch. See the
[Lightning guide](integrations/lightning.md) for step semantics and limits.

::: traceml_ai.integrations.lightning.init
    options:
      show_root_heading: true
      show_source: false

::: traceml_ai.integrations.lightning.TraceMLCallback
    options:
      show_root_heading: true
      show_source: false

### RF-DETR

Run an ordinary RF-DETR `model.train()` script with `traceml run train.py` for
automatic attachment. Manual setup needs only `rfdetr.init()` before training;
the integration supplies its specialized callback. Compatible existing setup
is reused. See the [RF-DETR guide](integrations/rfdetr.md) for supported modes.

::: traceml_ai.integrations.rfdetr.init
    options:
      show_root_heading: true
      show_source: false

### MONAI

Run a standard `SupervisedTrainer` script with `traceml run train.py` to
attach `TraceMLHandler` automatically. TraceML reuses compatible manual setup.
For direct launches, call `init()` before building the trainer and pass
`TraceMLHandler()` in `train_handlers`. See the
[MONAI guide](integrations/monai.md) for timing boundaries and limitations.

::: traceml_ai.integrations.monai.init
    options:
      show_root_heading: true
      show_source: false

::: traceml_ai.integrations.monai.TraceMLHandler
    options:
      show_root_heading: true
      show_source: false

### Ray Train

Use `TraceMLTorchTrainer` and its configuration for explicit worker-side
setup. See the [Ray Train guide](integrations/ray.md).

::: traceml_ai.integrations.ray.TraceMLTorchTrainer
    options:
      show_root_heading: true
      show_source: false

::: traceml_ai.integrations.ray.TraceMLRayConfig
    options:
      show_root_heading: true
      show_source: false

## Experiment trackers

Tracker helpers publish TraceML's end-of-run diagnosis into a run you
already own. See the [Weights & Biases guide](integrations/wandb.md) and the
[MLflow guide](integrations/mlflow.md).

::: traceml_ai.integrations.wandb.log_training_report
    options:
      show_root_heading: true
      show_source: false

::: traceml_ai.integrations.mlflow.log_training_report
    options:
      show_root_heading: true
      show_source: false
