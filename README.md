<div align="center">

# TraceML

**Diagnose slow PyTorch training. Compare runs and catch performance regressions.**

**Works automatically with:**
[Hugging Face Trainer](https://traceopt-ai.github.io/traceml/user_guide/integrations/huggingface/) ·
[PyTorch Lightning](https://traceopt-ai.github.io/traceml/user_guide/integrations/lightning/) ·
[RF-DETR](https://traceopt-ai.github.io/traceml/user_guide/integrations/rfdetr/) ·
[MONAI SupervisedTrainer](https://traceopt-ai.github.io/traceml/user_guide/integrations/monai/)

**Reports into:**
[Weights & Biases](https://traceopt-ai.github.io/traceml/user_guide/integrations/wandb/) ·
[MLflow](https://traceopt-ai.github.io/traceml/user_guide/integrations/mlflow/)

[![PyPI version](https://img.shields.io/pypi/v/traceml-ai.svg)](https://pypi.org/project/traceml-ai/)
[![CI](https://github.com/traceopt-ai/traceml/actions/workflows/ci.yml/badge.svg)](https://github.com/traceopt-ai/traceml/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](https://github.com/traceopt-ai/traceml/blob/main/LICENSE)
[![GitHub stars](https://badgen.net/github/stars/traceopt-ai/traceml?icon=github)](https://github.com/traceopt-ai/traceml)

[**Quickstart**](#quickstart) ·
[**Integrations**](#integrations) ·
[**Distributed training**](#distributed-training-and-straggler-detection) ·
[**Live telemetry**](#live-telemetry-export) ·
[**Compare runs**](#compare-runs) ·
[**Documentation**](https://traceopt-ai.github.io/traceml/)

⭐ If TraceML helps you find a bottleneck, please
[star the repository](https://github.com/traceopt-ai/traceml).

</div>

TraceML breaks down training-step time, identifies likely bottlenecks,
and saves reports for comparison or CI.

- **Trainer integrations:** automatic setup for supported trainers;
  explicit step instrumentation for custom PyTorch loops.
- **Distributed diagnosis:** compare training step times across ranks
  and identify stragglers across GPUs and nodes.
- **Live telemetry export:** export per-step, per-rank timing and resource
  records from the aggregator to JSONL or a custom backend.

## Quickstart

### 1. Install

If your training framework is already installed:

```bash
pip install traceml-ai
```

### 2. Run your existing script

```diff
- python train.py
+ traceml run train.py
```

For the standard trainer APIs listed above, no script changes are needed.
TraceML prints a diagnosis when training finishes and writes
`final_summary.json` and `final_summary.txt` under `logs/<run-name>/`.

No training script ready? Try the
[interactive demo](https://huggingface.co/spaces/abhinavsriva/traceml-training-diagnosis),
the [Colab example](https://colab.research.google.com/github/traceopt-ai/traceml/blob/main/notebooks/data_loading_bottleneck.ipynb),
or the [RF-DETR sample-data demo](https://traceopt-ai.github.io/traceml/user_guide/integrations/rfdetr/#try-the-example),
which needs no dataset download.

## What you get

The terminal report identifies the likely bottleneck, shows the timing and
resource evidence behind it, and suggests the next investigation.

```text
+----------------------------------------------------------------------------------------------------------------------------------------------------------+
|  TraceML Run Summary                                                                                                                                     |
|  bert_finetune · 1 rank · 1 GPU observed · 256 common steps · 52.4s                                                                                      |
+----------------------------------------------------------------------------------------------------------------------------------------------------------+
|                                                                                                                                                          |
|  Verdict: INPUT-BOUND  (CRITICAL)                                                                                                                        |
|  Why: Input Wait took 64% of Step Time.                                                                                                                  |
|  Next: Increase workers, prefetch, or storage throughput.                                                                                                |
|                                                                                                                                                          |
|  STEP TIMING (Window Average), GPU Clock                      ||  STEP MEMORY: BALANCED                                                                  |
|  Step Time           200.4 ms  100%                           ||                                                                                         |
|  ├─ Input Wait       128.0 ms   64%  ◀  cause                 ||                                                                                         |
|  ├─ Compute           68.0 ms   34%                           ||  avg per-step peak           avg                                                        |
|  │  ├─ Forward        24.0 ms   12%                           ||  Allocated                   2.7 GiB                                                    |
|  │  ├─ Backward       38.0 ms   19%                           ||  Reserved                    3.0 GiB                                                    |
|  │  └─ Optimizer       6.0 ms    3%                           ||                                                                                         |
|  ├─ H2D                0.4 ms   <1%                           ||                                                                                         |
|  └─ Residual           3.6 ms    2%                           ||                                                                                         |
|  DataLoader fetch: 120.0 ms (CPU, supplemental)               ||                                                                                         |
|                                                                                                                                                          |
|  SYSTEM METRICS: LOW GPU UTIL                                 ||  PROCESS METRICS: NORMAL                                                                |
|  Evidence: GPU utilization averaged 24%.                      ||                                                                                         |
|                                                               ||                                                                                         |
|                         avg                                   ||                       avg                                                               |
|  CPU                    18%                                   ||  CPU capacity         14%                                                               |
|  RAM used               5.8 GiB (19%)                         ||  RSS used             2.9 GiB (10%)                                                     |
|  GPU util               24%                                   ||  CUDA allocated       2.7 GiB                                                           |
|  GPU memory/device      3.1 GiB (21%)                         ||  CUDA reserved        3.0 GiB (20%)                                                     |
|  GPU temperature        42C                                   ||                                                                                         |
|  GPU power              58W                                   ||                                                                                         |
|                                                                                                                                                          |
|                                                                                                                                                          |
|  Full evidence: logs/bert_finetune/final_summary.json  (--html-report)                                                                                   |
+----------------------------------------------------------------------------------------------------------------------------------------------------------+
```


## What TraceML diagnoses

| Diagnosis | Where to investigate |
|---|---|
| Input-bound | DataLoader workers, transforms, tokenization, collation, or storage |
| H2D-bound | Pinned memory, non-blocking copies, batch size, or transfer overlap |
| Compute-bound | Model compute, mixed precision, batch size, or deeper profiling |
| Residual-heavy | Logging, checkpointing, validation, CPU stalls, or unobserved work |
| Rank straggler | Rank-local input, data imbalance, node variance, or networking |
| Memory creep | Retained tensors, logging references, or cached activations |

Read [How to Read TraceML Output](https://traceopt-ai.github.io/traceml/user_guide/reading-output/)
for definitions, diagnosis rules, and evidence limits.


## Integrations

For these standard trainer APIs, `traceml run` needs no changes to your script:

| Framework | Training API |
|---|---|
| [Hugging Face Trainer](https://traceopt-ai.github.io/traceml/user_guide/integrations/huggingface/) | `trainer.train()` |
| [PyTorch Lightning](https://traceopt-ai.github.io/traceml/user_guide/integrations/lightning/) | `trainer.fit(...)` |
| [RF-DETR](https://traceopt-ai.github.io/traceml/user_guide/integrations/rfdetr/) | `model.train(...)` |
| [MONAI SupervisedTrainer](https://traceopt-ai.github.io/traceml/user_guide/integrations/monai/) | `trainer.run()` |

### Custom loops and other frameworks

Use the following setup for custom loops and other frameworks:

| Training path | Setup |
|---|---|
| Plain PyTorch or a custom loop | [`traceml.init()` and `trace_step(...)`](https://traceopt-ai.github.io/traceml/user_guide/quickstart/) |
| Hugging Face Accelerate | [Explicit step instrumentation](https://traceopt-ai.github.io/traceml/user_guide/integrations/accelerate/) |
| Ray Train and Ray Data | [TraceML Trainer/config wrappers](https://traceopt-ai.github.io/traceml/user_guide/integrations/ray/) |
| DeepSpeed | [Explicit step instrumentation](https://traceopt-ai.github.io/traceml/user_guide/integrations/deepspeed/) |

<details>
<summary><strong>Plain PyTorch example</strong></summary>

```python
import traceml_ai as traceml

traceml.init(mode="auto")

for batch in dataloader:
    with traceml.trace_step(model):
        optimizer.zero_grad(set_to_none=True)
        outputs = model(batch["x"])
        loss = criterion(outputs, batch["y"])
        loss.backward()
        optimizer.step()
```

Run it with `traceml run train.py`.

</details>

See the [Public API](https://traceopt-ai.github.io/traceml/user_guide/public-api/)
and [integration support matrix](https://traceopt-ai.github.io/traceml/user_guide/integrations/).

### Experiment trackers

TraceML writes its diagnosis into the W&B or MLflow run you already use, so
you can sort and filter runs by bottleneck next to your own metrics.

```python
from traceml_ai.integrations.wandb import log_training_report  # or .mlflow

trainer.train()
log_training_report()
```

| Tracker | What lands in your run |
|---|---|
| [Weights & Biases](https://traceopt-ai.github.io/traceml/user_guide/integrations/wandb/) | The diagnosis card, plus the verdict, step time and input wait as summary fields. `--mode telemetry --exporter wandb` also streams each rank's step time while training runs. |
| [MLflow](https://traceopt-ai.github.io/traceml/user_guide/integrations/mlflow/) | The diagnosis card as an HTML artifact, the verdict as a tag, and step time and input wait as metrics. |

The helper never creates, finishes or logs in to a run. On a problem it
prints one warning instead of raising.

## Distributed training and straggler detection

For scripts already configured for distributed training, replace
`torchrun` with `traceml run`:

```diff
- torchrun --nproc-per-node=4 train.py
+ traceml run train.py --nproc-per-node=4
```

Across machines, run the same command on every node and change only
`--node-rank`. On node 0:

```bash
traceml run train.py \
  --nnodes=2 \
  --node-rank=0 \
  --nproc-per-node=4 \
  --master-addr=node0 \
  --run-name=my-run \
  --logs-dir=/shared/traceml/logs
```

TraceML supports multi-node DDP in summary and telemetry modes.
Node 0 runs the aggregator and collects measurements from all ranks.
All nodes must use a shared logs directory.

In summary mode, TraceML aligns training steps across ranks and
identifies the rank most likely slowing down training:

```text
+----------------------------------------------------------------------------------------------------------------------------------------------------------+
|  TraceML Run Summary                                                                                                                                     |
|  ddp_pretrain · 4/4 ranks · 4 GPUs observed · 2/2 nodes · 250 common steps · 40.1s                                                                       |
+----------------------------------------------------------------------------------------------------------------------------------------------------------+
|                                                                                                                                                          |
|  Verdict: INPUT STRAGGLER  (CRITICAL)                                                                                                                    |
|  Why: R0/N0 waited 254.5 ms for input; R1/N0 waited 3.8 ms for input.                                                                                    |
|  Next: Inspect input wait on the slow rank.                                                                                                              |
|  Scope: N = node · R = global rank · G = GPU index                                                                                                       |
|                                                                                                                                                          |
|  STEP TIMING (Median R1/N0), GPU Clock                        ||  STEP MEMORY: BALANCED · 4/4 ranks                                                      |
|  Step Time           303.7 ms  100%                           ||                                                                                         |
|  ├─ Input Wait         3.8 ms    1%                           ||                                                                                         |
|  ├─ Compute          259.5 ms   85%                           ||  avg per-step peak           median rank avg     worst rank avg                         |
|  │  ├─ Forward        80.0 ms   26%                           ||  Allocated                   7.9 GiB             8.8 GiB, R2/N1                         |
|  │  ├─ Backward      169.5 ms   56%                           ||  Reserved                    8.3 GiB             9.1 GiB, R2/N1                         |
|  │  └─ Optimizer      10.0 ms    3%                           ||                                                                                         |
|  ├─ H2D                1.1 ms   <1%                           ||                                                                                         |
|  └─ Residual          39.3 ms   13%                           ||                                                                                         |
|  DataLoader fetch: 3.7 ms (CPU, supplemental)                 ||                                                                                         |
|                                                                                                                                                          |
|  SYSTEM METRICS: LOW GPU UTIL · 2/2 nodes                     ||  PROCESS METRICS: NORMAL · 4/4 ranks                                                    |
|  Evidence: GPU utilization averaged 14%.                      ||                                                                                         |
|                                                               ||                                                                                         |
|                         median node avg   worst node avg      ||                       median rank avg   worst rank avg                                  |
|  CPU                    18%               26%, N1             ||  CPU capacity         12%               81%, R2/N1                                      |
|  RAM used               14.9 GiB (27%)    19.4 GiB (35%), N1  ||  RSS used             2.9 GiB (10%)     5.0 GiB (17%), R1/N0                            |
|  GPU util               9%                9%, N1              ||  CUDA allocated       2.7 GiB           4.3 GiB, R3/N1                                  |
|  GPU memory/device      4.7 GiB (31%)     6.5 GiB (44%), N1   ||  CUDA reserved        3.0 GiB (20%)     6.3 GiB (43%), R3/N1                            |
|  GPU temperature        58C               70C, N1             ||                                                                                         |
|  GPU power              220W              280W, N1            ||                                                                                         |
|                                                                                                                                                          |
|                                                                                                                                                          |
|  Full evidence: logs/ddp_pretrain/final_summary.json  (--html-report)                                                                                    |
+----------------------------------------------------------------------------------------------------------------------------------------------------------+
```

Distributed GPU comparisons assume homogeneous hardware across ranks. See
[Distributed Training](https://traceopt-ai.github.io/traceml/user_guide/distributed-training/)
for ports and shared storage,
[DDP rank stragglers](https://traceopt-ai.github.io/traceml/guides/ddp-slow-training-rank-straggler/),
[Slurm](https://traceopt-ai.github.io/traceml/user_guide/slurm/), and the
[integration support matrix](https://traceopt-ai.github.io/traceml/user_guide/integrations/#integration-support-matrix)
for framework-specific details, including FSDP.

## Live telemetry export

Export per-step, per-rank timing records from the aggregator while training:

```bash
traceml run --exporter jsonl train.py
```

By default, TraceML writes live step timings to
`logs/<run-name>/aggregator/export/step_time.jsonl`. You can also use a
[custom exporter](https://traceopt-ai.github.io/traceml/developer_guide/export-records/#custom-exporters)
to send selected telemetry directly to your platform.

See [Live Export](https://traceopt-ai.github.io/traceml/user_guide/live-export/)
for available streams, configuration options, and the record schema.

## Compare runs

After changing the DataLoader, batch size, model, or infrastructure, compare two
completed runs:

```bash
traceml compare before/final_summary.json after/final_summary.json
```

```text
+--------------------------------------------------------------------------------------+
|  TraceML Compare                                                                     |
+--------------------------------------------------------------------------------------+
|  A: before_dataloader_fix                                                            |
|  B: after_dataloader_fix                                                             |
|  Primary diagnosis: INPUT-BOUND -> COMPUTE-BOUND (changed)                           |
|                                                                                      |
|  Verdict: IMPROVEMENT                                                                |
|  Why: GPU Step Time decreased by 59.9%.                                              |
+--------------------------------------------------------------------------------------+
```

TraceML keeps the comparison evidence in JSON, text, and Markdown so the result
is easy to review, archive, or use in automation. See
[Compare Runs](https://traceopt-ai.github.io/traceml/user_guide/compare/).

## Performance regression checks

Use the same comparison as a local or CI gate for compatible runs:

```bash
traceml compare \
  logs/reference/final_summary.json \
  logs/candidate/final_summary.json \
  --max-step-time-regression-pct 5 \
  --output compare/reference-vs-candidate
```

TraceML writes JSON, text, and Markdown reports before returning the CI exit
code.
See [Regression Guard](https://traceopt-ai.github.io/traceml/user_guide/regression-guard/)
for comparability requirements and supported environments.

## Featured case studies

| Investigation | Result |
|---|---|
| [LeRobot v3 image-loading regression](examples/case_studies/lerobot_v3_image_regression/README.md) | Reproduce a known input-pipeline regression and see TraceML change from input-bound to compute-bound after the upstream fix. |
| [ResNet-18 input pipeline](examples/case_studies/resnet18_input_bound/README.md) | See an input-bound run become compute-bound after changing only DataLoader settings. |
| [RF-DETR Nano training](examples/case_studies/rfdetr_nano_training/README.md) | Examine single-GPU phase timing and four-GPU DDP scaling on real COCO batches. |
| [RF-DETR release regression](examples/case_studies/rfdetr_input_pipeline_regression/README.md) | Attribute a release-to-release slowdown to input waiting and verify the fixed release. |

[Browse all case studies →](https://traceopt-ai.github.io/traceml/case-studies/)

## Reports and experiment trackers

Summary mode is the default. For live diagnostics in the terminal, use:

```bash
traceml run train.py --mode=cli
```

For the browser dashboard, install the optional dashboard dependencies:

```bash
pip install "traceml-ai[dashboard]"
traceml run train.py --mode=dashboard
```

To try the dashboard without installing anything, run the Docker demo in
dashboard mode and open the published port in a browser:

```bash
docker build -t traceml-demo .
docker run --rm -p 127.0.0.1:8765:8765 traceml-demo \
  traceml run examples/diagnosis/dataloader_bottleneck_demo.py --mode=dashboard --args --scenario slow --epochs 20
```

Open <http://localhost:8765> while the run is still active. `--epochs` sets
how long the demo runs; raise it for more time.

On an NVIDIA host, build the GPU image to see the H2D and GPU memory sections
filled in. The multi-GPU command below also fills in the per-rank sections.
It needs an NVIDIA driver and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
The CPU image above stays the default for a first try.

```bash
docker build -f Dockerfile.gpu -t traceml-demo-gpu .
docker run --rm --gpus all traceml-demo-gpu
```

For several GPUs on one host, run the DDP straggler demo:

```bash
docker run --rm --gpus all traceml-demo-gpu \
  traceml run examples/distributed/ddp_rank_straggler_demo.py --nproc-per-node=2 --mode=summary --args --scenario input-straggler
```

TraceML can also export a self-contained HTML report. To send the diagnosis
to W&B or MLflow, see [Experiment trackers](#experiment-trackers). For every
option, see the
[complete quickstart](https://traceopt-ai.github.io/traceml/user_guide/quickstart/).

## Learn more

- [Documentation](https://traceopt-ai.github.io/traceml/)
- [Examples](https://github.com/traceopt-ai/traceml/blob/main/examples/README.md)
- [Troubleshoot slow training](https://traceopt-ai.github.io/traceml/guides/slow-pytorch-training/)
- [Integration support matrix](https://traceopt-ai.github.io/traceml/user_guide/integrations/)
- [FAQ](https://traceopt-ai.github.io/traceml/user_guide/faq/)

## Community

Questions, contributions, and real-world slowdown reports are welcome:

- [Open an issue](https://github.com/traceopt-ai/traceml/issues)
- [Contributing guide](https://github.com/traceopt-ai/traceml/blob/main/CONTRIBUTING.md)
- [Discord](https://discord.gg/rY3EQguZAN)
- [Security policy](https://github.com/traceopt-ai/traceml/blob/main/SECURITY.md)

## License

Apache 2.0. See [LICENSE](https://github.com/traceopt-ai/traceml/blob/main/LICENSE).
