# Qwen3.5-9B LoRA SFT on ChartQA

One file: [`train.py`](train.py). Read it in order: settings, data, model/LoRA,
Trainer configuration, training, validation. The
[experiment plan](../../../VLM_SFT_EXPERIMENT_PLAN.md) defines the comparison.

## Setup and CPU check

Use a dedicated environment. Install a matching Torch/torchvision build for
your platform first; the local check uses Torch 2.12.1 / torchvision 0.27.1.

```bash
python -m pip install -r examples/workloads/qwen3_5_9b_chartqa/requirements.txt
export HF_HOME="$PWD/data/vlm-hf-cache"
python examples/workloads/qwen3_5_9b_chartqa/train.py --check-data
```

This downloads the pinned processor and validation split (about 50 MB), checks
eight real examples, and exits. No model weights or GPU are needed. Images and
questions form the prompt; only the answer and its termination tokens are
supervised. Training uses the same formatter and native TRL collator.

## First GPU run

On one L40S, install this stack and the TraceML checkout. Check one visible GPU
and BF16 support. Training will cache about 845 MB of train data plus the model
weights. Use a fresh output directory for each run.

```bash
python examples/workloads/qwen3_5_9b_chartqa/train.py \
  --max-steps 3 --skip-eval --output logs/qwen3_5_9b_chartqa/fit
```

Check finite loss, adapter gradients and peak memory. Then run the same file
with the existing TraceML launcher and verify its phase measurements:

```bash
traceml run examples/workloads/qwen3_5_9b_chartqa/train.py \
  --mode=summary --run-name chartqa_baseline_1 --args \
  --max-steps 220 --skip-eval \
  --output logs/qwen3_5_9b_chartqa/baseline_1
```

Repeat unchanged baselines, investigate the measured bottleneck, and change
one setting at a time. Options: `--num-workers`, `--batch-size`,
`--gradient-accumulation-steps`, `--no-gradient-checkpointing`, `--seed`.
Keep batch size times accumulation fixed across comparisons.

## Full training and evaluation

```bash
python examples/workloads/qwen3_5_9b_chartqa/train.py \
  --output logs/qwen3_5_9b_chartqa/baseline_full
```

The default is one full train epoch followed by loss evaluation on `val`.
It saves the adapter/processor, resolved configuration, versions, runtime and
peak allocated GPU memory. `--skip-eval` is for screening; `--max-steps`
overrides the one-epoch default. Validation loss is a sanity check: generated
answers and ChartQA relaxed accuracy are still required before claiming that
quality is preserved. No GPU fit, performance or quality result is established
by the local CPU check.

Trainer runtime covers the training loop, including warmup; it is not a
post-warmup measurement or total setup/evaluation/save time. TraceML's aggregate
comparison excludes only its built-in startup window, not our full warmup.
Use matching intervals and work for screening; final native whole-epoch runs
are the main wall-time comparison. Keep raw results in ignored `logs/`.

Developer checks (no downloads):

```bash
python -m pytest -q tests/integrations/test_chartqa_workload.py
```

Locally validated on 2026-12-07: the real CPU check passed for eight validation
images and the three formatter tests passed. GPU training remains untested.
