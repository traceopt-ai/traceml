# Qwen3.5-9B LoRA SFT on ChartQA

Two files: [`train.py`](train.py) for training and [`evaluate.py`](evaluate.py)
for generated-answer accuracy. Read training in order: settings, data,
model/LoRA, Trainer configuration, training, validation loss. The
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

`--torch-compile` opts into Trainer's Inductor/default compilation mode; it is
off unless requested. Screen it as a separate factor on the current candidate.
The script preserves the existing CUDA matmul/cuDNN TF32 policy across Trainer
configuration, which can otherwise enable TF32 when compilation is selected;
the actual backend flags are recorded in `run.json`.
Report total runtime including compilation, shape-triggered recompilations,
memory, and stable-window timing if one is reached. A fixed 20-update warmup
does not guarantee compilation has settled. Use `--history-retention 4h` on
new long TraceML launcher commands before `--args`; the default SQLite history
retention is 30 minutes. Manual CUDA Graph capture is a separate later test.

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

For the current Blackwell experiment, the baseline is batch 8 / accumulation
1 with checkpointing enabled; the screened candidate is batch 4 / accumulation
2 with `--no-gradient-checkpointing`. Both process eight examples per update.
Omit `--max-steps` for a full epoch. Use fresh output directories and retain
the pinned data, image policy, seeds, and learning schedule.

## Generated-answer evaluation

Run the same evaluator on each saved training directory:

```bash
python examples/workloads/qwen3_5_9b_chartqa/evaluate.py \
  --training-dir logs/qwen3_5_9b_chartqa/baseline_full \
  --split val --output logs/qwen3_5_9b_chartqa/baseline_full_accuracy
```

It loads the saved adapter and processor, checks the recorded model/data
revisions, and evaluates **all 1,920 validation questions**. `--split test`
evaluates all 2,500 test questions; reserve it for frozen configurations.
There is no sample-limit option. Predictions are generated one example at a
time in BF16/SDPA, with greedy decoding, thinking disabled, a 256-new-token
cap, and compilation disabled. Prompts match training and contain no reference
answer. The cap and all generation settings are identical for both adapters.

The metric follows [ChartQA §5.1](https://aclanthology.org/2022.findings-acl.177.pdf):
5% relative numeric tolerance, otherwise exact text match. The versioned policy
trims surrounding whitespace and lowercases text; numeric percentages are
converted to fractions and zero requires exact numeric zero. It does not
remove units/punctuation, extract an answer from an explanation, or use a
model judge. Normalization is explicit so scores are not silently changed
after inspecting results.

The score function was checked against the pinned EvalScope 1.15.1 ChartQA
implementation (120 numeric/text cases, including zero and percentages).
Floating-point boundary behavior follows that implementation. Our prompt
matches training instead of adding EvalScope's `ANSWER:` instruction or answer
extraction; absolute scores should be interpreted with this recorded protocol.

Outputs are `predictions.jsonl`, `evaluation_config.json`, and
`eval_results.json`. They include per-question references/answers/scores,
image hashes, overall/human/machine accuracy, capped-generation counts,
adapter/evaluator hashes, training/generation settings, and versions. An error
stops evaluation; final metrics are written only after the complete split.
Interrupted predictions remain as evidence; restarting needs a fresh output.

The saved 220-update adapters can check the pipeline and interim quality on
the complete validation split. Publication claims still require equal-exposure
full training and paired-seed quality comparisons as specified in the plan.

Trainer runtime covers the training loop, including warmup; it is not a
post-warmup measurement or total setup/evaluation/save time. TraceML's aggregate
comparison excludes only its built-in startup window, not our full warmup.
Use matching intervals and work for screening; final native whole-epoch runs
are the main wall-time comparison. Keep raw results in ignored `logs/`.

Developer checks (no downloads):

```bash
python -m pytest -q tests/integrations/test_chartqa_workload.py tests/integrations/test_chartqa_evaluation.py
```

On 2026-12-09, scorer boundary/reference-leakage checks passed locally, and
two cached real validation prompts matched the masked training prompts exactly
(TRL 1.19.0 / Transformers 5.25.0). The user subsequently completed GPU
generation on all 1,920 validation questions for each 220-update adapter:
baseline 85.73%, candidate 85.57%, with no capped generations. Full-training
quality and paired-seed validation remain outstanding.
Current training measurements are recorded in the local experiment log;
earlier CPU checks alone do not establish training speed or quality.
