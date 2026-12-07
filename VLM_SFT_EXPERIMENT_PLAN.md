# Experiment 1: Qwen3.5-9B LoRA SFT on ChartQA

Goal: test whether changing training settings cuts native training wall time
by at least 20% for the same work, with acceptable held-out quality.
This is a hypothesis; a negative result is valid.

## Workload

- Native TRL `SFTTrainer`, Qwen3.5-9B, BF16 language-model LoRA; vision frozen.
- Full ChartQA train split: 28,299 question-answer records. Validate on all
  1,920 `val` records; reserve the 2,500 `test` records for the final check.
- One AWS L40S 48 GB (`g6e.4xlarge`). Fit and CUDA compatibility remain untested.
- Model/data revisions are fixed in the one implementation,
  [`train.py`](examples/workloads/qwen3_5_9b_chartqa/train.py).
- Branch: `dev/abhinav/vlm-sft-opt`, based on TraceML 0.5.3 at
  `4dcaa4f8cdd512081e9ceb2f788eeb125b912edf`.

## Workflow

1. **Check locally.** Install isolated dependencies and run `--check-data`.
   It checks eight real validation examples without model weights.
2. **Check on GPU.** Confirm region, price/quota, one visible L40S and the exact
   CUDA/software/backend. Run three native updates. Verify finite loss,
   language-only adapter gradients, frozen vision weights and peak memory.
   Repeat with TraceML and verify phase timing and normal finalization.
3. **Measure the baseline.** Start with 220 updates: initially exclude the
   first 20, and use at least 100 stable completed updates. Extend warmup or
   runtime if necessary. Repeat three times and report individual times.
4. **Try a measured change.** Test at most three initial candidates, such as
   workers, physical batch/accumulation, or checkpointing. Change one factor
   at a time; physical batch and accumulation are one coupled factor. Repeat
   retained configurations three times, then check winning combinations.
5. **Validate and publish.** Run baseline/finalist on the full train split,
   with equal exposure and the same evaluation. Check the gain in repeated
   native runs with TraceML off. Publish configuration/code differences, raw
   measurements, quality, memory, neutral results and failed attempts.

## Comparison rules

Keep data order, seeds, effective batch, learning-rate schedule, image policy
and targets fixed. Reset model/adapter/optimizer state for every run. Do not
reduce resolution, truncate answers, use fewer examples or weaken the baseline
to obtain a gain. Include cache-construction cost if caching is the change.

Steady-window timing must include fetching/processing the next input group
through completion of the final GPU update, with synchronization only at window
boundaries. Native Trainer runtime and TraceML's aggregate summary have
different warmup boundaries; neither alone supplies that window. Count consumed
examples and real targets/visual tokens, not padded capacity or prefetched
batches. GPU screening must verify these boundaries before speed claims.

Final wall time is the complete native training loop for equal exposure;
report setup, preprocessing, evaluation and save costs separately. Alternate
baseline/candidate order and report every repeat, median and range.

Before quality comparisons, implement generated-answer ChartQA relaxed
accuracy, verify the scorer against the benchmark and freeze generation
settings. Current `train.py` evaluates held-out loss only. Proposed acceptance:
at most 1 absolute percentage point reduction over three paired training seeds;
if uncertainty obscures that margin, quality is inconclusive. Report human and
machine subsets. Similar loss alone does not establish preserved quality.

## Current status

One training file replaces the separate preparation/analysis design. The CPU
check passed on eight real validation images; three formatter tests passed.
GPU training remains untested. The next task is the short GPU compatibility
run, not a large optimization sweep. No AWS machine has been started.

No AST work, automatic optimizer, platform, RL or larger model in this test.
This public workload validates the method; adoption requires separate real-team
audits and evidence that teams use the changes.

Commands are in the [workload README](examples/workloads/qwen3_5_9b_chartqa/README.md).
References: [model](https://huggingface.co/Qwen/Qwen3.5-9B),
[dataset](https://huggingface.co/datasets/HuggingFaceM4/ChartQA),
[TRL VLM training](https://huggingface.co/docs/trl/sft_trainer#training-vision-language-models),
[ChartQA benchmark](https://github.com/vis-nlp/ChartQA).
