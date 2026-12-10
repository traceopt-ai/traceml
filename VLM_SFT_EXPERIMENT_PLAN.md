# Experiment 1: Qwen3.5-9B LoRA SFT on ChartQA

Goal: test whether changing training settings cuts native training wall time
by at least 20% for the same work, with acceptable held-out quality.
This is a hypothesis; a negative result is valid.

## Workload

- Native TRL `SFTTrainer`, Qwen3.5-9B, BF16 language-model LoRA; vision frozen.
- Full ChartQA train split: 28,299 question-answer records. Validate on all
  1,920 `val` records; reserve the 2,500 `test` records for the final check.
- Current runs: one AWS RTX PRO 6000 Blackwell Server Edition (96 GB class).
  The original L40S 48 GB target was replaced; results are hardware-specific.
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

Generated-answer scoring is in `examples/workloads/qwen3_5_9b_chartqa/evaluate.py`;
`train.py` evaluates held-out loss only. The evaluator's full-split generation
and explicit scoring protocol are documented in the workload README. Scorer
boundary checks and real CPU prompt checks pass; the user has completed full
validation-split GPU generation for both 220-update adapters. Keep generation
and scoring settings frozen before comparisons.
Proposed acceptance:
at most 1 absolute percentage point reduction over three paired training seeds;
if uncertainty obscures that margin, quality is inconclusive. Report human and
machine subsets. Similar loss alone does not establish preserved quality.

## Current status

The first final full pair completed at
`/home/ec2-user/chartqa-full-20261209-192514`: baseline 93.02 min,
86.7708% validation; optimized 58.06 min, 86.5625%. Both report epoch 1.0
and 13,804,873 tokens. Exact remote JSON comparison gives 37.58% less training
time and -0.2083 percentage points (four fewer correct answers out of 1920).
The baseline's batch 8 / accumulation 1 / checkpointing ON / workers 0 match
the resolved TRL 1.19.0 defaults, verified in the matching local environment.
The complete workload still has explicit LoRA, data, precision and schedule
settings; describe it as a default-matching configuration for those controls,
not a wholly untouched TRL script or evidence that default training is broken.
This establishes a full-training speed-up for one instrumented pair; it does
not establish quality noninferiority or repeated native full-job savings.
User's SQLite coverage check confirmed both baseline_42 and optimized_42
have 3538 distinct steps, spanning 1–3538: complete retained step coverage.
The full-pair directory is now available locally under
`logs/qwen3_5_9b_chartqa/experiment-20261209/chartqa-full-20261209-192514`.
Both metrics JSONs and both 1920-row prediction files parsed. Both SQLite
quick checks passed, and the complete 3538-step ranges were verified locally.
Both adapter weight files are present. Exact training times are 5581.2119 s
and 3483.891 s. Further evidence analysis, remaining paired seeds, native
whole-epoch checks and final test evaluation remain pending. No new GPU run
is needed tonight; the first full pair is complete and backed up locally.
Testing more workers is optional further optimization, not a prerequisite
for reviewing this result.

Local trace review and TraceML compare are complete; see
`logs/qwen3_5_9b_chartqa/experiment-20261209/analysis/REVIEW.md`. The speed-up
persists across the epoch; backward is the largest measured change. Input
wait stays near 89 ms, with its share increasing from 5.7% to 9.0% as compute
gets faster. Compare reports MIXED because peak reserved memory rises from
30.9 to 81.2 GiB. Per-step CSV and PNG/SVG/PDF plots are saved beside the review.

Training is operational. Three native 200-update measurement windows gave
a 320.033 s baseline median (batch 8 / accumulation 1, checkpointing on) and
198.972 s candidate median (batch 4 / accumulation 2, checkpointing off):
37.83% less time. Native peak allocated memory increased from 25.20 to
62.07 GiB. Batch 8 with checkpointing off failed with CUDA OOM. These are
short-run screening results. The full-pair result above now confirms training
feasibility and equal reported token exposure; deeper work-accounting and
quality-preservation validation remain outstanding.

Interim validation on all 1920 questions: baseline 85.73%, candidate 85.57%
(-0.16 percentage points), with no capped generations. This is one seed at
220 updates, not a final quality-preservation result.

Next, per the user's requested scope: screen torch.compile on the current
batch-4/accumulation-2/checkpointing-off candidate before choosing the final
full optimized run. The first full baseline has completed: training 5583.1258 s
(93.05 minutes), validation 86.875% overall (1668/1920), no capped generations.
Its runtime/adapter/quality remain valid. The database query confirmed only
1149 steps remain (2390–3538); steps 1–2389 were pruned because the command
omitted a retention override. The opt-in `--torch-compile` flag (standard
Inductor/default mode, off by default) has now been copied and tested on EC2.
Both 220-update pilots completed. Cold: total training 652.961 s, synchronized
updates 21–220 window 174.103 s. With the same cache directory: total 410.106 s,
window 171.435 s. The matching uncompiled traced window was 197.352 s:
13.13% less window time for the second compiled run, but its total is still
approximately 87% higher than the uncompiled 219.3 s trial. Cache reuse reduced
total runtime by 37.19%; actual cache-hit coverage remains uninspected.
The native compiled control with the same settings/cache directory and
measurement wrapper completed without the TraceML launcher: rounded runtime
711.8 s. The log shows varying image-feature/sequence lengths triggering
get_placeholder_mask recompilations and hitting that function's limit (8).
Substantial early overhead therefore also occurs without TraceML. Different
compiled graphs/cache reuse prevent treating the native/traced total difference
as instrumentation overhead. Exact native results: 711.761 s total and
176.377 s for updates 21–220, 11.36% less window time than the native eager
candidate median of 198.972 s. No SDK code was changed. Generated-answer
quality for the compiled adapter and warm native cache behavior remain
untested. Full-epoch compilation benefit is not established by these trials.
Recommendation for the first case study: stop compile screening, document
this tradeoff, and freeze batch 4 / accumulation 2 / checkpointing OFF WITHOUT
compilation for the full comparison. The measured 37.83% native improvement
remains a short-window result, pending full candidate training and quality.
This does not rule out compilation for longer or cache-warm jobs.
Do not assume the first 20 updates remove all compilation costs. CUDA Graph capture is a
separate possible ablation. Freeze the selected configuration, then run the
final full pair with complete retained traces: repeat the full baseline
because its first trace is incomplete, and run the selected candidate, using
fresh output directories and 4h retention for both. Then complete remaining
paired seeds/native whole-epoch checks and the final frozen test.

TraceML summary runs store SQLite at `<logs-dir>/<run-name>/aggregator/telemetry`
and final JSON beside the run artifacts. This history defaults to 30 minutes;
new long runs should use `--history-retention 4h` before `--args`. The earlier
full-baseline command omitted that setting. It remains a training/quality
reference, but its retained trace history is confirmed partial. A fresh
full-baseline run is required for complete per-step evidence after screening.
Copy completed artifacts from EC2 to the Mac separately.

No AST work, automatic optimizer, platform, RL or larger model in this test.
This public workload validates the method; adoption requires separate real-team
audits and evidence that teams use the changes.

Commands are in the [workload README](examples/workloads/qwen3_5_9b_chartqa/README.md).
References: [model](https://huggingface.co/Qwen/Qwen3.5-9B),
[dataset](https://huggingface.co/datasets/HuggingFaceM4/ChartQA),
[TRL VLM training](https://huggingface.co/docs/trl/sft_trainer#training-vision-language-models),
[ChartQA benchmark](https://github.com/vis-nlp/ChartQA).
