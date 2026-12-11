# A faster ChartQA fine-tune on one RTX PRO 6000 Blackwell

One epoch of Qwen3.5-9B LoRA training went from **93.02 to 51.92 minutes**
(**44.19% less training time**). The baseline and final adapters each answered
**1,666 of 1,920** validation questions correctly.

## Run it

**1. Install.** From the repository root, use Linux with one visible RTX PRO
6000 Blackwell Server Edition and a CUDA-enabled PyTorch environment. We used
Python 3.13, torch 2.13.0+cu130 and torchvision 0.28.0+cu130. The first run
downloads the model, ChartQA and kernels from Hugging Face.

```bash
python -m pip install -e . -r examples/workloads/qwen3_5_9b_chartqa/requirements.txt
```

**2. Compare loader workers.** This runs 220 updates with zero workers, then
220 with two. It prints the wall time for updates 21–220 in each run. Repeat
the command for another pair.

```bash
bash examples/case_studies/qwen3_5_9b_chartqa/run.sh workers
```

**3. Compare full epochs.** This command also works on its own after setup.
It trains both recipes, scores each adapter and prints training time and
correct answers. Allow about three hours on this GPU plus download time.

```bash
bash examples/case_studies/qwen3_5_9b_chartqa/run.sh full
```

Both commands use TraceML and print a fresh results directory under `logs/`.
Open `compare.txt` for the training phases. Full runs also save predictions
and `eval_results.json` in `baseline_val/` and `candidate_val/`.

## What we measured

All three recipes used the 28,299 training examples, an effective batch of
eight and seed 42. Training time includes warmup and excludes model loading,
adapter saving and validation.

These runs used the experimental HF forward timer on
`dev/abhinav/vlm-sft-opt` at `cf1daa125`. We expect the same optimization
trend on `version_0.5.3`, where exact runtimes and phase timings are unverified.

The full-epoch comparison uses one seed with TraceML enabled. Additional
seeds, matched full-epoch runs with TraceML off, and test-split evaluation
remain open.

| Recipe | Microbatch × accumulation | Checkpointing | Workers | Liger | Training | Correct / 1,920 |
|---|---|---|---:|---|---:|---:|
| Baseline | 8 × 1 | On | 0 | Off | 93.02 min | 1,666 |
| Smaller batch, checkpointing off | 4 × 2 | Off | 0 | Off | 58.06 min | 1,662 |
| Final | 4 × 2 | Off | 2 | On | 51.92 min | 1,666 |

Peak allocated GPU memory rose from 26.71 to 66.15 GiB. Peak reserved memory
rose from 31.58 to 90.25 GiB. These figures are maxima of the per-step
allocator peaks retained in TraceML telemetry.

An earlier baseline took 93.05 minutes and scored 1,668. All quality results
use the same seed.

**Batch size and checkpointing.** Batch eight with checkpointing off passed
a three-update check, then ran out of memory after 25 updates in a longer
run. With checkpointing on, moving from 8 × 1 to 4 × 2 cut a 200-update window
from 322.85 to 261.09 seconds. Disabling checkpointing at 4 × 2 cut it to 197.35.

**Why we tried workers.** TraceML reported `BALANCED`, but its breakdown showed
89.87 ms of input wait per update. Two loader workers cut that to 0.13 ms on
our four-core host. Forward and backward each changed by less than 1 ms in the
first pair. These phase averages start at update 2.

| Short experiment | Wall time for updates 21–220 |
|---|---|
| 0 → 2 workers | 197.582 → 181.315 s, medians of three runs each. **8.23% less time.** |
| 4 workers | 180.899 s in one run. Two workers took 180.752 s in the first pair. |
| Batch 2 × accumulation 4 | 185.096 s in one run, 2.09% longer than the 4 × 2 two-worker median. |
| Liger layer kernels | 178.977 s median over three runs, 1.29% less than the two-worker control with the same loss. |
| `torch.compile`, zero workers | 197.35 s eager, 174.10 s cold, 171.43 s with cache reuse. Including startup, the 220-update runs took 219.35, 652.96 and 410.11 s respectively. |

[Training code and ChartQA scoring method](../../workloads/qwen3_5_9b_chartqa/)
