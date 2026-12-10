#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ( $1 != workers && $1 != full ) ]]; then
  echo "Usage: bash run.sh workers|full" >&2
  exit 2
fi

cd "$(dirname "$0")/../../.."
workload=examples/workloads/qwen3_5_9b_chartqa
mkdir -p logs
out=$(mktemp -d "$PWD/logs/chartqa-$1.XXXXXX")
echo "Results: $out"

trace() {
  local name=$1 script=$2
  shift 2
  traceml run "$workload/$script" --mode summary --nproc-per-node 1 \
    --logs-dir "$out/traces" --run-name "$name" --history-retention 4h \
    --args --output "$out/$name" "$@"
}

if [[ $1 == workers ]]; then
  shared=(--batch-size 4 --gradient-accumulation-steps 2
          --no-gradient-checkpointing --max-steps 220 --skip-eval)
  trace baseline train.py "${shared[@]}" --num-workers 0
  trace candidate train.py "${shared[@]}" --num-workers 2
else
  trace baseline train.py --batch-size 8 --gradient-accumulation-steps 1 \
    --num-workers 0 --skip-eval
  trace candidate train.py --batch-size 4 --gradient-accumulation-steps 2 \
    --no-gradient-checkpointing --num-workers 2 --liger --skip-eval
  for run in baseline candidate; do
    trace "${run}_val" evaluate.py --training-dir "$out/$run" --split val
  done
fi

traceml compare "$out/traces/baseline/final_summary.json" \
  "$out/traces/candidate/final_summary.json" --output "$out/compare"

python - "$out" "$1" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
times = []
for run in ("baseline", "candidate"):
    metrics = json.loads((root / run / "train_results.json").read_text())
    if sys.argv[2] == "workers":
        seconds = metrics["post_warmup_seconds"]
        print(f"{run}: {seconds:.3f} s for updates 21–220")
    else:
        seconds = metrics["train_runtime"]
        evaluation = json.loads((root / f"{run}_val/eval_results.json").read_text())
        score = evaluation["scores"]["overall"]
        print(f"{run}: {seconds / 60:.2f} min training, "
              f"{score['correct']}/{score['count']} validation answers correct")
    times.append(seconds)
print(f"Time reduction: {100 * (1 - times[1] / times[0]):.2f}%")
PY
echo "Comparison: $out/compare.txt"
