#!/usr/bin/env bash
set -euo pipefail

usage() { echo "Usage: bash run.sh [--smoke]"; }
die() { echo "Error: $*" >&2; exit 1; }

releases=(2.9.1 2.10.0)
repeats=3
case "$#:${1:-}" in
  0:) ;;
  1:--smoke) releases=(2.10.0); repeats=1 ;;
  1:--help|1:-h) usage; exit 0 ;;
  *) usage >&2; exit 2 ;;
esac

[[ "$(uname -sm)" == "Linux x86_64" ]] || die "use an x86-64 Linux VM with a CUDA GPU"
command -v python3.12 >/dev/null || die "python3.12 is required for the pinned wheels. See the Python installation commands in README.md."
for tool in git nvidia-smi findmnt flock; do
  command -v "$tool" >/dev/null || die "$tool is required"
done
export LC_ALL=C
# Use the CUDA libraries installed with each pinned PyTorch wheel.
unset PYTHONPATH LD_LIBRARY_PATH LD_PRELOAD
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
nvidia-smi --query-gpu=name --format=csv,noheader >/dev/null || die "NVIDIA driver unavailable"
shm_free=$(df -B1 --output=avail /dev/shm | tail -1)
(( shm_free > 64*3*640*640 )) || die "/dev/shm cannot hold one 75 MiB batch"
if (( shm_free < 4*1024*1024*1024 )); then
  echo "Available /dev/shm is below the recommended 4 GiB. Eight workers can prefetch 16 batches." >&2
fi

case_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(git -C "$case_dir" rev-parse --show-toplevel)
state="$repo_root/logs/pytorch_dataloader_2_10"
mkdir -p "$state/venvs" "$state/runs"
exec 9>"$state/runner.lock"
flock -n 9 || die "another copy of this experiment is running in this checkout"
out=$(mktemp -d "$state/runs/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
mkdir -p "$out"/{results,traces,comparisons}
echo "Run directory: $out"

trace_commit=e8fa0c05c51b004049ec832c280691aa4c7efddd
workload="$case_dir/reproduce.py"
{
  echo "Case checkout: $(git -C "$repo_root" rev-parse HEAD)"
  echo "TraceML commit: $trace_commit"
  sha256sum "$workload" "$case_dir/run.sh"
  uname -srm
  python3.12 --version
  lscpu | sed -n '/^Model name:/p'
  echo "Available CPUs: $(nproc)"
  echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
  echo "Library search uses wheel defaults. LD_LIBRARY_PATH and LD_PRELOAD are unset."
  nvidia-smi --query-gpu=name,driver_version --format=csv
  echo "Page size: $(getconf PAGESIZE)"
  findmnt -T /dev/shm -o TARGET,FSTYPE,OPTIONS
  df -h /dev/shm
  if [[ -r /sys/kernel/mm/transparent_hugepage/shmem_enabled ]]; then
    cat /sys/kernel/mm/transparent_hugepage/shmem_enabled
  fi
} | tee "$out/host.txt"

prepare() {
  local release=$1 env_dir="$state/venvs/$1" hash wheel
  case "$release" in
    2.9.1) hash=7cb4018f4ce68b61fd3ef87dc1c4ca520731c7b5b200e360ad47b612d7844063 ;;
    2.10.0) hash=628e89bd5110ced7debee2a57c69959725b7fbc64eab81a39dd70e46c7e28ba5 ;;
  esac
  wheel="https://download.pytorch.org/whl/cu128/torch-${release}%2Bcu128-cp312-cp312-manylinux_2_28_x86_64.whl"
  [[ -x "$env_dir/bin/python" ]] || python3.12 -m venv "$env_dir"
  "$env_dir/bin/python" -m pip install --disable-pip-version-check \
    "torch @ $wheel#sha256=$hash" \
    "traceml-ai @ git+https://github.com/traceopt-ai/traceml.git@$trace_commit"
  "$env_dir/bin/python" -m pip check
  "$env_dir/bin/python" -m pip freeze --all >"$out/packages-$release.txt"
}

run_one() {
  local repeat=$1 release=$2 mode=$3 condition=$4
  local name="r$repeat-$release-$mode-$condition" bin="$state/venvs/$release/bin"
  local args=(run "$condition" --release "$release" --output "$out/results/$name.json")
  if (( repeats == 1 )); then args+=(--smoke); fi
  echo "Running $name"
  if [[ "$mode" == traced ]]; then
    PATH="$bin:$PATH" "$bin/traceml" run --mode summary \
      --logs-dir "$out/traces" --run-name "$name" "$workload" --args "${args[@]}" --trace
    [[ -s "$out/traces/$name/final_summary.json" ]] || die "$name produced no TraceML summary"
  else
    "$bin/python" "$workload" "${args[@]}"
  fi
}

compare_pair() {
  "$state/venvs/2.10.0/bin/traceml" compare \
    "$out/traces/$2/final_summary.json" "$out/traces/$3/final_summary.json" \
    --output "$out/comparisons/$1"
}

for release in "${releases[@]}"; do prepare "$release"; done
for ((repeat=1; repeat<=repeats; repeat++)); do
  order=("${releases[@]}")
  conditions=(none loader)
  modes=(native traced)
  if (( repeat % 2 == 0 )); then
    order=(2.10.0 2.9.1)
    conditions=(loader none)
    modes=(traced native)
  fi
  for release in "${order[@]}"; do
    for condition in "${conditions[@]}"; do
      for mode in "${modes[@]}"; do
        run_one "$repeat" "$release" "$mode" "$condition"
      done
    done
  done
  if (( repeats == 1 )); then
    compare_pair smoke r1-2.10.0-traced-none r1-2.10.0-traced-loader
  else
    for condition in none loader; do
      compare_pair "r$repeat-$condition" "r$repeat-2.9.1-traced-$condition" "r$repeat-2.10.0-traced-$condition"
    done
  fi
done

"$state/venvs/2.10.0/bin/python" "$workload" report "$out" "$@" >"$out/report.tmp"
mv "$out/report.tmp" "$out/report.md"
cat "$out/report.md"
