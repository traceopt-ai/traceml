# Measuring the PyTorch 2.10 DataLoader slowdown

We ran the same CNN on PyTorch 2.9.1 and 2.10.0 to reproduce
[Y-T-G’s reported DataLoader slowdown](https://github.com/pytorch/pytorch/issues/201936).
We measured training with a background DataLoader switched off and on, then
repeated the experiment with TraceML to inspect the training phases.

With the loader running, median native step time increased from **13.818 ms to
34.784 ms**, taking **2.52 times as long**. With the loader off, both releases
stayed near 10.3 ms. We recorded these results on one AWS `g7e.4xlarge` on
December 4, 2026.

The model trained on a fixed tensor already on the GPU. A separate thread
consumed generated image batches. This setup measures how background loading
affects training while keeping the model’s input fixed. It also tests how
TraceML presents timings when data loading runs separately from training.

## Measured result

Each value is the median of three fresh processes, with the observed minimum
and maximum in brackets. Each process contributes the median of five timed
blocks. The paired ratio divides loader-on by loader-off time within each repeat
before taking the median. The brackets show the variation across the three runs.

| PyTorch | Mode | Loader off (ms/step) | Loader on (ms/step) | Paired on / off |
|---|---|---:|---:|---:|
| 2.9.1 | native | 10.379 [10.327, 10.454] | 13.818 [12.177, 14.181] | 1.331 [1.179, 1.356] |
| 2.9.1 | traced | 11.029 [11.003, 11.041] | 14.977 [13.685, 15.676] | 1.357 [1.244, 1.421] |
| 2.10.0 | native | 10.333 [10.321, 10.437] | 34.784 [34.615, 39.356] | 3.350 [3.333, 3.813] |
| 2.10.0 | traced | 11.028 [10.995, 11.105] | 33.583 [29.480, 39.466] | 3.045 [2.681, 3.554] |

All three native 2.10.0 loader penalties exceeded the full 2.9.1 range. The
slowdown reproduced in every repeat. The **2.52×** result compares releases
with the loader enabled. The **3.350×** paired ratio compares loader on versus
off within 2.10.0.

[evidence.json](evidence.json) contains all 24 process measurements, selected
fields from all 12 TraceML summaries, six comparison verdicts, installed
package lists and source-file hashes. Native runs execute the training script
directly. Traced runs add TraceML to the same workload.

## Workload and environment

| Setting | Recorded configuration |
|---|---|
| Host | AWS `g7e.4xlarge`, one NVIDIA RTX PRO 6000 Blackwell Server Edition |
| CPU | Intel Xeon Platinum 8559C, 16 available CPUs |
| System | Linux 7.0.0-1014-aws, x86-64, Python 3.12.16, NVIDIA driver 595.91.07 |
| PyTorch | Official 2.9.1+cu128 and 2.10.0+cu128 CPython 3.12 wheels, checked by SHA-256 |
| CUDA / cuDNN | CUDA 12.8, cuDNN package 9.10.2.21, loaded runtime 91002 |
| Shared memory | `/dev/shm` on tmpfs, 63 GiB available at start, 4 KiB pages, shared-memory huge pages set to `never` |
| TraceML | Commit `e8fa0c05c51b004049ec832c280691aa4c7efddd` |
| Model | 40 Conv2d–BatchNorm2d–SiLU blocks, FP16 autocast, SGD at 0.001, seed 0 |
| Training input | Fixed random CUDA tensor of shape 16 × 32 × 64 × 64 |
| Background data | Generated uint8 images of shape 3 × 640 × 640, batch 64, 8 workers, prefetch factor 2, pinning off |
| Measurement | 30 warm-up steps, then 5 blocks of 50 steps per process |

The script creates the model and synthetic data locally, following the upstream
reproduction. A background thread consumes and releases CPU
batches while the main thread trains on its fixed GPU tensor. Training starts
after the first background batch arrives. The runner checks that background
batches were drained across the timed blocks and shuts the workers down cleanly.
It does not require progress in every block.

Wall timing synchronizes CUDA at block boundaries and retains the upstream
loop’s `loss.item()` synchronization each step. The matrix contains two releases
× two loader conditions × two tracing modes × three repeats. Repeat two reverses
execution order. Each release uses its own virtual environment and bundled
dependencies, recorded in the evidence file.

## Reproduce

Use x86-64 Linux with glibc 2.28 or newer, one visible NVIDIA GPU, a CUDA
12.8-compatible driver, Python 3.12 with `venv`, and Git. The runner also needs
Bash, `nvidia-smi`, `findmnt`, and `flock`. Allow disk space and network access
for the CUDA wheels. Keep the machine otherwise idle. At least 4 GiB free in
`/dev/shm` is recommended for the prefetched batches.

Install Python 3.12 with
[uv](https://docs.astral.sh/uv/guides/install-python/).

```bash
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv python install 3.12
python3.12 --version
```

From the TraceML repository root:

```bash
cd examples/case_studies/pytorch_dataloader_2_10
bash run.sh --smoke
bash run.sh
```

The smoke check runs only 2.10.0, with five warm-up steps and two blocks of
20 steps. It checks installation, worker progress and summary output. Use the
full run for the release comparison. Environments are reused between invocations.

The runner clears `LD_LIBRARY_PATH` and `LD_PRELOAD` so each environment uses
its wheel’s CUDA libraries. Each process checks the loaded runtime. The recorded
experiment used `env -u LD_LIBRARY_PATH -u LD_PRELOAD bash run.sh`; this cleanup
is now built into the runner. The current scripts retain the measured workload,
report clearer setup errors, and preserve training exceptions if loader
cleanup also fails. The evidence records the original script hashes.
[measured-to-published.patch](measured-to-published.patch) contains all changes
from the measured scripts to the current scripts. Reverse-applying it from the
repository root reconstructs the measured versions for checking against those
hashes. The report verdict describes the ordering of the three observed ratios
per release; it is not a statistical significance test.

Each invocation prints a fresh directory under
`logs/pytorch_dataloader_2_10/runs/`. Open its `report.md` for the result.
`results/` holds wall timings, `traces/` holds TraceML summaries, and
`comparisons/` holds paired reports. Host settings and installed packages are
saved alongside them. Keep that complete directory when moving off the VM.

## What TraceML showed

TraceML recorded 280 steps in each of the 12 traced processes, including warm-up.
The JSON summaries contain forward, backward, optimizer and traced-step timings.

For example, the first loader-on pair retained these averages in
`step_time.global.average`:

| Recorded field | 2.9.1 (ms) | 2.10.0 (ms) |
|---|---:|---:|
| `traced_step_time_ms` | 14.239 | 40.309 |
| `forward_ms` | 5.717 | 17.473 |
| `backward_ms` | 6.328 | 18.659 |
| `optimizer_ms` | 0.472 | 0.598 |

These averages include warm-up. The wall-time medians above cover the timed
blocks after warm-up.

Every summary stored `null` for `input_wait_ms` and `step_time_ms`. TraceML
reported `INCOMPLETE_DATA` for step timing, and all six comparisons returned
`INCONCLUSIVE`. The terminal report hid the timing breakdown. This identifies
a concrete product improvement: display the recorded phase timings alongside
the diagnosis and its missing signals.

The training thread uses its fixed GPU tensor, while background loading runs
separately. Input-wait attribution must account for that overlap. Forward and
backward timings cover elapsed regions, which can include gaps between kernel
launches. A profiler capture can help separate kernel execution from those gaps.

## Scope and follow-up

The result establishes a repeatable slowdown for this synthetic workload on
one host. Its magnitude depends on the hardware and shared-memory settings.
Our run used cuDNN 9.10.2.21. The original reporter used cuDNN 9.27.0.42 and
measured a larger slowdown.

[drisspg’s upstream fix](https://github.com/pytorch/pytorch/pull/207358) releases
the Python GIL during storage cleanup. That investigation also found that
shared-memory huge pages could hide the slowdown. The mechanism is documented
in that upstream investigation. Our experiment measures the released versions.

The next experiment is a comparison against a pinned build containing the fix.
A short CPU/CUDA
[PyTorch Profiler capture](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)
can show launch gaps. Connecting those gaps to the GIL requires thread-level
evidence. The saved results also provide a concrete case for validating
TraceML’s display of partially available timings.
