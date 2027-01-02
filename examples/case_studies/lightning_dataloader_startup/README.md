# DataLoader startup under PyTorch Lightning

With four workers that restart every epoch, starting them took about 10 seconds
per epoch and 35% of the training time. TraceML did not count that time: it
reported 1% input wait and a COMPUTE-BOUND verdict. Keeping the workers alive
removed the delay from every epoch after the first.

The size of the delay depends on how Python starts the workers. It was about 10
seconds with `forkserver`, the default on Linux from Python 3.14, and about 0.05
seconds with `fork`, the earlier default. With `forkserver` it also depends on
the script: see [When the delay appears](#when-the-delay-appears).

This answers [issue #833](https://github.com/traceopt-ai/traceml/issues/833).

## Result

ResNet-18 on Imagenette for five epochs of 147 steps, batch size 64. Each run
was done twice, except D. Both values are shown as first / second run.

| Run | `num_workers` | `persistent_workers` | Start method | Create iterator, epoch 1 | Create iterator, later epochs | Epoch 1 | Later epochs |
|---|---:|---|---|---:|---:|---:|---:|
| A | 0 | False | none | 0.0 / 0.0 s | 0.0 / 0.0 s | 65.8 / 72.7 s | 64.2 / 71.7 s |
| B | 4 | False | forkserver | 11.2 / 11.3 s | 10.4 / 9.9 s | 33.2 / 33.1 s | 29.5 / 30.2 s |
| C | 4 | True | forkserver | 11.3 / 10.7 s | 0.0 / 0.0 s | 31.8 / 30.6 s | 18.6 / 18.8 s |
| D | 4 | False | fork | 0.04 s | 0.05 s | 21.2 s | 20.1 s |

Later epochs are the median of epochs 2 to 5.

| Run | First fetch, epoch 1 | First fetch, later epochs | Median of other fetches | TraceML fetch total | Independent fetch total | Iterator creation total |
|---|---:|---:|---:|---:|---:|---:|
| A | 0.57 / 0.50 s | 0.27 / 0.21 s | 381 / 428 ms | 290.1 / 319.6 s | 290.3 / 320.1 s | 0.0 / 0.0 s |
| B | 0.24 / 0.20 s | 0.26 / 0.23 s | 2.2 / 1.9 ms | 2.8 / 2.5 s | 2.9 / 2.6 s | 55.1 / 52.3 s |
| C | 0.24 / 0.22 s | 0.18 / 0.18 s | 2.1 / 2.1 ms | 2.5 / 2.4 s | 2.6 / 2.5 s | 11.3 / 10.7 s |
| D | 0.27 s | 0.19 s | 2.0 ms | 2.4 s | 2.5 s | 0.3 s |

## Answers

**How much time is spent starting workers?** About 10 to 11 seconds for four
workers with `forkserver` in this script. PyTorch starts them one after another,
and each one imports PyTorch again. The training process waits for that.

**Does keeping workers alive reduce the delay between epochs?** Yes. Later
epochs in run C took 19 seconds, against 30 in run B.

**How much of the delay does TraceML capture?** All of the fetch time, to within
1%, in run A, and within 0.2 seconds in total in the others. None of the
iterator creation time.

**Is any significant time unaccounted for?** Yes, iterator creation. The patched
`DataLoader.__iter__` calls the original one before its first timed region, so
worker startup falls between two steps. In run B it shows only as a gap of 10 to
13 seconds between the timestamps of neighbouring steps.

This changes the advice a user gets. Runs B and C get almost the same summary,
although run B took 46% longer in total:

| Run | Verdict | Step time | Input wait | GPU utilisation | Five epochs |
|---|---|---:|---:|---:|---:|
| B | COMPUTE-BOUND | 129.6 / 137.3 ms | 1% | 63 / 68% | 153.7 / 155.2 s |
| C | COMPUTE-BOUND | 126.6 / 127.8 ms | 1% | 96 / 95% | 106.2 / 106.0 s |

## When the delay appears

`benchmark.py` imports PyTorch inside a function, so `forkserver` cannot load it
once and share it with every worker. A separate check with a plain `DataLoader`,
two workers, no Lightning and no TraceML shows how much this matters:

| PyTorch import | File paths in the dataset | Create iterator, later epochs | First fetch, later epochs |
|---|---:|---:|---:|
| Inside a function | 10,000 | 4.9 to 5.1 s | 0.01 s |
| Top of the script | 10,000 | 0.03 to 0.04 s | 0.01 s |
| Inside a function | 10 | 0.01 s | 2.4 to 2.5 s |

The first two rows were run twice, the last one once. With a small dataset the
wait moves to the first fetch, which TraceML does count. So the missed time is
large when each worker has to import PyTorch and the dataset is not tiny. Plain
`spawn` always makes workers import it again.

## Method

`benchmark.py` reuses the model and data module of
[`lightning_dataloading_bottleneck.py`](../../integrations/lightning_dataloading_bottleneck.py)
and times the loader with `time.perf_counter` in a `DataLoader` subclass:

- *Create* covers building the iterator, or resetting it when workers persist.
- *First fetch* is the wait for the first batch after that.
- *Epoch* runs from the request for an iterator to `on_train_epoch_end`, after
  `torch.cuda.synchronize()`.

TraceML values come from `traceml:dataloader_next` in `step_time.jsonl`, which
includes the first step that the final report leaves out. `pin_memory` is off in
every run. The order was A, B, C, C, then D, B, A.

## Environment

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 5050 Laptop, 8 GB, driver 621.47 |
| CPU | Intel Core i7-14700HX, limited to 8 CPUs |
| System | `python:3.14-slim` container, Docker on WSL2, Windows 11 |
| Python | 3.14.11 |
| PyTorch | 2.16.0+cu132, torchvision 0.29.2 |
| Lightning | 2.6.6 |
| TraceML | commit `6a0863d` |

## Reproduce

The first run downloads Imagenette (342 MB) into `data`.

```bash
pip install torchvision \
  "traceml-ai[lightning] @ git+https://github.com/traceopt-ai/traceml@version_0.5.3"

run() {
  name=$1; shift
  traceml run --mode summary --exporter jsonl --logs-dir logs --run-name "$name" \
    benchmark.py --args --out "$name.json" "$@"
  python benchmark.py --report "$name.json" "logs/$name"
}

run A --num-workers 0
run B --num-workers 4
run C --num-workers 4 --persistent-workers
run D --num-workers 4 --start-method fork
```

## Limits

- The 10 seconds applies to scripts that import PyTorch the way this one does.
  The benchmark was not repeated with the import at the top.
- One laptop GPU and one small dataset. The delay is fixed per epoch, so it
  matters less when epochs are longer.
- Run D was done once.
- An extra run of B, which gave the same result, and one of A were left out
  because other work on the machine overlapped them. They were repeated.
- The container's memory limit was 10 GB for the first runs and 5 GB for D and
  the second runs of A and B.
- macOS and Windows also start workers without `fork`, but were not tested.
