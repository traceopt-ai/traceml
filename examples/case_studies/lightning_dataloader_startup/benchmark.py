"""Measure DataLoader startup and epoch-boundary delays under Lightning.

Trains the ResNet-18 and Imagenette setup from
``examples/integrations/lightning_dataloading_bottleneck.py`` for whole epochs
and times the loader with ``time.perf_counter``, independently of TraceML:

    traceml run --mode summary --exporter jsonl --logs-dir logs --run-name A \\
        benchmark.py --args --num-workers 0 --out A.json
    python benchmark.py --report A.json logs/A

Add ``--persistent-workers`` for run C and ``--smoke`` for a CPU-only check.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parents[2] / "integrations"


def train(args):
    import lightning as L
    import torch
    from torch.utils.data import DataLoader

    sys.path.insert(0, str(EXAMPLES))
    import lightning_dataloading_bottleneck as example

    epochs = []

    def timed(call, *call_args):
        start = time.perf_counter()
        result = call(*call_args)
        return result, (time.perf_counter() - start) * 1000

    class TimedLoader(DataLoader):
        """Time iterator creation and every fetch of each epoch."""

        def _get_iterator(self):
            iterator, ms = timed(super()._get_iterator)
            epochs[-1]["create_ms"] += ms
            if self.persistent_workers:
                # Later epochs reuse this iterator and only reset it.
                reset = iterator._reset

                def timed_reset(*reset_args):
                    _, ms = timed(reset, *reset_args)
                    epochs[-1]["create_ms"] += ms

                iterator._reset = timed_reset
            return iterator

        def __iter__(self):
            epoch = {
                "start": time.perf_counter(),
                "create_ms": 0.0,
                "fetch_ms": [],
            }
            epochs.append(epoch)
            # TraceML makes __iter__ lazy, so creation can happen in the
            # first fetch. Time both and subtract creation from the sum.
            batches, pending = timed(super().__iter__)
            while True:
                try:
                    batch, ms = timed(next, batches)
                except StopIteration:
                    return
                if not epoch["fetch_ms"]:
                    ms += pending - epoch["create_ms"]
                epoch["fetch_ms"].append(ms)
                yield batch

    class Data(example.ImagenetteDataModule):
        def train_dataloader(self):
            return TimedLoader(
                self.dataset,
                batch_size=self.hparams.batch_size,
                shuffle=True,
                num_workers=self.hparams.num_workers,
                pin_memory=self.hparams.pin_memory,
                persistent_workers=self.hparams.persistent_workers,
                multiprocessing_context=args.start_method,
                drop_last=True,
            )

    class EpochEnd(L.Callback):
        def on_train_epoch_end(self, trainer, module):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            epoch = epochs[trainer.current_epoch]
            epoch["wall_ms"] = (time.perf_counter() - epoch["start"]) * 1000

    L.seed_everything(example.SEED, workers=True)
    data = Data(
        args.data_dir,
        args.batch_size,
        num_workers=args.num_workers,
        pin_memory=False,
        persistent_workers=args.persistent_workers,
        smoke=args.smoke,
    )
    L.Trainer(
        max_epochs=args.epochs,
        accelerator="cpu" if args.smoke else "gpu",
        devices=1,
        callbacks=[EpochEnd()],
        enable_progress_bar=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        logger=False,
        limit_val_batches=0,
        num_sanity_val_steps=0,
    ).fit(example.LitResNet18(data.num_classes), datamodule=data)
    Path(args.out).write_text(json.dumps(epochs))


def traceml_fetches(run_dir):
    """Return TraceML's DataLoader fetch time for each step."""
    (path,) = Path(run_dir).rglob("step_time.jsonl")
    steps = {}
    for line in path.read_text().splitlines():
        record = json.loads(line)
        event = record.get("events", {}).get("traceml:dataloader_next")
        if event:
            steps[record["step"]] = event["cpu_ms"]
    return steps


def report(timings, run_dir):
    epochs = json.loads(Path(timings).read_text())
    steps = traceml_fetches(run_dir)
    print("| Epoch | Create | First fetch | Median rest | Wall | ", end="")
    print("TraceML first | TraceML median rest | Startup missed |")
    print("|---" * 8 + "|")
    step = 1
    for number, epoch in enumerate(epochs, 1):
        create, fetches = epoch["create_ms"], epoch["fetch_ms"]
        seen = [steps.get(step + i) for i in range(len(fetches))]
        step += len(fetches)
        rest = [ms for ms in seen[1:] if ms is not None]
        first = seen[0]
        missed = None if first is None else create + fetches[0] - first
        values = [
            create,
            fetches[0],
            statistics.median(fetches[1:]),
            epoch["wall_ms"],
            first,
            statistics.median(rest) if rest else None,
            missed,
        ]
        cells = ["n/a" if v is None else f"{v:.1f}" for v in values]
        print(f"| {number} | " + " | ".join(cells) + " |")
    print("\nAll times in ms.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--persistent-workers", action="store_true")
    parser.add_argument(
        "--start-method",
        choices=["fork", "forkserver", "spawn"],
        help="Worker start method. Defaults to Python's own default.",
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out", default="timings.json")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--report", nargs=2, metavar=("TIMINGS", "RUN_DIR"))
    args = parser.parse_args()
    if args.report:
        report(*args.report)
    else:
        train(args)


if __name__ == "__main__":
    main()
