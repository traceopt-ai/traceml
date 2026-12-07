"""Reproduce the background DataLoader experiment from pytorch/pytorch#201936."""

import argparse
import json
import math
import threading
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from statistics import median

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

# Warm-up steps, timed blocks, and steps per block.
FULL_WINDOW = (30, 5, 50)
SMOKE_WINDOW = (5, 2, 20)


class Images(Dataset):
    def __len__(self):
        return 1 << 20

    def __getitem__(self, index):
        return torch.full((3, 640, 640), index % 255, dtype=torch.uint8)


@dataclass
class DrainProgress:
    batches: int = 0
    error: str = ""


@contextmanager
def background_drain(loader):
    """Wait for a real batch before training and release workers on exit."""
    progress = DrainProgress()
    if loader is None:
        yield progress
        return

    ready = threading.Event()
    stop = threading.Event()

    def consume():
        try:
            # Replacing the previous batch here releases it on the drain thread.
            for _batch in loader:
                progress.batches += 1
                if progress.batches == 1:
                    ready.set()
                if stop.is_set():
                    break
            else:
                raise RuntimeError("loader exhausted before the run ended")
        except Exception as exc:
            progress.error = f"{type(exc).__name__}: {exc}"
        finally:
            ready.set()

    thread = threading.Thread(target=consume, name="batch-drain", daemon=True)
    thread.start()
    failure = None
    try:
        if not ready.wait(timeout=120):
            raise RuntimeError("timed out waiting for the first loader batch")
        if progress.batches == 0:
            raise RuntimeError("background loader produced no batches")
        yield progress
    except BaseException as exc:
        failure = exc
        raise
    finally:
        stop.set()
        thread.join(timeout=120)
        cleanup_error = ""
        if thread.is_alive():
            cleanup_error = "background loader failed to shut down"
        elif progress.error:
            cleanup_error = f"background loader failed: {progress.error}"
        if cleanup_error:
            if failure is None:
                raise RuntimeError(cleanup_error)
            failure.add_note(cleanup_error)


def measure(step, synchronize, progress, warmup, blocks, steps_per_block):
    for _ in range(warmup):
        step()
    times = []
    drained = 0
    for _ in range(blocks):
        synchronize()
        start_batches = progress.batches
        start = time.perf_counter()
        for _ in range(steps_per_block):
            loss = step()
        synchronize()
        times.append((time.perf_counter() - start) * 1000 / steps_per_block)
        drained += progress.batches - start_batches
        if progress.error:
            raise RuntimeError(f"background loader failed: {progress.error}")
        if not math.isfinite(loss):
            raise RuntimeError("nonfinite training loss")
    return times, drained


def run(args):
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("select one visible CUDA GPU for this experiment")
    if torch.__version__ != f"{args.release}+cu128":
        raise RuntimeError(f"unexpected PyTorch build: {torch.__version__}")
    cudnn = torch.backends.cudnn.version()
    cudnn_package = version("nvidia-cudnn-cu12")
    if (torch.version.cuda, cudnn_package, cudnn) != (
        "12.8",
        "9.10.2.21",
        91002,
    ):
        raise RuntimeError(
            f"expected CUDA 12.8 and stock cuDNN 9.10.2.21, got "
            f"CUDA {torch.version.cuda}, cuDNN package {cudnn_package}, "
            f"loaded runtime {cudnn}. Run through run.sh to clear inherited "
            "library overrides."
        )
    if args.trace:
        import traceml_ai as traceml

        traceml.init(mode="auto")

    torch.manual_seed(0)
    model = nn.Sequential(
        *(
            nn.Sequential(
                nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.SiLU()
            )
            for _ in range(40)
        )
    ).cuda()
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    inputs = torch.randn(16, 32, 64, 64, device="cuda")

    def step():
        with traceml.trace_step(model) if args.trace else nullcontext():
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(inputs).float().mean()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            return loss.item()  # The upstream loop synchronizes once per step.

    loader = None
    if args.condition == "loader":
        loader = DataLoader(
            Images(),
            batch_size=64,
            num_workers=8,
            prefetch_factor=2,
            pin_memory=False,
            timeout=60,
        )
    warmup, blocks, steps_per_block = (
        SMOKE_WINDOW if args.smoke else FULL_WINDOW
    )
    with background_drain(loader) as progress:
        times, batches = measure(
            step,
            torch.cuda.synchronize,
            progress,
            warmup,
            blocks,
            steps_per_block,
        )
    if loader is not None and batches == 0:
        raise RuntimeError("no background batches drained during measurement")

    result = {
        "torch": torch.__version__,
        "torch_git": torch.version.git_version,
        "cuda": torch.version.cuda,
        "cudnn_runtime": cudnn,
        "gpu": torch.cuda.get_device_name(),
        "condition": args.condition,
        "traced": args.trace,
        "warmup_steps": warmup,
        "steps_per_block": steps_per_block,
        "block_ms_per_step": times,
        "median_ms_per_step": median(times),
        "measured_background_batches": batches,
    }
    with args.output.open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")
    print(f"{args.output.name}: {median(times):.2f} ms/step", flush=True)


def median_range(values):
    return f"{median(values):.3f} [{min(values):.3f}, {max(values):.3f}]"


def read_result(directory, repeat, release, mode, condition, smoke):
    name = f"r{repeat}-{release}-{mode}-{condition}"
    result = json.loads((directory / "results" / f"{name}.json").read_text())
    warmup, blocks, steps = SMOKE_WINDOW if smoke else FULL_WINDOW
    times = result["block_ms_per_step"]
    if (
        result["torch"] != f"{release}+cu128"
        or result["traced"] != (mode == "traced")
        or result["condition"] != condition
        or result["warmup_steps"] != warmup
        or result["steps_per_block"] != steps
        or len(times) != blocks
        or any(not math.isfinite(t) or t <= 0 for t in times)
        or result["median_ms_per_step"] != median(times)
        or (result["measured_background_batches"] > 0)
        != (condition == "loader")
    ):
        raise ValueError(f"{name}: result does not match the requested run")
    if mode == "traced":
        summary = directory / "traces" / name / "final_summary.json"
        window = json.loads(summary.read_text())["analysis_window"]
        expected = warmup + blocks * steps
        if (
            window["anchor"] != "step_time"
            or window["start_step"] != 1
            or window["end_step"] != expected
            or window["sections"]["step_time"]["samples"] != expected
        ):
            raise ValueError(
                f"{name}: expected {expected} recorded steps. Inspect {summary}"
            )
    return result


def report(args):
    releases = ["2.10.0"] if args.smoke else ["2.9.1", "2.10.0"]
    repeats = range(1, 2 if args.smoke else 4)
    native_ratios = {}
    gpus = set()
    print(
        "# Background DataLoader "
        + ("smoke check" if args.smoke else "results")
    )
    print(
        "\nValues are medians across processes with the observed range in brackets."
    )
    print(
        "\n| PyTorch | Mode | No loader (ms/step) | Loader (ms/step) | Paired loader / no loader |"
    )
    print("|---|---|---:|---:|---:|")
    for release in releases:
        for mode in ("native", "traced"):
            off, on = [], []
            for repeat in repeats:
                for condition, values in (("none", off), ("loader", on)):
                    result = read_result(
                        args.directory,
                        repeat,
                        release,
                        mode,
                        condition,
                        args.smoke,
                    )
                    gpus.add(result["gpu"])
                    values.append(result["median_ms_per_step"])
            ratios = [b / a for a, b in zip(off, on, strict=True)]
            print(
                f"| {release} | {mode} | {median_range(off)} | {median_range(on)} | {median_range(ratios)} |"
            )
            if mode == "native":
                native_ratios[release] = ratios
    if len(gpus) != 1:
        raise ValueError(f"GPU changed between runs: {sorted(gpus)}")
    print(f"\nMeasured on one **{gpus.pop()}**.")
    if args.smoke:
        print("\nSmoke timings only. The full run compares both releases.")
    else:
        old, new = native_ratios["2.9.1"], native_ratios["2.10.0"]
        if min(new) > max(1, max(old)):
            verdict = "The native background-loader penalty increased on 2.10.0 on this host."
        elif max(new) < min(old):
            verdict = "The reported increase did not reproduce on this host."
        else:
            verdict = "Inconclusive for an increased penalty on this host."
        print(f"\n{verdict}")
    pairs = (
        ["smoke"]
        if args.smoke
        else [
            f"r{repeat}-{condition}"
            for repeat in repeats
            for condition in ("none", "loader")
        ]
    )
    print("\n## TraceML comparisons\n")
    print(
        "PyTorch 2.10.0, loader off → loader on.\n"
        if args.smoke
        else "PyTorch 2.9.1 → 2.10.0 with the same loader setting.\n"
    )
    for pair in pairs:
        path = Path("comparisons") / pair
        text_path = path.with_suffix(".txt")
        if not (args.directory / text_path).is_file():
            raise FileNotFoundError(args.directory / text_path)
        verdict = json.loads(
            (args.directory / path.with_suffix(".json")).read_text()
        )["verdict"]
        print(
            f"- [{pair}]({text_path}) — {verdict['status']}. {verdict['why']}"
        )
    print(
        "\nThe main thread trains on an existing CUDA tensor. Background fetch timing "
        "can overlap training. See `results/` for the independent wall-time measurements."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    bench = commands.add_parser("run", help="measure one fresh process")
    bench.add_argument("condition", choices=("none", "loader"))
    bench.add_argument("--release", required=True, choices=("2.9.1", "2.10.0"))
    bench.add_argument("--output", required=True, type=Path)
    bench.add_argument("--trace", action="store_true")
    bench.add_argument("--smoke", action="store_true")
    summary = commands.add_parser(
        "report", help="summarize one completed run matrix"
    )
    summary.add_argument("directory", type=Path)
    summary.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.command == "run":
        run(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
