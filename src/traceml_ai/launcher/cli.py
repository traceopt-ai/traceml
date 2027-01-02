# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Argparse wiring for the TraceML launcher."""

from __future__ import annotations

import argparse
import signal

from traceml_ai import __version__
from traceml_ai.runtime.modes import DISPLAY_MODES, SUPPORTED_MODES
from traceml_ai.runtime.settings import (
    DEFAULT_FINALIZE_TIMEOUT_SEC,
    DEFAULT_INTERVAL_SEC,
)
from traceml_ai.telemetry.retention import parse_history_retention

_STDOUT_COMMANDS = frozenset({"compare", "view", "inspect"})


def _add_exporter_args(parser: argparse.ArgumentParser) -> None:
    """Add the structured export arguments."""
    parser.add_argument(
        "--exporter",
        type=str,
        default=None,
        help=(
            "Write live telemetry records as JSON Lines, one file per "
            "stream, under <logs-dir>/<run-name>/aggregator/export/ "
            "(jsonl); stream step time into one Weights & Biases run per "
            "rank (wandb; needs the traceml-ai[wandb] extra, W&B "
            "credentials, WANDB_ENTITY and WANDB_PROJECT); or load a "
            "custom exporter from module:factory in the aggregator "
            "process. Default: off."
        ),
    )
    parser.add_argument(
        "--export-streams",
        type=str,
        default=None,
        help=(
            "Record streams to export, comma separated: step_time "
            "(default), step_memory, process, system (host and GPU "
            "records) or all (every stream, including runtime_environment "
            "and stdout_stderr)."
        ),
    )
    parser.add_argument(
        "--exporter-hostname",
        action="store_const",
        const=True,
        default=None,
        help="Include hostname on records that carry it. Default: off.",
    )


def _add_launch_args(
    parser: argparse.ArgumentParser,
    *,
    modes: tuple[str, ...] = SUPPORTED_MODES,
) -> None:
    """Add shared launch arguments for TraceML run commands."""
    parser.add_argument(
        "script", help="Path to the target Python training script."
    )
    parser.add_argument(
        "--mode",
        type=str,
        default=None,
        choices=modes,
        help=(
            "TraceML mode. "
            "'summary': end-of-run report, supports single-node and "
            "multi-node multi-GPU. "
            "'cli' and 'dashboard': live views, intended for single-node "
            "runs, including single-node multi-GPU. "
            + (
                "'telemetry': export without local history or analysis, "
                "requires an exporter. "
                if "telemetry" in modes
                else ""
            )
            + "Default: summary."
        ),
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=None,
        help=(
            "Worker sampler interval and live UI refresh interval in seconds "
            f"(default: {DEFAULT_INTERVAL_SEC:g}). TCP ingestion is "
            "event-driven."
        ),
    )
    parser.add_argument(
        "--collective-timing",
        action="store_const",
        const=True,
        default=None,
        help="Sample NCCL collective work for each traced step. Default: off.",
    )
    parser.add_argument(
        "--enable-logging",
        action="store_const",
        const=True,
        default=None,
        help=(
            "Also write raw sampler records to .msgpack files; read them "
            "with `traceml inspect`."
        ),
    )
    parser.add_argument(
        "--logs-dir",
        type=str,
        default=None,
        help="Directory for TraceML session logs.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="",
        help=(
            "Human-readable TraceML run name. Determines the output folder "
            "under --logs-dir, which must not already exist. Required for "
            "multi-node runs unless --session-id is used."
        ),
    )
    parser.add_argument(
        "--session-id",
        type=str,
        default="",
        help=(
            "Backward-compatible alias for --run-name. Existing scripts may "
            "continue to use this flag."
        ),
    )
    parser.add_argument(
        "--aggregator-port",
        type=int,
        default=29765,
        help="TraceML aggregator port.",
    )
    parser.add_argument(
        "--dashboard-port",
        type=int,
        default=None,
        help="Port for the dashboard web UI (mode=dashboard). Default: 8765.",
    )
    parser.add_argument(
        "--no-dashboard-auto-open",
        action="store_const",
        const=True,
        default=None,
        help=(
            "Do not auto-open a browser for the dashboard UI. Use on "
            "headless or remote machines."
        ),
    )
    parser.add_argument(
        "--history-retention",
        type=parse_history_retention,
        default=None,
        metavar="DURATION",
        help=(
            "Raw telemetry history available to analysis (for example 30m, "
            "2h, or 1d). Step Time and Step Memory are pruned through one "
            "shared aligned step boundary. Default: 30m."
        ),
    )
    parser.add_argument(
        "--finalize-timeout-sec",
        type=float,
        default=None,
        help=(
            "Maximum seconds TraceML waits at end of run to settle telemetry "
            "and finalize enabled export, history, and summary components. "
            f"Default: {DEFAULT_FINALIZE_TIMEOUT_SEC:g}."
        ),
    )
    parser.add_argument(
        "--trace-max-steps",
        type=int,
        default=None,
        help=(
            "Record TraceML telemetry for only the first N TraceML steps. "
            "Training continues after recording stops."
        ),
    )
    parser.add_argument(
        "--nproc-per-node",
        type=int,
        default=1,
        help="torchrun nproc_per_node value.",
    )
    parser.add_argument(
        "--nnodes",
        type=int,
        default=1,
        help="torchrun nnodes value.",
    )
    parser.add_argument(
        "--node-rank",
        type=int,
        default=0,
        help="torchrun node_rank value for this machine.",
    )
    parser.add_argument(
        "--master-addr",
        type=str,
        default="127.0.0.1",
        help="torchrun master_addr value, usually node 0's address.",
    )
    parser.add_argument(
        "--master-port",
        type=int,
        default=None,
        help=(
            "torchrun master_port value. Default: a free port for "
            "single-node runs (so several runs can share one machine), "
            "29500 for multi-node runs (every node must agree)."
        ),
    )
    parser.add_argument(
        "--aggregator-host",
        type=str,
        default=None,
        help=(
            "Address workers use to send TraceML telemetry. Defaults to "
            "--master-addr."
        ),
    )
    parser.add_argument(
        "--aggregator-bind-host",
        type=str,
        default=None,
        help=(
            "Address the owner node binds the TraceML aggregator to. Use "
            "0.0.0.0 when other nodes must connect."
        ),
    )
    parser.add_argument(
        "--on-missing-aggregator",
        choices=["raise", "warn"],
        default=None,
        help=(
            "Policy when the aggregator cannot start or become ready. "
            "Default: raise. Use warn to continue with telemetry disabled."
        ),
    )
    parser.add_argument(
        "--args",
        nargs=argparse.REMAINDER,
        help=(
            "Arguments forwarded to the target training script. "
            "Usage: traceml <watch|run> <script> --args <script args>"
        ),
    )
    parser.add_argument(
        "--no-history",
        action="store_const",
        const=True,
        default=None,
        help="Disable history saving (live view only; summaries and comparisons unavailable).",
    )
    parser.add_argument(
        "--disable-traceml",
        "--disable_traceml",
        dest="disable_traceml",
        action="store_const",
        const=True,
        default=None,
        help="Disable TraceML telemetry and run the script natively via torchrun.",
    )
    parser.add_argument(
        "--html-report",
        action="store_true",
        help=(
            "Also write a self-contained final_summary.html next to the "
            "JSON/TXT artifacts at end of run."
        ),
    )
    parser.add_argument(
        "--save-training-output",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Save node-scoped training stdout and stderr files. Use "
            "--no-save-training-output to inherit the terminal directly. "
            "Default: enabled."
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level TraceML CLI parser."""
    parser = argparse.ArgumentParser(
        "traceml",
        description=(
            "Run TraceML around a training script.\n\n"
            "Examples:\n"
            "  traceml watch train.py\n"
            "  traceml run train.py --args --epochs 10 --lr 1e-3\n"
            "  traceml view logs/my_run/final_summary.json\n"
            "  traceml compare run_a.json run_b.json"
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"traceml {__version__}",
        help="Print the installed TraceML version and exit.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    watch_parser = sub.add_parser(
        "watch",
        help="Run a script in lightweight watch mode (system and process telemetry only).",
    )
    _add_launch_args(watch_parser, modes=DISPLAY_MODES)

    run_parser = sub.add_parser(
        "run",
        help="Run a script with TraceML bottleneck instrumentation.",
    )
    _add_launch_args(run_parser)
    _add_exporter_args(run_parser)

    serve_parser = sub.add_parser(
        "serve",
        help=(
            "Start the TraceML aggregator standalone. Use with scripts "
            "launched directly via `python` or `torchrun` that call "
            "traceml.init(...)."
        ),
    )
    serve_parser.add_argument(
        "--mode",
        type=str,
        default=None,
        choices=SUPPORTED_MODES,
        help=(
            "Aggregator execution mode. Telemetry requires an exporter and "
            "disables local history and analysis. Default: summary."
        ),
    )
    serve_parser.add_argument(
        "--logs-dir",
        type=str,
        default=None,
        help="Directory for TraceML session logs.",
    )
    serve_parser.add_argument(
        "--run-name",
        type=str,
        default="",
        help=(
            "Human-readable TraceML run name. Determines the output folder "
            "under --logs-dir. Workers must use the same run name."
        ),
    )
    serve_parser.add_argument(
        "--session-id",
        type=str,
        default="",
        help="Backward-compatible alias for --run-name.",
    )
    serve_parser.add_argument(
        "--nnodes",
        type=int,
        default=None,
        help=(
            "Total nodes in the training job. With --nproc-per-node, sets the "
            "expected worker count so the aggregator waits for ALL ranks "
            "before finalizing (and warns about ranks that never report). "
            "Without it the aggregator finalizes after the first rank."
        ),
    )
    serve_parser.add_argument(
        "--nproc-per-node",
        type=int,
        default=None,
        help="Workers per node. Multiplied by --nnodes for the rank count.",
    )
    serve_parser.add_argument(
        "--interval",
        type=float,
        default=None,
        help="Aggregator render/polling interval in seconds.",
    )
    serve_parser.add_argument(
        "--enable-logging",
        action="store_const",
        const=True,
        default=None,
        help=(
            "Has no effect here: raw sampler logs are written by the "
            "training processes, so set TRACEML_ENABLE_LOGGING=1 there."
        ),
    )
    serve_parser.add_argument(
        "--history-retention",
        type=parse_history_retention,
        default=None,
        metavar="DURATION",
        help="Raw telemetry analysis history. Default: 30m.",
    )
    _add_exporter_args(serve_parser)
    serve_parser.add_argument(
        "--aggregator-host",
        type=str,
        default=None,
        help=(
            "Address workers use to connect to this aggregator. Defaults to "
            "127.0.0.1. Set to node 0's reachable address for multi-node."
        ),
    )
    serve_parser.add_argument(
        "--aggregator-bind-host",
        type=str,
        default=None,
        help=(
            "Address the aggregator binds to. Defaults to 127.0.0.1. Use "
            "0.0.0.0 when workers on other nodes must connect."
        ),
    )
    serve_parser.add_argument(
        "--aggregator-port",
        type=int,
        default=29765,
        help="TraceML aggregator port.",
    )

    compare_parser = sub.add_parser(
        "compare",
        help="Compare two TraceML final summary JSON files.",
    )
    compare_parser.add_argument(
        "left",
        help="Path to the left-hand TraceML final summary JSON file.",
    )
    compare_parser.add_argument(
        "right",
        help="Path to the right-hand TraceML final summary JSON file.",
    )
    compare_parser.add_argument(
        "--output",
        type=str,
        default=None,
        help=(
            "Optional output base path. "
            "Writes <base>.json, <base>.txt and <base>.md. "
            "Default: compare/<left>_vs_<right> in the current directory."
        ),
    )
    compare_parser.add_argument(
        "--max-step-time-regression-pct",
        default=None,
        metavar="PERCENT",
        help=(
            "Optional maximum Step Time regression percentage for CI policy "
            "evaluation."
        ),
    )

    view_parser = sub.add_parser(
        "view",
        help="Print the stored text from a TraceML summary JSON file.",
    )
    view_parser.add_argument(
        "summary",
        help="Path to a TraceML summary JSON file.",
    )
    view_parser.add_argument(
        "--re-render",
        action="store_true",
        help=(
            "Rebuild the card from the summary JSON with the current "
            "renderer instead of printing the stored text. Use this to read "
            "an older artifact in the current card layout. The stored "
            "artifact is not modified."
        ),
    )
    view_parser.add_argument(
        "--html",
        nargs="?",
        const="",
        default=None,
        metavar="OUT",
        help=(
            "Render an HTML report from the summary JSON instead of printing "
            "text. Optional OUT path; defaults to <summary>.html next to the "
            "input. Usage: traceml view <summary.json> --html [OUT]."
        ),
    )

    inspect_parser = sub.add_parser(
        "inspect",
        help=(
            "Print the records in a .msgpack log, such as one written with "
            "--enable-logging; exit 1 if the file ends in a cut-off frame."
        ),
    )
    inspect_parser.add_argument("file", help="Path to a .msgpack file.")

    return parser


def _stop_quietly_on_closed_stdout() -> None:
    sigpipe = getattr(signal, "SIGPIPE", None)
    if sigpipe is not None:
        signal.signal(sigpipe, signal.SIG_DFL)


def main() -> None:
    """CLI entrypoint for the TraceML launcher."""
    parser = build_parser()
    args = parser.parse_args()

    # Imported here, after `--version` has printed and exited, so that reading the
    # version works on an install without PyTorch: the command modules import it.
    from traceml_ai.launcher.commands import (
        run_compare,
        run_inspect,
        run_serve,
        run_view,
        run_with_tracing,
        validate_launch_args,
    )

    if args.command in _STDOUT_COMMANDS:
        _stop_quietly_on_closed_stdout()

    if args.command in {"watch", "run"}:
        validate_launch_args(args)

    if args.command == "watch":
        run_with_tracing(args, profile="watch")
    elif args.command == "run":
        run_with_tracing(args, profile="run")
    elif args.command == "serve":
        run_serve(args)
    elif args.command == "compare":
        run_compare(args)
    elif args.command == "view":
        run_view(args)
    elif args.command == "inspect":
        run_inspect(args)
    else:
        parser.print_help()
        raise SystemExit(1)


if __name__ == "__main__":
    # Without this guard, `python -m traceml_ai.launcher.cli run train.py`
    # imports the module and exits 0 without running anything, silently
    # swallowing the user's command.
    main()
