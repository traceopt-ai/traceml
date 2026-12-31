# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Out-of-process telemetry server and display driver host."""

import importlib
import logging
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Type

from traceml_ai import __version__
from traceml_ai.aggregator.display_drivers.base import BaseDisplayDriver
from traceml_ai.aggregator.display_drivers.cli import CLIDisplayDriver
from traceml_ai.aggregator.display_drivers.summary import SummaryDisplayDriver
from traceml_ai.aggregator.export import (
    EXPORTER_NAMES,
    Exporter,
    ExporterContext,
    ExporterStartupError,
    ExportStats,
    ExportWorker,
    JsonExporter,
    parse_export_streams,
    parse_exporter_factory,
)
from traceml_ai.aggregator.export.wandb_exporter import (
    _FINISH_JOIN_GRACE_SEC,
    WandbExporter,
)
from traceml_ai.aggregator.sqlite_writer import (
    SQLiteWriterConfig,
    SQLiteWriterSimple,
)
from traceml_ai.aggregator.summary_service import FinalSummaryService
from traceml_ai.reporting.final import generate_summary
from traceml_ai.runtime.modes import validate_aggregator_options
from traceml_ai.runtime.settings import AggregatorEndpoint, TraceMLSettings
from traceml_ai.sdk.protocol import (
    get_final_summary_json_path,
    load_json_or_none,
    utc_now_iso,
)
from traceml_ai.telemetry.control import (
    RankFinishedControl,
    build_hello_ack_payload,
    is_hello,
    parse_rank_finished,
)
from traceml_ai.transport.tcp_transport import TCPConfig, TCPServer
from traceml_ai.utils.atomic_io import write_json_atomic

DASHBOARD_DEPENDENCY_INSTALL_HINT = (
    "Dashboard mode requires the optional dashboard dependencies. "
    'Install them with `pip install "traceml-ai[dashboard]"`.'
)
_SQLITE_FINALIZE_BUDGET_FRACTION = 0.25
_SQLITE_FINALIZE_BUDGET_MIN_SEC = 5.0
_SQLITE_FINALIZE_BUDGET_MAX_SEC = 60.0
_SQLITE_FINALIZE_TINY_FLOOR_SEC = 0.001
_EXPORT_INTERVAL_SEC = 1.0
# One queue entry is one admitted TCP batch from a rank. Preserve the current
# small-run floor and give large runs room for complete rank-wide rounds.
_EXPORT_QUEUE_MIN_BATCHES = 4_096
_EXPORT_QUEUE_BUFFERED_ROUNDS = 10
_EXPORT_STOP_BUDGET_FRACTION = 0.1
_EXPORT_STOP_BUDGET_MIN_SEC = 0.5
_EXPORT_STOP_BUDGET_MAX_SEC = 2.0
_EXPORT_STARTUP_TIMEOUT_SEC = 10.0
# Each W&B run's finish() bound: the export stop cap less a short drain and
# the exporter's own join grace, so the exporter stops waiting, and a finish
# timeout lands, inside the worker's join and is counted.
_WANDB_FINISH_TIMEOUT_SEC = (
    _EXPORT_STOP_BUDGET_MAX_SEC - 0.25 - _FINISH_JOIN_GRACE_SEC
)
# Telemetry mode's bound on a remote exporter's close (W&B finish), sized
# from measured W&B finishes of about 2 s per run. The launcher's finalize
# timeout plus 5 s stays the outer bound.
_EXPORT_FINISH_TIMEOUT_TELEMETRY_SEC = 30.0
# Added to that bound for the final drain and the exporter's own join grace.
_EXPORT_TELEMETRY_DRAIN_MARGIN_SEC = 1.0
# Time telemetry mode keeps for the end-of-run settle before export takes
# its share: the settle's quiet window is 0.5 s and the ranks' finish
# markers arrive within a sampler interval.
_TELEMETRY_SETTLE_FLOOR_SEC = 2.0
# Written under aggregator/ when a telemetry exporter fails to open; twin of
# EXPORTER_STARTUP_FAILED_NAME in launcher/manifest.py, which reads it.
_EXPORTER_STARTUP_FAILED_NAME = "exporter_startup_failed.json"

_LOGGER = logging.getLogger(__name__)

# (hostname, pid, session_id) of a sender whose payloads were not admitted,
# as strings so a malformed stamp cannot make the key unhashable.
_ForeignSender = Tuple[Optional[str], Optional[str], Optional[str]]


def _safe(logger: Any, label: str, fn: Callable[[], Any]) -> Any:
    """Execute ``fn()`` and log failures without raising."""
    try:
        return fn()
    except Exception:
        logger.exception(f"[TraceML] {label}")
        return None


class TraceMLFinalizationError(RuntimeError):
    """Raised when headless end-of-run finalization cannot complete."""


_DISPLAY_DRIVERS: Dict[str, Type[BaseDisplayDriver]] = {
    "cli": CLIDisplayDriver,
    "summary": SummaryDisplayDriver,
    "telemetry": SummaryDisplayDriver,
}


def _resolve_display_driver(mode: str) -> Type[BaseDisplayDriver]:
    if mode == "dashboard":
        try:
            from traceml_ai.aggregator.display_drivers.nicegui import (
                NiceGUIDisplayDriver,
            )
        except ModuleNotFoundError as exc:
            if exc.name == "nicegui":
                raise RuntimeError(
                    f"[TraceML] {DASHBOARD_DEPENDENCY_INSTALL_HINT}"
                ) from exc
            raise

        return NiceGUIDisplayDriver

    driver_cls = _DISPLAY_DRIVERS.get(mode)
    if driver_cls is None:
        supported = sorted([*_DISPLAY_DRIVERS.keys(), "dashboard"])
        raise ValueError(
            f"[TraceML] Unknown display mode: {mode!r}. Supported: {supported}"
        )
    return driver_cls


_SUPPORTED_EXPORTERS = f"{list(EXPORTER_NAMES)} or 'module:factory'"


class _FailedExporter:
    """
    Stand-in for an exporter factory that failed.

    ``open`` raises the failure, so the export worker logs it once, marks
    the exporter failed and counts every admitted record as lost; the end
    of run warning artifact then records the loss.
    """

    def __init__(self, message: str) -> None:
        self._message = message

    def open(self) -> None:
        raise RuntimeError(self._message)

    def write(self, records: Sequence[Any]) -> None:
        return None

    def flush(self) -> None:
        return None

    def close(self, *, dropped_batches: int = 0) -> None:
        return None


def _load_exporter_factory(value: str, context: ExporterContext) -> Exporter:
    """
    Import ``module:attr`` and return ``attr(context)``.

    Never raises: any failure, including ``SystemExit`` from the module or
    the factory, gives a ``_FailedExporter`` carrying the reason.
    """

    def failed(failure: str) -> Exporter:
        return _FailedExporter(f"[TraceML] Exporter {value!r} {failure}")

    parsed = parse_exporter_factory(value)
    if parsed is None:
        return failed("is not of the form 'module:factory'")
    module_name, attr = parsed
    try:
        factory = getattr(importlib.import_module(module_name), attr)
    except (Exception, SystemExit) as exc:
        return failed(f"could not be loaded: {exc!r}")
    try:
        exporter = factory(context)
    except (Exception, SystemExit) as exc:
        return failed(f"factory raised {exc!r}")
    if exporter is None:
        return failed("factory returned None")
    return exporter


def _exporter_finish_timeout(settings: TraceMLSettings) -> Optional[float]:
    """
    The finish timeout ``_resolve_exporter`` hands the named exporter, or
    None when it hands none (``jsonl`` and a ``module:factory`` exporter).

    The aggregator reads the same value to decide whether telemetry mode's
    stop reserves a remote close budget.
    """
    if str(settings.exporter or "").strip() != "wandb":
        return None
    if settings.mode == "telemetry":
        return _EXPORT_FINISH_TIMEOUT_TELEMETRY_SEC
    return _WANDB_FINISH_TIMEOUT_SEC


def _resolve_exporter(
    settings: TraceMLSettings,
    session_root: Path,
    *,
    expected_world_size: int = 1,
) -> Optional[Tuple[Exporter, Tuple[str, ...]]]:
    """
    Return the export sink ``settings.exporter`` names and the record
    streams ``settings.export_streams`` selects, or None if export is off.

    A value with a colon names a factory, imported here in the aggregator
    process and called with an ``ExporterContext``; a factory that fails
    gives an exporter whose ``open`` raises. An unknown plain name or an
    unknown stream name raises, and so does a stream selection the named
    built-in exporter cannot export. ``expected_world_size`` is the number
    of ranks the ``wandb`` exporter creates runs for up front.
    """
    name = str(settings.exporter or "").strip()
    if not name:
        return None
    streams = parse_export_streams(settings.export_streams)
    context = ExporterContext(
        session_root=session_root,
        export_dir=session_root / "aggregator" / "export",
        include_hostname=bool(settings.exporter_hostname),
        streams=streams,
    )
    if ":" in name:
        return _load_exporter_factory(name, context), streams
    if name == "jsonl":
        sink = JsonExporter(
            context.export_dir,
            include_hostname=context.include_hostname,
            streams=streams,
        )
        return sink, streams
    if name == "wandb":
        # Outside telemetry mode nothing waits on open(), so wandb keeps its
        # own init timeout instead of the startup budget. Telemetry mode
        # also gives finish() the longer budget its stop() reserves.
        telemetry = settings.mode == "telemetry"
        sink = WandbExporter(
            context.export_dir,
            run_name=context.session_root.name,
            expected_world_size=expected_world_size,
            streams=streams,
            startup_timeout_sec=(
                _EXPORT_STARTUP_TIMEOUT_SEC if telemetry else None
            ),
            finish_timeout_sec=_exporter_finish_timeout(settings),
        )
        return sink, streams
    raise ValueError(
        f"[TraceML] Unknown exporter: {name!r}. "
        f"Supported: {_SUPPORTED_EXPORTERS}"
    )


def _export_queue_capacity(expected_world_size: int) -> int:
    """Return the bounded export queue capacity for one run."""
    return max(
        _EXPORT_QUEUE_MIN_BATCHES,
        max(1, int(expected_world_size)) * _EXPORT_QUEUE_BUFFERED_ROUNDS,
    )


class TraceMLAggregator:
    """Telemetry aggregator process."""

    def __init__(
        self,
        logger: Any,
        stop_event: threading.Event,
        settings: TraceMLSettings,
    ) -> None:
        validate_aggregator_options(
            settings.mode, settings.exporter, settings.html_report
        )
        self._logger = logger
        self._stop_event = stop_event
        self._settings = settings
        self._expected_world_size = max(
            1, int(getattr(settings, "expected_world_size", 1) or 1)
        )
        self._finished_ranks: dict[int, RankFinishedControl] = {}
        self._foreign_senders: dict[_ForeignSender, int] = {}
        self._started = False
        self._drain_lock = threading.Lock()
        # Orders this class's end-of-run generation with the request path.
        self._summary_lock = threading.Lock()
        # Set once stop() has written the end-of-run summary.
        self._final_summary_written = False

        # TCP server: aggregator listens for rank-local agents.
        self._tcp_server = TCPServer(
            TCPConfig(
                host=str(settings.aggregator.bind_host),
                port=int(settings.aggregator.port),
            ),
            first_frame_reply=self._reply_to_hello,
        )

        db_path = getattr(settings, "db_path", None)
        if not db_path:
            db_path = f"traceml_session_{time.time_ns()}.db"

        self._sqlite_writer = SQLiteWriterSimple(
            SQLiteWriterConfig(
                path=str(db_path),
                enabled=bool(settings.history_enabled),
                max_queue=50_000,
                flush_interval_sec=0.5,
                max_flush_items=20_000,
                history_retention_s=float(settings.history_retention_s),
                synchronous="NORMAL",
            ),
        )

        session_root = Path(str(settings.logs_dir)).resolve() / str(
            settings.session_id or "default"
        )

        # Optional structured export of admitted telemetry. An unknown
        # exporter or stream name raises here, at aggregator startup, never
        # mid-run. The worker hands the sink the selected streams only. A
        # failed factory gives an exporter whose open raises, so the worker
        # logs it once and the warning artifact records the loss; the run
        # continues.
        self._export_worker: Optional[ExportWorker] = None
        try:
            resolved_export = _resolve_exporter(
                settings,
                session_root,
                expected_world_size=self._expected_world_size,
            )
        except Exception as exc:
            # An exporter that cannot be built stops the aggregator before
            # it listens, like one that fails to open, so it leaves the same
            # marker and the launcher names the cause.
            self._write_exporter_startup_marker(exc)
            raise
        # The close bound the exporter was built with; None when it has none,
        # and then telemetry mode's stop keeps the ordinary export slice.
        self._export_finish_timeout_sec: Optional[float] = None
        if resolved_export is not None:
            self._export_finish_timeout_sec = _exporter_finish_timeout(
                settings
            )
            export_sink, export_streams = resolved_export
            self._export_worker = ExportWorker(
                export_sink,
                interval_sec=_EXPORT_INTERVAL_SEC,
                max_queue=_export_queue_capacity(self._expected_world_size),
                logger=self._logger,
                streams=export_streams,
            )

        self._summary_service: Optional[FinalSummaryService] = None
        if settings.history_enabled:
            self._summary_service = FinalSummaryService(
                logger=self._logger,
                session_root=session_root,
                db_path=str(db_path),
                flush_history=self._sqlite_writer.force_flush,
                settle_telemetry=self._settle_telemetry,
                write_html=bool(settings.html_report),
                profile=str(settings.profile),
                history_retention_s=float(settings.history_retention_s),
                summary_lock=self._summary_lock,
                summary_finalized=self._summary_finalized,
                expected_world_size=self._expected_world_size,
            )

        # Display driver owns renderer selection and layout mapping.
        driver_cls = _resolve_display_driver(settings.mode)

        self._display_driver = driver_cls(
            logger=self._logger,
            settings=self._settings,
        )

        self._thread = threading.Thread(
            target=self._loop,
            name="TraceMLAggregator",
            daemon=True,
        )

    def start(self) -> None:
        """
        Start the aggregator server, persistence layer, UI driver, and loop.

        In telemetry mode the required exporter opens before the TCP listener,
        so the launcher cannot start training against an unusable sink. Other
        modes retain the existing fail-open exporter behavior. SQLite and the
        display driver start before ingestion, and the aggregator loop starts
        last.

        Startup failures should propagate so the launcher can fail fast rather
        than running in a partially initialized state. A telemetry exporter
        that fails to open first leaves
        ``aggregator/exporter_startup_failed.json`` so the launcher can name
        the cause.
        """
        require_exporter = self._settings.mode == "telemetry"
        if require_exporter:
            # Validation guarantees telemetry has an export worker. Keep this
            # guard defensive for programmatic construction.
            if self._export_worker is None:
                raise ExporterStartupError(
                    "[TraceML] telemetry mode has no export worker."
                )
            self._export_worker.start()
            try:
                self._export_worker.wait_until_ready(
                    _EXPORT_STARTUP_TIMEOUT_SEC
                )
            except ExporterStartupError as exc:
                self._write_exporter_startup_marker(exc)
                raise

        self._tcp_server.start()
        self._sqlite_writer.start()
        if self._export_worker is not None and not require_exporter:
            self._export_worker.start()
        self._display_driver.start()

        self._thread.start()
        self._started = True

    @property
    def endpoint(self) -> AggregatorEndpoint:
        """Return the reachable endpoint after the TCP server has started."""
        return AggregatorEndpoint(
            host=str(self._settings.aggregator.connect_host),
            port=int(self._tcp_server.port),
            session_id=str(self._settings.session_id or "default"),
        )

    def stop(self, timeout_sec: float) -> None:
        """
        Stop the aggregator and deterministically finalize end-of-run artifacts.

        Notes
        -----
        End-of-run finalization keeps the TCP server open briefly so late
        multi-node telemetry can arrive, closes SQLite before summary generation,
        and treats a missing summary as an error in summary mode. The export
        worker, when configured, gets its own slice of the timeout after the
        TCP server stops and before SQLite closes. After startup, export losses
        are reported as a warning and never fail training. The export counts
        are read again after SQLite finalize, so an exporter call that was
        still running at the export deadline is counted when it has finished
        by then. In telemetry mode export gets the exporter's close bound
        plus a drain margin, and that second read first waits, within this
        call's deadline, for the worker thread to finish closing.
        """
        deadline = time.monotonic() + max(0.0, float(timeout_sec))
        session_root = Path(str(self._settings.logs_dir)).resolve() / str(
            self._settings.session_id or "default"
        )

        def remaining() -> float:
            return max(0.0, deadline - time.monotonic())

        warning_payload: Optional[dict[str, Any]] = None
        finalize_payload: Optional[dict[str, Any]] = None
        export_stats: Optional[ExportStats] = None
        export_worker = self._export_worker

        def latest_export_stats() -> Optional[ExportStats]:
            if export_worker is None:
                return export_stats
            fresh = _safe(
                self._logger, "ExportWorker.stats failed", export_worker.stats
            )
            return fresh if fresh is not None else export_stats

        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=min(5.0, remaining()))

        if self._thread.is_alive():
            self._logger.error(
                "[TraceML] WARNING: aggregator thread did not terminate"
            )

        _safe(
            self._logger,
            "Display driver stop failed",
            self._display_driver.stop,
        )

        try:
            sqlite_finalize_budget = (
                self._sqlite_finalize_budget(remaining())
                if self._settings.history_enabled
                else 0.0
            )
            telemetry = self._settings.mode == "telemetry"
            if export_worker is None:
                export_budget = 0.0
            elif telemetry and self._export_finish_timeout_sec is not None:
                # The exporter is the run's only output here, so a remote
                # close gets the whole bound it was built with, less a floor
                # kept for the settle when the deadline is short, and never
                # more than the time left.
                export_budget = min(
                    self._export_finish_timeout_sec
                    + _EXPORT_TELEMETRY_DRAIN_MARGIN_SEC,
                    max(
                        _EXPORT_STOP_BUDGET_MIN_SEC,
                        remaining() - _TELEMETRY_SETTLE_FLOOR_SEC,
                    ),
                    remaining(),
                )
            else:
                export_budget = self._export_stop_budget(remaining())
            settle_budget = max(
                0.0, remaining() - sqlite_finalize_budget - export_budget
            )
            try:
                # A run whose start() failed never took training telemetry,
                # so there are no ranks to settle and nothing to warn about.
                if self._started and (
                    self._settings.history_enabled or export_worker is not None
                ):
                    warning_payload = self._settle_end_of_run_telemetry(
                        settle_budget
                    )
                _safe(
                    self._logger,
                    "TCPServer.stop failed",
                    self._tcp_server.stop,
                )
            finally:
                # Close the export files even when the final drain raised.
                if export_worker is not None:
                    export_stop_started = time.monotonic()
                    export_stats = _safe(
                        self._logger,
                        "ExportWorker.stop failed",
                        lambda: export_worker.stop(timeout_sec=export_budget),
                    )
                # Report dropped senders even when the final drain raised.
                self._warn_foreign_senders()
            finalize_result = self._sqlite_writer.finalize(
                max(sqlite_finalize_budget, remaining())
            )
            finalize_payload = finalize_result.to_dict()
            if not finalize_result.ok:
                raise TraceMLFinalizationError(
                    "SQLite history did not finalize cleanly: "
                    f"{finalize_result.error or 'unknown error'}"
                )
            warning_payload = self._add_sqlite_finalize_warning(
                warning_payload,
                finalize_payload,
            )
            close_timeout_sec: Optional[float] = None
            if export_worker is not None:
                # In telemetry mode a close that outlasted the join (a
                # finish using its full timeout) is waited for, so its
                # outcome reaches the warning artifact. Other modes keep
                # the export slice as their whole bound. A close still
                # running at the end of the wait is recorded as such.
                closed = _safe(
                    self._logger,
                    "ExportWorker.wait_closed failed",
                    lambda: export_worker.wait_closed(
                        remaining() if telemetry else 0.0
                    ),
                )
                if closed is False:
                    close_timeout_sec = time.monotonic() - export_stop_started
            export_stats = latest_export_stats()
            warning_payload = self._add_export_warning(
                warning_payload,
                export_stats,
                close_timeout_sec=close_timeout_sec,
            )

            if (
                self._started
                and self._settings.history_enabled
                and self._settings.db_path
            ):
                summary_path = get_final_summary_json_path(session_root)
                # stop() joins the loop thread for at most 5 s, so a
                # final_summary() request can still be generating there.
                # Wait for it, but never past this call's own deadline.
                if not self._summary_lock.acquire(timeout=remaining()):
                    raise TraceMLFinalizationError(
                        "A requested final summary was still being "
                        "generated, so the end-of-run summary was not "
                        "refreshed."
                    )
                try:
                    previous_generation = self._summary_generation_id(
                        summary_path
                    )
                    summary_error: Optional[Exception] = None
                    try:
                        generate_summary(
                            str(self._settings.db_path),
                            session_root=str(session_root),
                            print_to_stdout=True,
                            history_retention_s=float(
                                self._settings.history_retention_s
                            ),
                            write_html=bool(self._settings.html_report),
                            profile=str(self._settings.profile),
                        )
                    except Exception as summary_exc:
                        summary_error = summary_exc
                finally:
                    self._summary_lock.release()

                if self._summary_generation_id(summary_path) in (
                    None,
                    previous_generation,
                ):
                    refresh_error = TraceMLFinalizationError(
                        "Final summary was not refreshed at end of run."
                    )
                    if summary_error is not None:
                        raise refresh_error from summary_error
                    raise refresh_error
                self._final_summary_written = True

                if summary_error is not None:
                    # A refreshed artifact makes this error nonfatal, so this
                    # component remains its sole structured-log owner.
                    self._logger.error(
                        "[TraceML] generate_summary raised",
                        exc_info=(
                            type(summary_error),
                            summary_error,
                            summary_error.__traceback__,
                        ),
                    )
                    warning_payload = self._add_generate_summary_warning(
                        warning_payload,
                        summary_error,
                    )

            if (
                self._started
                and self._settings.mode == "summary"
                and self._settings.history_enabled
                and not get_final_summary_json_path(session_root).is_file()
            ):
                raise TraceMLFinalizationError(
                    "Summary mode finished without final_summary.json."
                )

            if self._started and warning_payload is not None:
                self._write_finalization_artifact(
                    session_root,
                    "finalization_warning.json",
                    warning_payload,
                )

        except Exception as exc:
            export_stats = latest_export_stats()
            self._write_finalization_artifact(
                session_root,
                "finalization_error.json",
                {
                    "status": "error",
                    "completed_at": utc_now_iso(),
                    "error": str(exc),
                    "finished_ranks": self._finished_ranks_snapshot(),
                    "expected_world_size": self._expected_world_size,
                    "sqlite_finalize": finalize_payload,
                    "writer": self._sqlite_writer.stats(),
                    "export": (
                        export_stats.to_dict() if export_stats else None
                    ),
                },
            )
            if self._settings.mode in ("summary", "telemetry"):
                raise
            self._logger.exception("[TraceML] Finalization failed")

    def _drain_tcp(self) -> None:
        """
        Drain pending TCP messages into SQLite history and the export worker.

        Each message is expected to be a telemetry row or batch compatible with
        ``SQLiteWriterSimple.ingest()``. Only admitted payloads reach either.
        """
        with self._drain_lock:
            for msg in self._tcp_server.poll():
                for payload in self._split_telemetry_payloads(msg):
                    try:
                        self._sqlite_writer.ingest(payload)
                    except Exception:
                        self._logger.exception(
                            "[TraceML] SQLiteWriter.ingest failed"
                        )
                    if self._export_worker is None:
                        continue
                    try:
                        self._export_worker.submit(payload)
                    except Exception:
                        self._logger.exception(
                            "[TraceML] ExportWorker.submit failed"
                        )

    @staticmethod
    def _sqlite_finalize_budget(timeout_sec: float) -> float:
        """
        Reserve part of the end-of-run timeout for SQLite close/checkpoint.

        Large runs need most of the timeout for late rank telemetry, but SQLite
        still needs a guaranteed slice so a missing rank marker cannot consume
        the whole deadline and turn a clean writer close into a false timeout.
        """
        total = max(0.0, float(timeout_sec))
        if total <= 0.0:
            return 0.0
        if total < _SQLITE_FINALIZE_BUDGET_MIN_SEC:
            return max(
                total * _SQLITE_FINALIZE_BUDGET_FRACTION,
                min(_SQLITE_FINALIZE_TINY_FLOOR_SEC, total),
            )
        return min(
            _SQLITE_FINALIZE_BUDGET_MAX_SEC,
            max(
                _SQLITE_FINALIZE_BUDGET_MIN_SEC,
                total * _SQLITE_FINALIZE_BUDGET_FRACTION,
            ),
        )

    @staticmethod
    def _export_stop_budget(timeout_sec: float) -> float:
        """
        Reserve a small slice of the end-of-run time left for export.

        ``timeout_sec`` is the time left, not the original timeout. The slice
        never reaches past that deadline, so a small timeout cannot let
        export outrank SQLite.
        """
        total = max(0.0, float(timeout_sec))
        if total <= 0.0:
            return 0.0
        budget = min(
            _EXPORT_STOP_BUDGET_MAX_SEC,
            max(
                min(_EXPORT_STOP_BUDGET_MIN_SEC, total),
                _EXPORT_STOP_BUDGET_FRACTION * total,
            ),
        )
        return min(budget, total)

    @staticmethod
    def _add_export_warning(
        warning_payload: Optional[dict[str, Any]],
        export_stats: Optional[ExportStats],
        *,
        close_timeout_sec: Optional[float] = None,
    ) -> Optional[dict[str, Any]]:
        """
        Attach export losses to the warning artifact.

        ``close_timeout_sec`` is set when the exporter's close was still
        running after that many seconds; the export block then says so even
        when no record was lost and ``close`` has not raised.
        """
        lost = export_stats is not None and bool(
            export_stats.dropped_batches
            or export_stats.failed_records
            or export_stats.skipped_items
            or export_stats.exporter_failed
        )
        if not lost and close_timeout_sec is None:
            return warning_payload

        if warning_payload is None:
            warning_payload = {
                "status": "warning",
                "completed_at": utc_now_iso(),
                "reason": "export_incomplete",
                "message": (
                    "Telemetry export did not write every admitted record."
                    if lost
                    else "Telemetry export did not finish closing."
                ),
            }
        export = export_stats.to_dict() if export_stats is not None else {}
        if close_timeout_sec is not None:
            export["close_finished"] = False
            export["close_error"] = (
                "exporter close did not finish within "
                f"{close_timeout_sec:.1f} s"
            )
        warning_payload["export"] = export
        return warning_payload

    @staticmethod
    def _add_sqlite_finalize_warning(
        warning_payload: Optional[dict[str, Any]],
        finalize_payload: Optional[dict[str, Any]],
    ) -> Optional[dict[str, Any]]:
        """Attach nonfatal SQLite finalize warnings to the warning artifact."""
        if not finalize_payload or finalize_payload.get("prune_ok", True):
            return warning_payload

        if warning_payload is None:
            warning_payload = {
                "status": "warning",
                "completed_at": utc_now_iso(),
                "message": (
                    "SQLite final retention prune failed; summary generation "
                    "continued because queued telemetry was written and "
                    "SQLite checkpoint/close succeeded."
                ),
            }
        warning_payload["sqlite_finalize"] = finalize_payload
        return warning_payload

    @staticmethod
    def _add_generate_summary_warning(
        warning_payload: Optional[dict[str, Any]],
        exc: Exception,
    ) -> Optional[dict[str, Any]]:
        """Record a nonfatal post-write summary-generation error.

        Reached only after verifying that ``final_summary.json`` has a new
        generation marker, so a later render/print error did not cost the
        artifact and must not fail the run.
        """
        if warning_payload is None:
            warning_payload = {
                "status": "warning",
                "completed_at": utc_now_iso(),
                "message": (
                    "Summary artifact was written, but summary generation "
                    "raised after the write; continuing without failing the "
                    "run."
                ),
            }
        warning_payload["generate_summary_error"] = str(exc)
        return warning_payload

    @staticmethod
    def _summary_generation_id(path: Path) -> Optional[str]:
        """Return the generation marker from a valid summary artifact."""
        payload = load_json_or_none(path)
        if not isinstance(payload, dict):
            return None
        generated_at = payload.get("generated_at")
        if not isinstance(generated_at, str) or not generated_at.strip():
            return None
        return generated_at

    def _summary_finalized(self) -> bool:
        """Return True once stop() has written the end-of-run summary."""
        return self._final_summary_written

    def _finished_ranks_snapshot(self) -> List[int]:
        """Return a sorted snapshot of finished global ranks (lock-safe).

        ``_finished_ranks`` is mutated under ``_drain_lock`` by the drain
        path; snapshotting under the same lock avoids a ``RuntimeError`` if a
        late/zombie drain mutates the dict mid-iteration.
        """
        with self._drain_lock:
            return sorted(self._finished_ranks)

    def _split_telemetry_payloads(self, msg: Any) -> List[Any]:
        """
        Admit payloads, consume control messages, return sampler telemetry.

        Rank-finished markers share the TCP transport with telemetry so workers
        do not need a second control channel. They are consumed here and never
        enter SQLite projection storage.

        This is the single admission point between the socket and SQLite:
        every payload, telemetry or control, passes ``_admit`` first, so a
        rank left over from another run can neither add rows nor mark one of
        this run's ranks finished.
        """
        items = msg if isinstance(msg, list) else [msg]
        telemetry: List[Any] = []
        for item in items:
            if not self._admit(item):
                continue
            control = parse_rank_finished(item)
            if control is not None:
                self._finished_ranks[control.global_rank] = control
            else:
                telemetry.append(item)

        if isinstance(msg, list):
            return [telemetry] if telemetry else []
        return telemetry

    def _admit(self, payload: Any) -> bool:
        """
        Return False for a payload stamped for a different run.

        The stamp is read from envelope ``meta`` or, for control and legacy
        flat payloads, from the top level. Each key is checked only when this
        aggregator enforces it and the payload carries it: ranks that predate
        the stamp send neither key and are always admitted. ``session_id`` is
        enforced when the launch path shares one run id with its ranks, and
        ``run_nonce`` when a single launcher started both sides. With
        ``admit_generated_session_id`` only explicit ids are enforced: a
        stamped id without a ``session_source`` counts as explicit.
        """
        if not isinstance(payload, Mapping):
            return True
        meta = payload.get("meta")
        stamp = meta if isinstance(meta, Mapping) else payload

        if self._stamp_mismatch(stamp) is None:
            return True
        sender: _ForeignSender = tuple(  # type: ignore[assignment]
            None if stamp.get(field) is None else str(stamp[field])
            for field in ("hostname", "pid", "session_id")
        )
        self._foreign_senders[sender] = (
            self._foreign_senders.get(sender, 0) + 1
        )
        return False

    def _stamp_mismatch(self, stamp: Mapping) -> Optional[str]:
        """
        Return the first stamp key that names another run, or None.

        The admission rule shared by ``_admit`` and the ``init()`` hello, so
        a hello is refused exactly when that sender's telemetry would be
        dropped. Reads only settings, so any thread may call it.
        """
        settings = self._settings
        enforce_session = settings.enforce_session_id and not (
            settings.admit_generated_session_id
            and stamp.get("session_source") == "generated"
        )
        expected = (
            (
                "session_id",
                str(settings.session_id or "") if enforce_session else "",
            ),
            ("run_nonce", str(settings.run_nonce or "")),
        )
        for key, want in expected:
            got = stamp.get(key)
            if want and got not in (None, "") and str(got) != want:
                return key
        return None

    def _reply_to_hello(self, message: Any) -> Optional[Dict[str, Any]]:
        """
        Answer a ``traceml.init()`` hello, or return None for anything else.

        Called by the TCP server for the first message of each connection.
        The ack says whether this aggregator would admit the sender's
        telemetry. A hello is never queued, so it reaches neither SQLite
        nor export, and a refused one is not counted as a foreign sender.
        """
        if not is_hello(message):
            return None
        return build_hello_ack_payload(
            session_id=str(self._settings.session_id or ""),
            traceml_version=__version__,
            mismatch=self._stamp_mismatch(message),
        )

    def _warn_foreign_senders(self) -> None:
        """Print one stderr warning naming every sender that was dropped."""
        with self._drain_lock:
            senders = dict(self._foreign_senders)
        if not senders:
            return

        def fmt(value: Any) -> str:
            return "?" if value in (None, "") else str(value)

        named = "; ".join(
            f"host={fmt(host)} pid={fmt(pid)} session={fmt(session)} "
            f"({count})"
            for (host, pid, session), count in sorted(
                senders.items(), key=lambda item: str(item[0])
            )
        )
        try:
            print(
                f"[TraceML] WARNING: ignored {sum(senders.values())} "
                f"payload(s) from another TraceML run: {named}. A training "
                "process from an earlier run may still be running; stop it "
                "so it no longer sends telemetry to this run.",
                file=sys.stderr,
                flush=True,
            )
        except Exception:
            # Best-effort diagnostics must not interrupt finalization.
            pass

    def _settle_end_of_run_telemetry(
        self, timeout_sec: float
    ) -> Optional[dict[str, Any]]:
        """
        Drain late telemetry before final SQLite close.

        The aggregator keeps TCP open during this phase because worker ranks can
        finish at slightly different times on multi-node jobs. Finalization
        proceeds once all expected ranks sent a rank-finished marker, once no
        rank connection is still open, or when the caller's deadline expires.

        A rank that was killed never sends its marker, and a rank whose
        connection has closed cannot send anything more, so waiting on it would
        only hold the aggregator port for the rest of the budget.
        """
        deadline = time.monotonic() + max(0.0, float(timeout_sec))
        quiet_sec = 0.5
        reason = "timeout"
        # Back-compat: workers from older releases do not send a rank_finished
        # marker, so _finished_ranks never reaches expected_world_size. They
        # still end this loop once their connections close, and then emit a
        # nonfatal "missing ranks" warning.
        while time.monotonic() < deadline:
            self._drain_tcp()
            all_finished = (
                len(self._finished_ranks) >= self._expected_world_size
            )
            if all_finished or self._tcp_server.open_connections() == 0:
                # Wait one quiet window so frames still in flight are taken.
                remaining = max(0.0, deadline - time.monotonic())
                if not self._tcp_server.wait_for_data(
                    timeout=min(quiet_sec, remaining)
                ):
                    self._drain_tcp()
                    if all_finished:
                        return None
                    reason = "ranks_disconnected"
                    break
                continue

            remaining = max(0.0, deadline - time.monotonic())
            if remaining <= 0.0:
                break
            self._tcp_server.wait_for_data(timeout=min(quiet_sec, remaining))

        self._drain_tcp()
        if len(self._finished_ranks) >= self._expected_world_size:
            return None

        missing = [
            rank
            for rank in range(self._expected_world_size)
            if rank not in self._finished_ranks
        ]
        if reason == "ranks_disconnected":
            message = (
                "Every rank connection closed before all ranks reported "
                "finished; finalizing without the missing ranks."
            )
        else:
            message = (
                "Timed out waiting for all ranks to report finished before "
                "end-of-run finalization."
            )
        warning = {
            "status": "warning",
            "completed_at": utc_now_iso(),
            "reason": reason,
            "message": message,
            "expected_world_size": self._expected_world_size,
            "finished_ranks": self._finished_ranks_snapshot(),
            "missing_ranks": missing,
        }
        try:
            self._logger.warning("[TraceML] %s", warning["message"])
        except Exception:
            # Best-effort warning emission: logging failures must not interrupt
            # finalization or alter the warning payload returned to callers.
            pass
        return warning

    @staticmethod
    def _write_finalization_artifact(
        session_root: Path,
        filename: str,
        payload: dict[str, Any],
    ) -> None:
        """Write a finalization diagnostic artifact under ``aggregator/``."""
        try:
            path = Path(session_root).resolve() / "aggregator" / filename
            write_json_atomic(path, payload)
        except Exception as exc:
            _LOGGER.warning(
                "[TraceML] Failed to write finalization artifact '%s': %s",
                filename,
                exc,
            )

    def _write_exporter_startup_marker(self, exc: BaseException) -> None:
        """
        Record an exporter that could not be built, or that failed to open
        in telemetry mode (best effort).
        """
        session_root = Path(str(self._settings.logs_dir)).resolve() / str(
            self._settings.session_id or "default"
        )
        self._write_finalization_artifact(
            session_root,
            _EXPORTER_STARTUP_FAILED_NAME,
            {
                "status": "error",
                "failed_at": utc_now_iso(),
                "reason": "exporter_startup_failed",
                "exporter": str(self._settings.exporter or "").strip(),
                "error": str(exc),
            },
        )

    def _settle_telemetry(self, timeout_sec: float) -> bool:
        """
        Best-effort drain of in-flight telemetry before first final summary.

        This waits until TCP input is quiet for a short window or until the
        timeout expires, then flushes SQLite history.
        """
        deadline = time.monotonic() + float(timeout_sec)
        quiet_sec = min(0.5, max(0.0, float(timeout_sec)))

        while time.monotonic() < deadline:
            self._drain_tcp()
            remaining = max(0.0, deadline - time.monotonic())
            if not self._tcp_server.wait_for_data(
                timeout=min(quiet_sec, remaining)
            ):
                self._drain_tcp()
                return bool(self._sqlite_writer.force_flush(remaining))

        self._drain_tcp()
        return bool(self._sqlite_writer.force_flush(0.0))

    def _loop(self) -> None:
        """
        Run the event-driven drain and display tick loop.

        The loop blocks on ``TCPServer.wait_for_data()`` rather than sleeping
        for a fixed interval.  This means the aggregator drains new messages
        as soon as they arrive over TCP — reducing end-to-end ingestion latency
        from up to ``render_interval_sec`` down to near-zero.

        The display driver tick is still rate-limited to at most once per
        ``render_interval_sec`` so the UI cadence is unchanged.
        """
        interval_sec = float(self._settings.render_interval_sec)
        last_tick_ts = 0.0

        while not self._stop_event.is_set():
            # Wake immediately when data arrives, or after interval_sec at most.
            self._tcp_server.wait_for_data(timeout=interval_sec)
            self._drain_tcp()

            # Rate-limit the UI tick to interval_sec cadence.
            now = time.monotonic()
            if now - last_tick_ts >= interval_sec:
                self._tick()
                last_tick_ts = now

        # Final drain and final display tick on shutdown.
        self._drain_tcp()
        self._tick()

    def _tick(self) -> None:
        """Update configured local analysis and display components."""
        if self._summary_service is not None:
            _safe(
                self._logger,
                "Final summary service poll failed",
                self._summary_service.poll,
            )
        _safe(
            self._logger,
            "Display driver tick failed",
            self._display_driver.tick,
        )
