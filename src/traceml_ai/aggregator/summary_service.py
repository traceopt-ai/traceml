"""
On-demand final summary service for the TraceML aggregator.

This service watches for a file-based final-summary request, flushes persisted
history, generates a fresh final summary, writes canonical summary artifacts,
and publishes a small response file for the requesting process to read.
"""

import threading
from pathlib import Path
from typing import Any, Callable, Optional

from traceml_ai.reporting.final import (
    build_summary_payload,
    generate_summary,
)
from traceml_ai.sdk.protocol import (
    FinalSummaryResponse,
    get_final_summary_json_path,
    get_final_summary_request_path,
    get_final_summary_response_path,
    get_final_summary_txt_path,
    get_step_summary_json_path,
    load_json_or_none,
    response_to_json,
    utc_now_iso,
)
from traceml_ai.telemetry.retention import DEFAULT_HISTORY_RETENTION_S
from traceml_ai.utils.atomic_io import write_json_atomic


class FinalSummaryService:
    """
    Aggregator-side service that handles on-demand final-summary requests.
    """

    def __init__(
        self,
        logger: Any,
        session_root: Path,
        db_path: str,
        flush_history: Callable[[float], bool],
        settle_telemetry: Optional[Callable[[float], bool]] = None,
        history_retention_s: float = DEFAULT_HISTORY_RETENTION_S,
        write_html: bool = False,
        profile: str = "run",
        summary_lock: Optional[threading.Lock] = None,
        summary_finalized: Optional[Callable[[], bool]] = None,
        expected_world_size: Optional[int] = None,
    ) -> None:
        self._logger = logger
        self._session_root = Path(session_root).resolve()
        self._db_path = str(db_path)
        self._flush_history = flush_history
        self._settle_telemetry = settle_telemetry
        self._history_retention_s = float(history_retention_s)
        self._write_html = bool(write_html)
        self._profile = str(profile)
        self._last_request_id: Optional[str] = None
        # Built answer whose write failed, so a retry does not rebuild it.
        self._unsent_step_response: Optional[FinalSummaryResponse] = None
        # Shared with the aggregator's end-of-run generation, so it cannot run
        # between this service's existence check and its generation.
        self._summary_lock = summary_lock or threading.Lock()
        # True once the end-of-run summary has been written. None keeps the
        # older behaviour of always reusing an existing artifact.
        self._summary_finalized = summary_finalized
        self._expected_world_size = expected_world_size

    def poll(self) -> None:
        """
        Check for a new final-summary request and handle it once.
        """
        request_path = get_final_summary_request_path(self._session_root)
        request = load_json_or_none(request_path)
        if not request:
            return

        request_id = str(request.get("request_id", "")).strip()
        if not request_id or request_id == self._last_request_id:
            return

        self._handle_request(
            request_id=request_id,
            through_step=request.get("through_step"),
        )

    def _handle_request(
        self,
        *,
        request_id: str,
        through_step: Optional[int] = None,
    ) -> None:
        """
        Handle one request while holding the shared summary lock.
        """
        with self._summary_lock:
            if through_step is not None:
                self._handle_step_request_locked(
                    request_id=request_id,
                    through_step=through_step,
                )
                return
            self._handle_request_locked(request_id=request_id)

    def _handle_step_request_locked(
        self,
        *,
        request_id: str,
        through_step: int,
    ) -> None:
        """
        Publish a summary through one step in its own JSON artifact.

        The canonical artifacts are left alone: they describe the whole run,
        and later calls may reuse them.
        """
        response = self._unsent_step_response
        if response is None or response.request_id != request_id:
            response = self._build_step_response(request_id, through_step)
            self._unsent_step_response = response
        write_json_atomic(
            get_final_summary_response_path(self._session_root),
            response_to_json(response),
        )
        self._unsent_step_response = None
        self._last_request_id = request_id

    def _build_step_response(
        self,
        request_id: str,
        through_step: int,
    ) -> FinalSummaryResponse:
        """Write the step's JSON artifact and return the answer to publish."""
        try:
            step = int(through_step)
            if not self._settle_before_generation(5.0):
                raise RuntimeError(
                    "Timed out while waiting for TraceML telemetry to settle."
                )
            payload = build_summary_payload(
                self._db_path,
                session_root=str(self._session_root),
                history_retention_s=self._history_retention_s,
                profile=self._profile,
                through_step=step,
                expected_world_size=self._expected_world_size,
            )
            path = get_step_summary_json_path(self._session_root, step)
            write_json_atomic(path, payload)
            return FinalSummaryResponse(
                request_id=request_id,
                status="ok",
                completed_at=utc_now_iso(),
                summary_json_path=str(path),
            )
        except Exception as exc:
            try:
                self._logger.exception("[TraceML] Step summary request failed")
            except Exception:
                pass
            return FinalSummaryResponse(
                request_id=request_id,
                status="error",
                completed_at=utc_now_iso(),
                error=str(exc),
            )

    def _handle_request_locked(self, *, request_id: str) -> None:
        """
        Flush history, generate a fresh summary, and publish the response.
        """
        response_path = get_final_summary_response_path(self._session_root)
        had_summary = False

        try:
            had_summary = self._summary_exists()
            if had_summary and self._can_reuse_summary():
                self._write_ok_response(response_path, request_id=request_id)
                self._last_request_id = request_id
                return

            settled = self._settle_before_generation(5.0)
            if not settled:
                raise RuntimeError(
                    "Timed out while waiting for TraceML telemetry to settle."
                )

            generate_summary(
                self._db_path,
                session_root=str(self._session_root),
                print_to_stdout=False,
                history_retention_s=self._history_retention_s,
                write_html=self._write_html,
                profile=self._profile,
            )

            self._write_ok_response(response_path, request_id=request_id)
            self._last_request_id = request_id

        except Exception as exc:
            try:
                self._logger.exception(
                    "[TraceML] Final summary request failed"
                )
            except Exception:
                pass

            if had_summary and self._summary_is_readable():
                # The refresh failed, but the earlier report is still valid.
                self._write_ok_response(
                    response_path,
                    request_id=request_id,
                    warning=(
                        "Returned the previous summary because the refresh "
                        f"failed ({exc})"
                    ),
                )
                self._last_request_id = request_id
                return

            response = FinalSummaryResponse(
                request_id=request_id,
                status="error",
                completed_at=utc_now_iso(),
                summary_json_path=None,
                summary_txt_path=None,
                error=str(exc),
            )
            write_json_atomic(response_path, response_to_json(response))
            self._last_request_id = request_id

    def _summary_exists(self) -> bool:
        """Return True when the canonical JSON artifact already exists."""
        return get_final_summary_json_path(self._session_root).is_file()

    def _summary_is_readable(self) -> bool:
        """Return True when the canonical JSON artifact parses."""
        path = get_final_summary_json_path(self._session_root)
        return load_json_or_none(path) is not None

    def _can_reuse_summary(self) -> bool:
        """
        Return True when an existing artifact can answer a request.

        Until the end-of-run summary is written, an existing artifact can be
        an earlier report that misses later telemetry, so each request
        regenerates it instead.
        """
        if self._summary_finalized is None:
            return True
        return bool(self._summary_finalized())

    def _settle_before_generation(self, timeout_sec: float) -> bool:
        """Best-effort telemetry settle before summary generation."""
        if self._settle_telemetry is not None:
            return bool(self._settle_telemetry(float(timeout_sec)))
        return bool(self._flush_history(float(timeout_sec)))

    def _write_ok_response(
        self,
        response_path: Path,
        *,
        request_id: str,
        warning: Optional[str] = None,
    ) -> None:
        """Publish an OK response pointing at canonical summary artifacts."""
        response = FinalSummaryResponse(
            request_id=request_id,
            status="ok",
            completed_at=utc_now_iso(),
            summary_json_path=str(
                get_final_summary_json_path(self._session_root)
            ),
            summary_txt_path=str(
                get_final_summary_txt_path(self._session_root)
            ),
            error=None,
            warning=warning,
        )
        write_json_atomic(response_path, response_to_json(response))
