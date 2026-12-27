"""
Client-side helper for requesting and reading a finalized TraceML summary.

This module backs the public `traceml.summary()` and `traceml.final_summary()`
APIs. It does not generate summaries locally. Instead, it requests a fresh
summary from the aggregator process and reads the published summary artifact.
"""

import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

from traceml_ai.reporting.terminal_card.card import colorize_stored_card
from traceml_ai.sdk.protocol import (
    build_final_summary_request,
    get_final_summary_html_path,
    get_final_summary_json_path,
    get_final_summary_request_path,
    get_final_summary_response_path,
    get_final_summary_txt_path,
    is_primary_rank,
    load_json_or_none,
    request_to_json,
    resolve_session_context_from_env,
)
from traceml_ai.sdk.summary_projection import compact_summary
from traceml_ai.utils.atomic_io import write_json_atomic

# Upper bound on how long a summary call waits for this rank's sampler to
# publish its pending steps before it asks the aggregator.
_FLUSH_TIMEOUT_SEC = 2.0

# Largest step number the telemetry database can store (SQLite INTEGER).
_MAX_STEP = 2**63 - 1


def _read_text_or_empty(path: Path) -> str:
    """
    Read a text file if possible, otherwise return an empty string.
    """
    try:
        return Path(path).read_text(encoding="utf-8")
    except Exception:
        return ""


def _print_summary_text(
    text: str,
    summary: Dict[str, Any],
    session_root: Path,
) -> None:
    """
    Print the stored summary card, colorized when stdout is a terminal.

    The stored text stays the source of truth: colorization only applies when
    the card rebuilt from ``summary`` reproduces it exactly, so this can never
    change what is printed beyond the escape codes.
    """
    try:
        html_written = get_final_summary_html_path(session_root).is_file()
        text = colorize_stored_card(
            text,
            summary,
            session_root=str(session_root),
            write_html=html_written,
        )
    except Exception:
        pass
    print(text)


def _print_step_summary_text(summary: Dict[str, Any]) -> None:
    """Print a step summary; a broken stdout must not stop training."""
    try:
        print(summary.get("text", ""), flush=True)
    except Exception as exc:
        try:
            print(
                f"[TraceML] WARNING: could not print the summary ({exc})",
                file=sys.stderr,
            )
        except Exception:
            pass


def _live_runtime_handle() -> Any:
    """Return this process's live TraceML runtime handle, or None."""
    try:
        from traceml_ai.runtime.lifecycle import get_active_runtime_handle

        handle = get_active_runtime_handle()
        if handle is not None and handle.is_live:
            return handle
    except Exception:
        pass
    return None


def _load_existing_final_summary(
    session_root: Path,
    *,
    print_text: bool,
) -> Optional[Dict[str, Any]]:
    """Load existing canonical final-summary artifacts when available."""
    summary = load_json_or_none(get_final_summary_json_path(session_root))
    if summary is None:
        return None

    if print_text:
        text = _read_text_or_empty(get_final_summary_txt_path(session_root))
        if text:
            _print_summary_text(text, summary, session_root)

    return summary


def final_summary(
    *,
    timeout_sec: float = 30.0,
    poll_interval_sec: float = 0.1,
    print_text: bool = False,
    rank0_only: bool = True,
    through_step: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """
    Request and return the full final_summary.json payload for this session.

    Most users should call ``traceml.summary()`` for compact W&B/MLflow-friendly
    scalar output. Use this function when you need the full structured report.

    Parameters
    ----------
    timeout_sec:
        Maximum time to wait for the aggregator to process the request.
    poll_interval_sec:
        Poll interval while waiting for the response.
    print_text:
        If True, print the final summary text artifact after it is generated.
    rank0_only:
        If True, return ``None`` on non-zero ranks.
    through_step:
        Last training step to include, in TraceML's own step count. That
        count starts again in a resumed run, so a trainer's ``global_step``
        can be higher. The report then ends at that step and has a
        ``step_coverage`` entry that says whether every expected rank
        completed it, with the steps and ranks included. The call does not
        wait for missing measurements. By default the report covers whatever
        data has arrived.

    Returns
    -------
    Optional[Dict[str, Any]]
        Parsed final summary JSON, or ``None`` on non-zero ranks when
        `rank0_only=True`.

    Raises
    ------
    RuntimeError
        If TraceML session context is unavailable, history is disabled, the
        aggregator reports an error, or the request times out.
    ValueError
        If ``through_step`` is not an integer from 0 to 2**63 - 1.
    """
    if through_step is not None and (
        isinstance(through_step, bool)
        or not isinstance(through_step, int)
        or not 0 <= through_step <= _MAX_STEP
    ):
        raise ValueError(
            "through_step must be a non-negative integer up to 2**63 - 1"
        )

    if rank0_only and not is_primary_rank():
        return None

    ctx = resolve_session_context_from_env()
    if not ctx.history_enabled:
        raise RuntimeError(
            "TraceML summary APIs require local history, but history is "
            "disabled for this session."
        )

    handle = _live_runtime_handle()
    if handle is None:
        # No training runs in this process, so a saved report can answer.
        existing = (
            _load_existing_final_summary(
                ctx.session_root,
                print_text=print_text,
            )
            if through_step is None
            else None
        )
        if existing is not None:
            return existing
    else:
        # Training is still running: publish this rank's steps since its
        # last sampler tick, then ask the aggregator for a fresh report.
        flush_timeout = min(float(timeout_sec), _FLUSH_TIMEOUT_SEC)
        if not handle.flush_pending_telemetry(flush_timeout):
            print(
                "[TraceML] WARNING: this rank's sampler did not publish "
                f"within {flush_timeout:g}s, so its pending steps may be "
                "missing from the summary.",
                file=sys.stderr,
            )

    request = build_final_summary_request(through_step)
    request_path = get_final_summary_request_path(ctx.session_root)
    response_path = get_final_summary_response_path(ctx.session_root)

    write_json_atomic(request_path, request_to_json(request))

    deadline = time.time() + float(timeout_sec)
    while time.time() < deadline:
        response = load_json_or_none(response_path)
        if response and response.get("request_id") == request.request_id:
            status = str(response.get("status", "")).strip().lower()
            if status != "ok":
                raise RuntimeError(
                    response.get("error")
                    or "Aggregator failed to generate final summary."
                )

            summary_json_path = response.get("summary_json_path")
            if not summary_json_path:
                raise RuntimeError(
                    "Aggregator response did not include summary_json_path."
                )

            summary = load_json_or_none(Path(summary_json_path))
            if summary is None:
                raise RuntimeError(
                    f"Final summary JSON could not be read: {summary_json_path}"
                )

            # The aggregator returned an earlier summary after a failed
            # refresh.
            warning = response.get("warning")
            if warning:
                print(f"[TraceML] WARNING: {warning}", file=sys.stderr)

            if print_text:
                if through_step is not None:
                    _print_step_summary_text(summary)
                summary_txt_path = response.get("summary_txt_path")
                if summary_txt_path:
                    text = _read_text_or_empty(Path(summary_txt_path))
                    if text:
                        _print_summary_text(
                            text,
                            summary,
                            Path(summary_txt_path).parent,
                        )

            return summary

        time.sleep(float(poll_interval_sec))

    raise RuntimeError(
        "Timed out waiting for TraceML final summary from the aggregator."
    )


def summary(
    *,
    timeout_sec: float = 30.0,
    poll_interval_sec: float = 0.1,
    print_text: bool = False,
    rank0_only: bool = True,
) -> Optional[Dict[str, Any]]:
    """
    Return a compact tracker-friendly TraceML summary for the current session.

    The returned dict is flat and intended for experiment trackers such as W&B,
    MLflow, and internal dashboards. Use ``final_summary()`` when you need the
    complete structured JSON artifact.
    """
    payload = final_summary(
        timeout_sec=timeout_sec,
        poll_interval_sec=poll_interval_sec,
        print_text=print_text,
        rank0_only=rank0_only,
    )
    return compact_summary(payload)
