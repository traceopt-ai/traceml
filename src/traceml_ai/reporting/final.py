# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Final end-of-run report orchestration."""

from __future__ import annotations

import sqlite3
import sys
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from traceml_ai.core.summaries import SummaryResult
from traceml_ai.loggers.error_log import get_error_logger
from traceml_ai.measurements.reader import read_recent
from traceml_ai.measurements.window import (
    AnalysisWindow,
    read_step_coverage,
    resolve_analysis_window,
)
from traceml_ai.reporting.analysis_window import (
    build_analysis_window_payload,
    build_analysis_window_payload_from_connection,
)
from traceml_ai.reporting.dataloader_config import read_dataloader_config
from traceml_ai.reporting.primary_diagnosis import build_primary_diagnosis
from traceml_ai.reporting.run_context import load_run_manifest_projection
from traceml_ai.reporting.schema import empty_section_payload
from traceml_ai.reporting.sections.base import SummarySection
from traceml_ai.reporting.sections.process import ProcessSummarySection
from traceml_ai.reporting.sections.step_memory import StepMemorySummarySection
from traceml_ai.reporting.sections.step_time import StepTimeSummarySection
from traceml_ai.reporting.sections.system import SystemSummarySection
from traceml_ai.reporting.terminal_card.card import (
    build_card_from_payload,
    build_fallback_card,
    card_hints,
    card_to_plain,
    colorize_stored_card,
)
from traceml_ai.sdk.protocol import (
    get_final_summary_html_path,
    get_final_summary_json_path,
    get_final_summary_txt_path,
    utc_now_iso,
)
from traceml_ai.telemetry.retention import DEFAULT_HISTORY_RETENTION_S
from traceml_ai.utils.atomic_io import write_json_atomic, write_text_atomic

# Version 2.0 uses integer Unix-nanosecond analysis bounds. Version 2.1 adds
# the optional ``step_time.distributions`` block and the ``step_coverage`` and
# ``dataloader_config`` entries.
SCHEMA_VERSION = 2.1

DEFAULT_PROFILE = "run"


def _log_final_report_error(message: str, exc: Exception) -> None:
    """Log final-report failures without raising from cleanup paths."""
    try:
        get_error_logger("FinalReport").exception("[TraceML] %s", message)
    except Exception:
        pass


@dataclass(frozen=True)
class FunctionSummarySection:
    """Summary section backed by a function."""

    name: str
    builder: Callable[..., Dict[str, Any]]

    def build(self, db_path: str) -> SummaryResult:
        """Build one summary section from the SQLite database path."""
        payload = self.builder(db_path, print_to_stdout=False)
        return SummaryResult(
            section=self.name,
            payload=dict(payload or {}),
            text=str((payload or {}).get("card", "")),
        )


def _safe_int(value: Any, *, allow_zero: bool = True) -> Optional[int]:
    """Return an int when a JSON value is numeric enough for metadata."""
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except Exception:
        return None
    if parsed < 0 or (parsed == 0 and not allow_zero):
        return None
    return parsed


def _section_metadata(section: Dict[str, Any]) -> Dict[str, Any]:
    """Return a section metadata mapping when present."""
    metadata = section.get("metadata") if isinstance(section, dict) else None
    return dict(metadata) if isinstance(metadata, dict) else {}


def _section_group_rows(section: Dict[str, Any]) -> Dict[str, Any]:
    """Return section group rows when present."""
    groups = section.get("groups") if isinstance(section, dict) else None
    if not isinstance(groups, dict):
        return {}
    rows = groups.get("rows")
    return dict(rows) if isinstance(rows, dict) else {}


def _final_meta_mode(sections: Sequence[Dict[str, Any]]) -> str:
    """Infer run mode from already-built section metadata."""
    saw_single_node = False
    for section in sections:
        mode = str(_section_metadata(section).get("mode") or "")
        if mode == "multi_node":
            return "multi_node"
        if mode == "single_node":
            saw_single_node = True
    return "single_node" if saw_single_node else "no_data"


def _final_meta_world_size(
    sections: Sequence[Dict[str, Any]],
) -> Optional[int]:
    """Infer observed world size from section metadata and rank identities."""
    candidates: List[int] = []
    for section in sections:
        metadata = _section_metadata(section)
        for key in ("global_ranks_seen", "global_ranks_used"):
            value = _safe_int(metadata.get(key), allow_zero=False)
            if value is not None:
                candidates.append(value)

        groups = section.get("groups") if isinstance(section, dict) else None
        group_by = groups.get("by") if isinstance(groups, dict) else None
        rows = _section_group_rows(section)
        if group_by == "global_rank" and rows:
            candidates.append(len(rows))

        for group_row in rows.values():
            if not isinstance(group_row, dict):
                continue
            identity = group_row.get("identity")
            if not isinstance(identity, dict):
                continue
            value = _safe_int(identity.get("world_size"), allow_zero=False)
            if value is not None:
                candidates.append(value)

    return max(candidates) if candidates else None


def _final_meta_nodes_observed(
    system_summary: Dict[str, Any],
    sections: Sequence[Dict[str, Any]],
) -> Optional[int]:
    """Infer observed node count from system metadata or row identities."""
    value = _safe_int(
        _section_metadata(system_summary).get("nodes_observed"),
        allow_zero=True,
    )
    if value is not None:
        return value

    node_ranks = set()
    for section in sections:
        for group_row in _section_group_rows(section).values():
            if not isinstance(group_row, dict):
                continue
            identity = group_row.get("identity")
            if not isinstance(identity, dict):
                continue
            node_rank = _safe_int(identity.get("node_rank"), allow_zero=True)
            if node_rank is not None:
                node_ranks.add(node_rank)
    return len(node_ranks) if node_ranks else None


def _final_meta_gpus_observed(
    system_summary: Dict[str, Any],
) -> Optional[int]:
    """Return the GPU count System telemetry observed, or None.

    The world size is not a GPU count: CPU ranks and several ranks per GPU
    both break that equation, so a missing System count stays unknown.
    """
    return _safe_int(
        _section_metadata(system_summary).get("gpus_observed"),
        allow_zero=True,
    )


def _build_final_meta(
    *,
    run_name: Optional[str],
    system_summary: Dict[str, Any],
    process_summary: Dict[str, Any],
    step_time_summary: Dict[str, Any],
    step_memory_summary: Dict[str, Any],
) -> Dict[str, Any]:
    """Build run-level identity and observed topology metadata."""
    sections = (
        system_summary,
        process_summary,
        step_time_summary,
        step_memory_summary,
    )
    mode = _final_meta_mode(sections)
    world_size = _final_meta_world_size(sections)
    return {
        "run_name": run_name,
        "mode": mode,
        "world_size": world_size,
        "nodes_observed": _final_meta_nodes_observed(
            system_summary,
            sections,
        ),
        "gpus_observed": _final_meta_gpus_observed(system_summary),
    }


def _build_final_summary_text(
    payload: Dict[str, Any],
    *,
    profile: str = DEFAULT_PROFILE,
    session_root: Optional[str] = None,
    write_html: bool = False,
) -> str:
    """
    Build the printed end-of-run card from an already-built payload.

    Reporting runs during aggregator shutdown, so a rendering failure must
    degrade to a minimal verdict card instead of raising.
    """
    try:
        return card_to_plain(
            build_card_from_payload(
                payload,
                profile=profile,
                session_root=session_root,
                write_html=write_html,
            )
        )
    except Exception as exc:
        _log_final_report_error("Final summary card failed", exc)

    try:
        return card_to_plain(
            build_fallback_card(
                profile=profile,
                primary_diagnosis=payload.get("primary_diagnosis") or {},
                **card_hints(
                    session_root,
                    write_html=write_html,
                    step_coverage=payload.get("step_coverage"),
                ),
            )
        )
    except Exception as exc:
        _log_final_report_error("Final summary fallback card failed", exc)
        return ""


def _stdout_card_text(
    payload: Dict[str, Any],
    *,
    session_root: Optional[str],
    write_html: bool,
) -> str:
    """Return the stdout rendering: ANSI on a terminal, plain otherwise."""
    return colorize_stored_card(
        str(payload.get("text", "")),
        payload,
        session_root=session_root,
        write_html=write_html,
    )


def _fallback_section_result(section: SummarySection) -> SummaryResult:
    """Return a stable section payload when one section fails."""
    name = str(getattr(section, "name", "unknown"))
    index_by = "node_rank" if name == "system" else "global_rank"
    payload = empty_section_payload(section_name=name, index_by=index_by)
    return SummaryResult(
        section=name,
        payload=payload,
        text=str(payload.get("card", "")),
    )


@dataclass(frozen=True)
class FinalReportGenerator:
    """
    Build TraceML's final summary payload from registered sections.

    ``sections`` is ordered because final-summary text and JSON key order are
    intentionally stable for users and compare tooling.
    """

    sections: Sequence[SummarySection]
    analysis_window: Optional[AnalysisWindow] = None

    def generate(
        self,
        db_path: str,
        *,
        session_root: Optional[str] = None,
        profile: str = DEFAULT_PROFILE,
        write_html: bool = False,
    ) -> Dict[str, Any]:
        """
        Generate the structured final summary payload.

        Section failures are isolated and logged. A failed section contributes
        a schema-valid ``NO DATA`` payload so one broken report domain does
        not prevent artifact generation during aggregator shutdown.

        ``profile`` and ``write_html`` are presentation inputs for the printed
        card only; they do not change the JSON contract.
        """
        results: Dict[str, SummaryResult] = {}
        for section in self.sections:
            try:
                result = section.build(db_path)
            except Exception as exc:
                _log_final_report_error(
                    "Final summary section failed: "
                    f"{getattr(section, 'name', section)}",
                    exc,
                )
                result = _fallback_section_result(section)
            results[result.section] = result

        analysis_window_payload = (
            build_analysis_window_payload(db_path, self.analysis_window)
            if self.analysis_window is not None
            else None
        )
        return self._build_payload(
            results,
            analysis_window_payload=analysis_window_payload,
            session_root=session_root,
            profile=profile,
            write_html=write_html,
        )

    def _build_payload(
        self,
        results: Dict[str, SummaryResult],
        *,
        analysis_window_payload: Optional[Dict[str, Any]],
        session_root: Optional[str],
        profile: str,
        write_html: bool,
        step_coverage: Optional[Dict[str, Any]] = None,
        dataloader_config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Assemble the unchanged public report from built sections."""
        system_summary = dict(
            results.get("system", SummaryResult("system")).payload
        )
        process_summary = dict(
            results.get("process", SummaryResult("process")).payload
        )
        step_time_summary = dict(
            results.get("step_time", SummaryResult("step_time")).payload
        )
        step_memory_summary = dict(
            results.get("step_memory", SummaryResult("step_memory")).payload
        )

        primary_diagnosis = build_primary_diagnosis(
            system_summary=system_summary,
            process_summary=process_summary,
            step_time_summary=step_time_summary,
            step_memory_summary=step_memory_summary,
        )
        manifest_projection = load_run_manifest_projection(session_root)

        payload: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "generated_at": utc_now_iso(),
            # Never promote a bounded telemetry interval to full-run duration.
            "duration_s": manifest_projection.duration_s,
            "analysis_window": analysis_window_payload,
            "meta": _build_final_meta(
                run_name=manifest_projection.run_name,
                system_summary=system_summary,
                process_summary=process_summary,
                step_time_summary=step_time_summary,
                step_memory_summary=step_memory_summary,
            ),
            "run_context": manifest_projection.run_context,
            "primary_diagnosis": primary_diagnosis,
            "system": system_summary,
            "process": process_summary,
            "step_time": step_time_summary,
            "step_memory": step_memory_summary,
            "text": "",
        }
        if step_coverage is not None:
            payload["step_coverage"] = step_coverage
        if dataloader_config is not None:
            payload["dataloader_config"] = dataloader_config
        payload["text"] = _build_final_summary_text(
            payload,
            profile=profile,
            session_root=session_root,
            write_html=write_html,
        )
        return payload


def build_final_report_generator(
    *,
    analysis_window: Optional[AnalysisWindow] = None,
) -> FinalReportGenerator:
    """Build the standard final-report generator."""
    return FinalReportGenerator(
        sections=(
            SystemSummarySection(analysis_window=analysis_window),
            ProcessSummarySection(analysis_window=analysis_window),
            StepTimeSummarySection(analysis_window=analysis_window),
            StepMemorySummarySection(analysis_window=analysis_window),
        ),
        analysis_window=analysis_window,
    )


DEFAULT_FINAL_REPORT_GENERATOR = build_final_report_generator()


def build_summary_payload(
    db_path: str,
    *,
    generator: Optional[FinalReportGenerator] = None,
    session_root: Optional[str] = None,
    history_retention_s: float = DEFAULT_HISTORY_RETENTION_S,
    profile: str = DEFAULT_PROFILE,
    write_html: bool = False,
    through_step: Optional[int] = None,
    expected_world_size: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Build the structured final summary payload for one session database.

    ``through_step`` leaves out later steps and adds ``step_coverage``, which
    says whether each of ``expected_world_size`` ranks completed that step.
    A custom ``generator`` selects its own data and ignores both.
    """
    if generator is not None:
        return generator.generate(
            db_path,
            session_root=session_root,
            profile=profile,
            write_html=write_html,
        )

    with closing(sqlite3.connect(db_path)) as connection:
        connection.execute("BEGIN")
        try:
            analysis_window = resolve_analysis_window(
                connection,
                retention_s=history_retention_s,
                through_step=through_step,
            )
            step_coverage = (
                read_step_coverage(
                    connection,
                    analysis_window,
                    through_step=through_step,
                    expected_world_size=expected_world_size,
                )
                if through_step is not None
                else None
            )
            measurements = read_recent(connection, analysis_window)
            dataloader_config = read_dataloader_config(
                connection,
                through_step=through_step,
            )
            analysis_window_payload = (
                build_analysis_window_payload_from_connection(
                    connection,
                    analysis_window,
                )
            )
        finally:
            if connection.in_transaction:
                connection.rollback()

    standard_generator = build_final_report_generator(
        analysis_window=analysis_window,
    )
    results: Dict[str, SummaryResult] = {}
    for section in standard_generator.sections:
        name = section.name
        try:
            error = measurements.errors.get(name)
            if error is not None:
                raise error
            data = getattr(measurements, name)
            if data is None:
                raise RuntimeError(f"Missing {name} measurements")
            result = section.build_from_data(data)  # type: ignore[attr-defined]
        except Exception as exc:
            _log_final_report_error(
                f"Final summary section failed: {name}",
                exc,
            )
            result = _fallback_section_result(section)
        results[result.section] = result

    return standard_generator._build_payload(
        results,
        analysis_window_payload=analysis_window_payload,
        session_root=session_root,
        profile=profile,
        write_html=write_html,
        step_coverage=step_coverage,
        dataloader_config=dataloader_config,
    )


def _write_html_artifact(payload: Dict[str, Any], session_root: Path) -> None:
    """
    Render and write the optional HTML report (best-effort).

    Runs after the JSON/TXT artifacts so that a rendering failure can never
    block them. Any failure is logged and reported to stderr, never raised.
    """
    try:
        from traceml_ai.reporting import html as html_report

        html_report.write_html_report(
            payload,
            get_final_summary_html_path(session_root),
        )
    except Exception as exc:  # best-effort: never break the run
        _log_final_report_error("HTML report failed", exc)
        try:
            print(f"[TraceML] HTML report failed: {exc}", file=sys.stderr)
        except Exception:
            pass


def write_summary_artifacts(
    *,
    db_path: str,
    payload: Dict[str, Any],
    session_root: Optional[str] = None,
    write_html: bool = False,
) -> None:
    """
    Write final summary artifacts to disk.

    Artifacts written
    -----------------
    - legacy DB-adjacent artifacts for compatibility
    - canonical session-root artifacts for public API consumers
    - optional self-contained HTML report (``write_html``, best-effort)
    """
    final_text = str(payload.get("text", ""))

    legacy_json_path = Path(str(db_path) + "_summary_card.json").resolve()
    legacy_txt_path = Path(str(db_path) + "_summary_card.txt").resolve()

    write_json_atomic(legacy_json_path, payload)
    write_text_atomic(legacy_txt_path, final_text + "\n")

    if session_root:
        session_root_path = Path(session_root).resolve()
        write_json_atomic(
            get_final_summary_json_path(session_root_path),
            payload,
        )
        write_text_atomic(
            get_final_summary_txt_path(session_root_path),
            final_text + "\n",
        )
        if write_html:
            _write_html_artifact(payload, session_root_path)


def generate_summary(
    db_path: str,
    *,
    session_root: Optional[str] = None,
    print_to_stdout: bool = True,
    history_retention_s: float = DEFAULT_HISTORY_RETENTION_S,
    write_html: bool = False,
    profile: str = DEFAULT_PROFILE,
) -> Dict[str, Any]:
    """
    Generate, write, and optionally print the final end-of-run summary.

    ``payload["text"]`` and the ``.txt`` artifact always hold the plain
    rendering. Severity-scoped ANSI is used only when printing to a terminal.
    """
    payload = build_summary_payload(
        db_path,
        session_root=session_root,
        history_retention_s=history_retention_s,
        profile=profile,
        write_html=write_html,
    )
    write_summary_artifacts(
        db_path=db_path,
        payload=payload,
        session_root=session_root,
        write_html=write_html,
    )

    if print_to_stdout:
        print(
            _stdout_card_text(
                payload,
                session_root=session_root,
                write_html=write_html,
            )
        )

    return payload


__all__ = [
    "DEFAULT_FINAL_REPORT_GENERATOR",
    "FinalReportGenerator",
    "FunctionSummarySection",
    "ProcessSummarySection",
    "StepMemorySummarySection",
    "StepTimeSummarySection",
    "SystemSummarySection",
    "build_final_report_generator",
    "build_summary_payload",
    "generate_summary",
    "write_summary_artifacts",
]
