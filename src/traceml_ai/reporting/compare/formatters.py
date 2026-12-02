# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Text formatter for TraceML compare payloads."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

from traceml_ai.core.rendering import Formatter
from traceml_ai.reporting.summaries.summary_layout import (
    border,
    row,
    wrap_lines,
)
from traceml_ai.utils.formatting import fmt_mem_new

COMPARE_WIDTH = 88
COMPARE_INNER_WIDTH = COMPARE_WIDTH - 4
BYTES_PER_GIB = 1024.0**3

TEXT_METRIC_ORDER_BY_SECTION: Dict[str, tuple[str, ...]] = {
    "step_time": (
        "step_time_ms",
        "input_ms",
        "dataloader_fetch_cpu_ms",
        "h2d_ms",
        "compute_ms",
        "residual_ms",
    ),
    "step_memory": (
        "peak_reserved_bytes",
        "memory_skew_pct",
    ),
    "process": (
        "cpu_avg_percent",
        "rss_avg_gb",
    ),
    "system": (
        "cpu_avg_percent",
        "ram_avg_gb",
        "gpu_util_avg_percent",
        "gpu_memory_avg_percent",
    ),
}

DIAGNOSIS_LABEL_BY_SECTION: Dict[str, str] = {
    "step_time": "Step time diagnosis",
    "step_memory": "Step memory diagnosis",
    "process": "Process diagnosis",
    "system": "System diagnosis",
}

SECTION_TITLE_BY_SECTION: Dict[str, str] = {
    "step_time": "Step Time",
    "step_memory": "Step Memory",
    "process": "Process",
    "system": "System",
}


def _as_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        return float(value)
    except Exception:
        return None


def _format_value(value: Any, unit: Optional[str]) -> str:
    if value is None:
        return "n/a"
    if unit == "ms":
        return f"{float(value):.1f} ms"
    if unit == "percent":
        return f"{float(value):.1f}%"
    if unit == "gb":
        # These metrics carry GiB, and a tenth of one is 102 MiB, so at a
        # single decimal two runs 31 MiB apart printed the same `0.1 GiB` in
        # both columns while the Delta column - scaled since #698 - reported
        # the change. Handing bytes to fmt_mem_new lets the value pick its own
        # unit, exactly as the Delta column and every other memory figure here
        # already do.
        return fmt_mem_new(float(value) * BYTES_PER_GIB)
    if unit == "bytes":
        return fmt_mem_new(float(value))
    return str(value)


def _format_delta(metric: Dict[str, Any]) -> str:
    lhs = metric.get("lhs")
    rhs = metric.get("rhs")
    if isinstance(lhs, str) or isinstance(rhs, str):
        return "changed" if lhs != rhs else "same"

    delta = _as_float(metric.get("delta"))
    if delta is None:
        return "n/a"

    unit = metric.get("unit")
    delta_unit = metric.get("delta_unit")
    pct = _as_float(metric.get("pct_change"))

    if unit in {"bytes", "gb"}:
        delta_bytes = delta * BYTES_PER_GIB if unit == "gb" else delta
        sign = "+" if delta_bytes > 0 else ""
        base = f"{sign}{fmt_mem_new(delta_bytes)}"
    elif unit == "ms":
        base = f"{delta:+.1f} ms"
    elif delta_unit == "percentage_point":
        base = f"{delta:+.1f} pp"
    elif unit == "percent":
        base = f"{delta:+.1f}%"
    else:
        base = f"{delta:+.1f}"

    if pct is not None and unit not in {"percent"}:
        return f"{base} ({pct:+.1f}%)"
    return base


def _diagnosis_row(
    label: str, section: Dict[str, Any]
) -> tuple[str, str, str, str]:
    diagnosis = section.get("diagnosis", {})
    lhs = diagnosis.get("lhs") or "n/a"
    rhs = diagnosis.get("rhs") or "n/a"
    return (
        label,
        str(lhs),
        str(rhs),
        "changed" if lhs != rhs else "same",
    )


def _metric_row(metric: Dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        str(metric.get("label") or "Metric"),
        _format_value(metric.get("lhs"), metric.get("unit")),
        _format_value(metric.get("rhs"), metric.get("unit")),
        _format_delta(metric),
    )


def _has_signal(metric: Dict[str, Any]) -> bool:
    return metric.get("lhs") is not None or metric.get("rhs") is not None


def _rows_for_section(
    section_name: str,
    section: Dict[str, Any],
) -> list[tuple[str, str, str, str]]:
    rows = [
        _diagnosis_row(
            DIAGNOSIS_LABEL_BY_SECTION.get(section_name, "Diagnosis"),
            section,
        )
    ]
    metrics = section.get("metrics", {})
    for key in TEXT_METRIC_ORDER_BY_SECTION.get(section_name, ()):
        metric = metrics.get(key)
        if isinstance(metric, dict) and _has_signal(metric):
            rows.append(_metric_row(metric))
    return rows


def _section_title(section_name: str, section: Dict[str, Any]) -> str:
    title = SECTION_TITLE_BY_SECTION.get(
        section_name,
        section_name.replace("_", " ").title(),
    )
    if section_name != "step_time":
        return title
    clock = section.get("comparison_clock")
    if clock in {"cpu", "gpu"}:
        return f"{title} ({str(clock).upper()} comparison clock)"
    return f"{title} (no common comparison clock)"


def _format_table_rows(rows: Iterable[tuple[str, str, str, str]]) -> list[str]:
    rows = list(rows)
    widths = [28, 17, 17, 17]
    out = [
        f"{'Metric':<{widths[0]}} "
        f"{'A':<{widths[1]}} "
        f"{'B':<{widths[2]}} "
        f"{'Delta':<{widths[3]}}".rstrip()
    ]
    for metric, lhs, rhs, delta in rows:
        out.append(
            f"{metric:<{widths[0]}} "
            f"{lhs:<{widths[1]}} "
            f"{rhs:<{widths[2]}} "
            f"{delta:<{widths[3]}}".rstrip()
        )
    return out


def _append_card_line(lines: List[str], text: str = "") -> None:
    lines.append(row(text, width=COMPARE_WIDTH))


def _append_wrapped_card_line(lines: List[str], text: str) -> None:
    for wrapped in wrap_lines(text, COMPARE_INNER_WIDTH):
        _append_card_line(lines, wrapped)


def _format_primary_diagnosis(overview: Dict[str, Any]) -> Optional[str]:
    """Return the run-level primary diagnosis comparison line."""
    primary = overview.get("primary_diagnosis")
    if not isinstance(primary, dict):
        return None
    lhs_raw = primary.get("lhs")
    rhs_raw = primary.get("rhs")
    if lhs_raw is None and rhs_raw is None:
        return None
    lhs = lhs_raw or "n/a"
    rhs = rhs_raw or "n/a"
    delta = "changed" if primary.get("changed") else "same"
    return f"Primary diagnosis: {lhs} -> {rhs} ({delta})"


def _format_ci_policy(policy: Any) -> list[str]:
    """Render the optional CI decision from its structured compare block."""
    if not isinstance(policy, dict):
        return []

    threshold = _as_float(policy.get("threshold_pct"))
    pct_change = _as_float(policy.get("pct_change"))
    clock = policy.get("selected_clock")
    clock_label = (
        f"{str(clock).upper()} Step Time"
        if clock in {"cpu", "gpu"}
        else "Step Time"
    )
    reference_steps = policy.get("reference_steps_analyzed")
    candidate_steps = policy.get("candidate_steps_analyzed")
    change = "n/a" if pct_change is None else f"{pct_change:+.1f}%"
    reference_steps_text = (
        str(reference_steps)
        if isinstance(reference_steps, int)
        and not isinstance(reference_steps, bool)
        else "n/a"
    )
    candidate_steps_text = (
        str(candidate_steps)
        if isinstance(candidate_steps, int)
        and not isinstance(candidate_steps, bool)
        else "n/a"
    )
    lines = [
        f"Result: {policy.get('result') or 'INCONCLUSIVE'}",
        (
            "Threshold: n/a"
            if threshold is None
            else f"Threshold: {threshold:.1f}% maximum Step Time regression"
        ),
        (
            f"Evidence: {clock_label} "
            f"{_format_value(policy.get('reference_step_time_ms'), 'ms')} -> "
            f"{_format_value(policy.get('candidate_step_time_ms'), 'ms')} "
            f"({change})"
        ),
        f"Analyzed steps: {reference_steps_text} -> {candidate_steps_text}",
    ]
    reason = policy.get("reason")
    if isinstance(reason, str) and reason.strip():
        lines.append(f"Reason: {reason.strip()}")
    return lines


class CompareTextFormatter(Formatter[Dict[str, Any], str]):
    """Render compare JSON as a compact table."""

    name = "compare_text"

    def format(self, payload: Dict[str, Any]) -> str:
        lhs = payload.get("lhs", {})
        rhs = payload.get("rhs", {})
        overview = payload.get("overview", {})
        verdict = payload.get("verdict", {})
        sections = payload.get("sections", {})

        lines: List[str] = [
            border(width=COMPARE_WIDTH),
            row("TraceML Compare", width=COMPARE_WIDTH),
            border(width=COMPARE_WIDTH),
            row(width=COMPARE_WIDTH),
        ]

        _append_wrapped_card_line(lines, f"A: {lhs.get('label', 'A')}")
        _append_wrapped_card_line(lines, f"B: {rhs.get('label', 'B')}")
        _append_card_line(lines, "Delta: B - A")

        primary_line = _format_primary_diagnosis(overview)
        if primary_line:
            _append_wrapped_card_line(lines, primary_line)

        _append_card_line(lines)
        _append_wrapped_card_line(
            lines,
            f"Verdict: {verdict.get('status', 'INCONCLUSIVE')}",
        )
        _append_wrapped_card_line(lines, f"Why: {verdict.get('why', 'n/a')}")

        ci_policy_lines = _format_ci_policy(payload.get("ci_policy"))
        if ci_policy_lines:
            _append_card_line(lines)
            _append_card_line(lines, "CI Policy")
            for text in ci_policy_lines:
                _append_wrapped_card_line(lines, text)

        for section_name in (
            "step_time",
            "step_memory",
            "process",
            "system",
        ):
            section = sections.get(section_name)
            if isinstance(section, dict):
                _append_card_line(lines)
                _append_card_line(lines, _section_title(section_name, section))
                for text in _format_table_rows(
                    _rows_for_section(section_name, section)
                ):
                    _append_wrapped_card_line(lines, text)

        notes = self._notes(payload)
        if notes:
            _append_card_line(lines)
            _append_card_line(lines, "Notes")
            for note in notes:
                _append_wrapped_card_line(lines, f"- {note}")

        lines.append(border(width=COMPARE_WIDTH))

        return "\n".join(lines)

    def _notes(self, payload: Dict[str, Any]) -> list[str]:
        notes = [
            str(warning)
            for warning in payload.get("warnings", ())
            if str(warning).strip()
        ]
        verdict = payload.get("verdict", {})
        comparability = verdict.get("comparability", {})
        overall = comparability.get("overall", {})
        state = overall.get("state")
        if state in {"partial", "insufficient"}:
            notes.append(
                overall.get("reason")
                or "Some primary compare signals are missing."
            )
        return notes


__all__ = ["CompareTextFormatter"]
