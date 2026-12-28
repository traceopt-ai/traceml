# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Markdown rendering for TraceML run comparisons.

``build_compare_markdown`` is a pure function over the structured compare
payload built by ``build_compare_payload``: it performs no file I/O and reads
only the payload dictionary. The rendered document is persisted alongside
the existing JSON and text artifacts so CI systems that render Markdown
natively (PR descriptions, GitHub Actions step summaries) can consume
per-metric A/B values, deltas, warnings, and the CI policy verdict directly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

__all__ = [
    "build_compare_markdown",
    "write_compare_markdown_artifact",
]

_SECTION_TITLES = {
    "step_time": "Step Time",
    "step_memory": "Step Memory",
    "process": "Process",
    "system": "System",
}

_GIB = float(1024**3)


def _as_dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _escape(text: str) -> str:
    """Escape cell content so pipes and newlines cannot break a table."""
    return str(text).replace("|", "\\|").replace("\n", " ")


def _section_title(name: str) -> str:
    title = _SECTION_TITLES.get(name)
    if title:
        return title
    return str(name).replace("_", " ").title()


def _format_value(value: float, unit: Any) -> str:
    if unit == "bytes":
        return f"{value / _GIB:.2f} GiB"
    if unit == "percent":
        return f"{value:.1f}%"
    if unit:
        return f"{value:.1f} {unit}"
    return f"{value:.1f}"


def _format_delta(delta: float, unit: Any, delta_unit: Any) -> str:
    if delta_unit == "percentage_point" or unit == "percent":
        return f"{delta:+.1f} pp"
    if unit == "bytes":
        return f"{delta / _GIB:+.2f} GiB"
    if unit:
        return f"{delta:+.1f} {unit}"
    return f"{delta:+.1f}"


def _format_cell_value(raw: Any) -> str:
    if raw is None:
        return "n/a"
    return _escape(str(raw))


def _metric_row(metric: Dict[str, Any]) -> str:
    label = str(metric.get("label") or metric.get("key") or "Metric")
    unit = metric.get("unit")
    delta_unit = metric.get("delta_unit")
    lhs_raw = metric.get("lhs")
    rhs_raw = metric.get("rhs")
    lhs = _as_float(lhs_raw)
    rhs = _as_float(rhs_raw)
    if lhs is None or rhs is None:
        return (
            f"| {_escape(label)} "
            f"| {_format_cell_value(lhs_raw)} "
            f"| {_format_cell_value(rhs_raw)} "
            f"| — |"
        )
    delta = rhs - lhs
    delta_cell = _format_delta(delta, unit, delta_unit)
    if metric.get("direction") == "higher_is_worse" and delta > 0.0:
        delta_cell = f"{delta_cell} ⚠ regression"
    return (
        f"| {_escape(label)} "
        f"| {_format_value(lhs, unit)} "
        f"| {_format_value(rhs, unit)} "
        f"| {delta_cell} |"
    )


def _render_section(name: str, section: Dict[str, Any], lines: List[str]) -> None:
    lines.append(f"## {_section_title(name)}")
    lines.append("")
    clock = section.get("comparison_clock")
    if clock:
        lines.append(f"_Compared on the {str(clock).upper()} clock._")
        lines.append("")
    if not section.get("available", False):
        lines.append("_Not available for this comparison._")
        lines.append("")
    else:
        metrics = section.get("metrics") or {}
        if metrics:
            lines.append("| Metric | Run A | Run B | Delta (A → B) |")
            lines.append("| --- | --- | --- | --- |")
            for metric in metrics.values():
                if isinstance(metric, dict):
                    lines.append(_metric_row(metric))
            lines.append("")
        else:
            lines.append("_No metrics reported._")
            lines.append("")
    notes = section.get("notes") or ()
    rendered_note = False
    for note in notes:
        if note:
            lines.append(f"- {_escape(str(note))}")
            rendered_note = True
    if rendered_note:
        lines.append("")


def _scalar(value: Any) -> str:
    if value is None:
        return "n/a"
    return _escape(str(value))


def _kv_lines(key: str, value: Any, indent: str = "") -> List[str]:
    title = str(key).replace("_", " ").title()
    if isinstance(value, dict):
        if not value:
            return [f"{indent}- **{title}**: n/a"]
        lines = [f"{indent}- **{title}**:"]
        for sub_key, sub_value in value.items():
            lines.extend(_kv_lines(str(sub_key), sub_value, indent + "  "))
        return lines
    if isinstance(value, (list, tuple)):
        if not value:
            return [f"{indent}- **{title}**: n/a"]
        if all(not isinstance(item, (dict, list, tuple)) for item in value):
            joined = ", ".join(_scalar(item) for item in value)
            return [f"{indent}- **{title}**: {joined}"]
        lines = [f"{indent}- **{title}**:"]
        for item in value:
            if isinstance(item, dict):
                pairs = ", ".join(
                    f"{sub_key}: {_scalar(sub_value)}"
                    for sub_key, sub_value in item.items()
                )
                lines.append(f"{indent}  - {pairs}")
            else:
                lines.append(f"{indent}  - {_scalar(item)}")
        return lines
    return [f"{indent}- **{title}**: {_scalar(value)}"]


def _render_kv_block(title: str, block: Dict[str, Any], lines: List[str]) -> None:
    lines.append(f"## {title}")
    lines.append("")
    if not block:
        lines.append("_No data available._")
        lines.append("")
        return
    for key, value in block.items():
        lines.extend(_kv_lines(str(key), value))
    lines.append("")


def build_compare_markdown(payload: Dict[str, Any]) -> str:
    """Render a compare payload dict as a standalone Markdown document.

    The function is pure: it reads only ``payload`` and returns a string.
    Sections with ``available`` set to false render an explicit not-available
    line, warnings are rendered as a bullet list, the verdict block is always
    included, and the CI policy block appears only when the payload carries
    one (i.e., when a ``max_step_time_regression_pct`` threshold was given).
    """
    lhs = _as_dict(payload.get("lhs"))
    rhs = _as_dict(payload.get("rhs"))
    lhs_label = str(lhs.get("label") or "run A")
    rhs_label = str(rhs.get("label") or "run B")

    lines: List[str] = [
        "# TraceML Compare",
        "",
        f"- **Run A**: {_escape(lhs_label)}",
        f"- **Run B**: {_escape(rhs_label)}",
    ]
    generated_at = payload.get("generated_at")
    if generated_at:
        lines.append(f"- **Generated at**: {_escape(str(generated_at))}")
    lines.append("")

    warnings = payload.get("warnings") or []
    if warnings:
        lines.append("## Warnings")
        lines.append("")
        for warning in warnings:
            lines.append(f"- {_escape(str(warning))}")
        lines.append("")

    sections = _as_dict(payload.get("sections"))
    for name, section in sections.items():
        if isinstance(section, dict):
            _render_section(str(name), section, lines)

    ci_policy = payload.get("ci_policy")
    if isinstance(ci_policy, dict) and ci_policy:
        _render_kv_block("CI Policy", ci_policy, lines)

    verdict = payload.get("verdict")
    _render_kv_block(
        "Verdict",
        verdict if isinstance(verdict, dict) else {},
        lines,
    )

    return "\n".join(lines).rstrip() + "\n"


def write_compare_markdown_artifact(
    *,
    output_base: str | Path,
    markdown: str,
) -> Path:
    """Write the Markdown compare artifact next to the JSON/TXT artifacts."""
    path = Path(f"{output_base}.md")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(markdown, encoding="utf-8")
    return path
