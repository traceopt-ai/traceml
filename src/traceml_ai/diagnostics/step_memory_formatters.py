"""
Formatting helpers for step-memory diagnosis.

These helpers intentionally keep CLI and dashboard output compact and
memory-specific.
"""

from __future__ import annotations

from typing import Optional

from rich.markup import escape as rich_escape

from .step_memory import StepMemoryDiagnosis

_MAX_LINE_CHARS = 130


def _clip_line(value: Optional[str]) -> str:
    """Trim whitespace and truncate over-length text before escaping."""
    text = str(value or "").strip()
    if len(text) > _MAX_LINE_CHARS:
        text = text[: _MAX_LINE_CHARS - 3] + "…"
    return text


def _styled_status(diagnosis: StepMemoryDiagnosis) -> str:
    """Render a colored status label for Rich CLI output."""
    if diagnosis.kind == "BALANCED":
        style = "bold green"
    elif diagnosis.kind == "NO_DATA":
        style = "bold bright_black"
    elif diagnosis.kind == "CREEP_EARLY":
        style = "bold yellow"
    elif diagnosis.kind == "CREEP_CONFIRMED":
        style = "bold red"
    elif diagnosis.kind in {"HIGH_PRESSURE", "IMBALANCE"}:
        style = "bold red" if diagnosis.severity == "crit" else "bold yellow"
    else:
        style = {
            "crit": "bold red",
            "warn": "bold yellow",
            "info": "bold",
        }.get(diagnosis.severity, "bold")

    return f"[{style}]{rich_escape(str(diagnosis.status))}[/{style}]"


def format_cli_diagnosis(diagnosis: StepMemoryDiagnosis) -> str:
    """Render a compact Rich-friendly diagnosis block for terminal output."""
    status = _styled_status(diagnosis)
    reason = rich_escape(str(diagnosis.reason or "").strip())
    action = rich_escape(str(diagnosis.action or "").strip())
    lines = [
        f"[bold]Issue:[/bold] {status}",
        f"[bold]Why:[/bold] {reason}",
        f"[bold]Next:[/bold] {action}",
    ]
    note = _clip_line(diagnosis.note)
    if note:
        lines.append(f"[bold]Stats:[/bold] {rich_escape(note)}")
    return "\n".join(lines)


def format_dashboard_diagnosis(diagnosis: StepMemoryDiagnosis) -> str:
    """Render a compact diagnosis block for dashboard use."""
    meta = f"*Window: {diagnosis.steps_used} steps"
    if diagnosis.worst_rank is not None and diagnosis.kind != "BALANCED":
        meta += f" · Worst rank: r{diagnosis.worst_rank}"
    meta += "*"

    text = (
        f"**Status:** {diagnosis.status}  \n"
        f"**Why:** {diagnosis.reason}  \n"
        f"**Next:** {diagnosis.action}  \n"
        f"{meta}"
    )
    note = _clip_line(diagnosis.note)
    if note:
        text += f"  \n*Stats:* {note}"
    return text
