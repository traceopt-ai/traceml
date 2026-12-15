"""Compact dashboard notices with the engine's full diagnostics in Details."""

from __future__ import annotations

import html
from typing import Any, Dict, List

from nicegui import ui

_SOURCE_NAMES = {
    "step_time": "Step time",
    "step_memory": "Step memory",
    "system": "System",
    "process": "Process",
}
_NEUTRAL_KINDS = ("NO_DATA", "WARMUP", "NO_GPU", "INCOMPLETE_DATA")
_MAX_LINE_CHARS = 130

# Fixed SVG paths keep the dashboard self-contained.
_ICONS = {
    "info": "M2 12h5l4-9 4 18 3-9h4",
    "healthy": "M5 12l4 4 10-10",
    "neutral": "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0 M12 7v5l3 2",
    "warn": "M10 4 2 18q-1 2 2 2h16q3 0 2-2L14 4q-2-3-4 0zM12 9v4m0 3v.2",
    "crit": "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0 M12 7v6m0 3v.2",
}


def _row_sev(item: Dict[str, Any]) -> str:
    """Reserve green for an explicit all-clear."""
    sev = str(item.get("severity", "")).lower()
    if sev in ("crit", "warn"):
        return sev
    kind = str(item.get("kind", "")).upper()
    if kind in _NEUTRAL_KINDS:
        return "neutral"
    return "healthy" if kind == "BALANCED" else "info"


def _badge(sev: str) -> str:
    return (
        '<span class="diag-badge"><svg width="21" height="21" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
        f'stroke-linejoin="round" aria-hidden="true"><path d="{_ICONS[sev]}"/></svg></span>'
    )


def build_model_diagnostics_section(
    *, title: str = "Diagnostics"
) -> Dict[str, Any]:
    """Build the disclosure once so refreshes preserve the user's open state."""
    with ui.element("div").classes("tml-diag"):
        with ui.element("details") as disclosure:
            with ui.element("summary"):
                summary = ui.html("", tag="span", sanitize=False).classes(
                    "diag-summary"
                )
                with ui.element("div").classes("diag-open"):
                    ui.label(title).classes("ctitle")
                    ui.label("Hide details").classes("diag-toggle")
            body = ui.html("", sanitize=False).classes("diag-items")
        placeholder = ui.html("", sanitize=False).classes(
            "diag-notice diag-neutral"
        )

    def reset(message: str = "Waiting for diagnostics") -> None:
        disclosure.visible = False
        summary.content = body.content = ""
        placeholder.content = (
            f'{_badge("neutral")}<strong>{html.escape(message)}</strong>'
        )
        placeholder.visible = True

    reset()
    return {
        "disclosure": disclosure,
        "summary": summary,
        "body": body,
        "placeholder": placeholder,
        "reset": reset,
        "on_error": lambda: reset("Diagnostics unavailable"),
    }


def update_model_diagnostics_section(
    panel: Dict[str, Any], payload: Any
) -> None:
    items = payload.get("items") if isinstance(payload, dict) else None
    if not isinstance(items, list) or not items:
        panel["reset"]()
        return

    panel["summary"].content = _summary_html(
        items, payload.get("overall_severity")
    )
    panel["body"].content = "".join(_row_html(item) for item in items)
    panel["placeholder"].visible = False
    panel["disclosure"].visible = True


def _summary_html(items: List[Dict[str, Any]], overall: str | None) -> str:
    """Show every alert, leading with the engine's highest severity."""
    shown = [i for i in items if _row_sev(i) in ("warn", "crit")]
    if shown:
        # Sort only the notices. Ties and expanded rows keep registry order.
        priority = (overall or "crit").lower()
        shown.sort(key=lambda item: _row_sev(item) != priority)
    else:
        timing = next(
            (i for i in items if i.get("source") == "step_time"), items[0]
        )
        shown = [timing]
    return "".join(
        _notice_html(item, first=n == 0) for n, item in enumerate(shown)
    )


def _notice_html(item: Dict[str, Any], *, first: bool) -> str:
    sev = _row_sev(item)
    title = str(item.get("status") or "NO DATA").capitalize()
    title = title.replace("H2d", "H2D").replace("gpu", "GPU")
    reason = str(item.get("reason") or "").strip()
    # Some reasons begin with the verdict, e.g. "Compute-bound; backward ...".
    repeated = reason.lower().startswith(title.lower() + "; ")
    if repeated:
        reason = reason[len(title) + 2 :]
    if repeated or item.get("source") == "step_memory":
        reason = reason[:1].upper() + reason[1:]
    if sev == "crit":
        title = f"Critical · {title}"
    warning = '<span class="sr-only">Warning. </span>' if sev == "warn" else ""
    toggle = '<span class="diag-toggle">Details</span>' if first else ""
    return (
        f'<span class="diag-notice diag-{sev}">{_badge(sev)}'
        f'<span class="diag-text">{warning}<strong>{_line_text(title)}</strong>'
        f"<span>{_line_text(reason)}</span></span>{toggle}</span>"
    )


def _line_text(value: Any) -> str:
    """Truncate before escaping so the cap never splits an HTML entity."""
    text = str(value or "").strip()
    if len(text) > _MAX_LINE_CHARS:
        text = text[: _MAX_LINE_CHARS - 3] + "…"
    return html.escape(text)


def _row_html(item: Dict[str, Any]) -> str:
    key = str(item.get("source", ""))
    source = _SOURCE_NAMES.get(key, key.title())
    sev = _row_sev(item)
    status = str(item.get("status") or "NO DATA")
    if sev == "crit":
        status = f"CRITICAL · {status}"
    # Keep the engine's recommendation in sync with the CLI (issue #357).
    reason = _line_text(item.get("reason"))
    action = _line_text(item.get("action"))
    note = _line_text(item.get("note"))
    conf = _line_text(str(item.get("confidence_label") or "").capitalize())
    conf_html = f"<span>{conf} confidence</span>" if conf else ""
    action_html = (
        f'<div class="diag-next">Next: {action}</div>' if action else ""
    )
    note_html = f'<div class="diag-note">{note}</div>' if note else ""
    return (
        f'<div class="diagrow diag-{sev}">'
        f'<div class="diag-source">{html.escape(source)}{conf_html}</div>'
        f'<div class="diag-status">{html.escape(status)}</div>'
        f"<div>{reason}</div>{action_html}{note_html}"
        f'{_evidence_html(item.get("evidence"))}</div>'
    )


def _evidence_html(value: Any) -> str:
    if not isinstance(value, dict) or not value:
        return ""
    order = [
        "window",
        "worst",
        "gap",
        "residual",
        "dominant",
        "imb",
        "trend",
        "pressure",
    ]
    parts: List[str] = []
    for key in order:
        raw = value.get(key)
        if raw is None or str(raw).strip() == "":
            continue
        parts.append(f"<span>{key} {html.escape(str(raw).strip())}</span>")
    if not parts:
        return ""
    return f'<div class="diag-evidence">{"".join(parts)}</div>'
