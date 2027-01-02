# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Run header and collapsible details for the NiceGUI dashboard.

Identity comes from the launch manifest. The driver supplies observed
coverage and the latest shared step on each dashboard refresh.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from nicegui import ui

from traceml_ai.renderers.context.common import empty_context
from traceml_ai.renderers.shared.freshness import FreshnessPolicy

from .formatting import format_elapsed

# Sections that only exist on a training run. A watch session has no step
# loop, so showing them there produces permanently dead panels (#355).
STEP_SECTIONS: Tuple[str, ...] = (
    "model_combined",
    "step_memory",
    "model_diagnostics",
)
RESOURCE_SECTIONS: Tuple[str, ...] = ("system", "process")
RUN_SECTIONS: Tuple[str, ...] = (
    "model_combined",
    "system",
    "process",
    "step_memory",
    "model_diagnostics",
)

# The facts a context payload carries (renderers/context); anything else
# handed to ``update_context_section`` is ignored rather than misread.
_CONTEXT_KEYS = frozenset(empty_context())

# Shape of a launcher-generated session id, e.g. session_20260821_123224_1103e8;
# used when a manifest without identity_source is replayed.
_GENERATED_ID = re.compile(r"^session_\d{8}_\d{6}_[0-9a-f]{6}$")


def sections_for_profile(profile: str) -> Tuple[str, ...]:
    """Sections a page shows for ``profile``: watch gets no step panels."""
    if str(profile or "run") == "watch":
        return RESOURCE_SECTIONS
    return RUN_SECTIONS


def live_threshold_s(sampler_interval_s: Optional[float]) -> float:
    """The shared freshness threshold, fed the CONFIGURED cadence.

    One rule -- ``FreshnessPolicy``, ``max(5 s, 3 ticks)`` -- but the strip
    and the System card deliberately feed it different cadences, so their
    thresholds can differ. That is the design, not the drift that the old
    local ``2.5 * interval`` was.

    The strip is run-wide: its age is the newest System or Process
    timestamp anywhere in the run, so there is no single host whose real
    rhythm it could measure. It is judged against the cadence the run was
    configured with.

    The System card describes one node and knows what that node actually
    reported at, so it feeds the same policy its OBSERVED cadence
    (:meth:`SystemDashboardComputer._node_liveness`). A node reporting
    slower than requested is judged against its real rhythm rather than
    against an intention it never met.
    """
    return FreshnessPolicy.from_interval(sampler_interval_s).stale_after_s


def format_liveness(
    age_s: Optional[float], threshold_s: Optional[float] = None
) -> str:
    """Classify sample age using the shared freshness threshold."""
    if age_s is None:
        return "no data"
    age = max(0.0, float(age_s))
    threshold = (
        live_threshold_s(None) if threshold_s is None else float(threshold_s)
    )
    # FreshnessPolicy marks data stale only after the threshold is exceeded.
    return "live" if age <= threshold else "stale"


def strategy_token(value: Any) -> str:
    """``DDP`` / ``FSDP`` for a recorded strategy; "" when there is none to
    show (``distributed_unknown`` is a non-answer and ``single_process`` is
    the absence of one; neither earns a chip)."""
    text = str(value or "").strip().lower()
    if not text or "unknown" in text or text == "single_process":
        return ""
    return text.upper()


def format_coverage(ctx: Dict[str, Any]) -> Dict[str, str]:
    """Format the visible run facts and the counts in Run details."""
    fields = {}
    nodes = ctx.get("node_count")
    if nodes:
        fields["nodes"] = f"{nodes:,} node{'s' if nodes != 1 else ''}"

    expected = ctx.get("world_size")
    reporting = ctx.get("ranks_reporting")
    if reporting is not None:
        count = f"{reporting:,}"
        if expected:
            count += f" / {expected:,}"
        unit = "rank" if (expected or reporting) == 1 else "ranks"
        fields["reporting"] = f"{count} {unit}"
        if expected and reporting != expected:
            fields["execution"] = f"{reporting:,}/{expected:,} ranks reporting"
        elif expected:
            fields["execution"] = (
                "Single process" if expected == 1 else f"{expected:,} ranks"
            )

    strategy = strategy_token(ctx.get("training_strategy"))
    if strategy:
        fields["execution"] = " · ".join(
            filter(None, (fields.get("execution"), strategy))
        )

    gpus = ctx.get("gpus_observed")
    if gpus is None:
        gpus = ctx.get("gpu_count")
    if gpus:
        fields["gpus"] = f"{gpus:,}"

    step = ctx.get("latest_shared_step")
    if step is not None:
        fields["step"] = f"Step {step:,}"
    first = ctx.get("first_data_ts")
    last = ctx.get("last_data_ts")
    if first is not None and last is not None and last >= first:
        fields["elapsed"] = format_elapsed(float(last) - float(first))
    return fields


def abbreviate_path(path: str, keep: int = 3) -> str:
    """Last ``keep`` components of a long path, prefixed with an ellipsis.

    The full path stays available (tooltip + click-to-copy in the strip);
    the label only has to identify the file at a glance.
    """
    if not path:
        return ""
    parts = [part for part in Path(path).parts if part not in ("/", "")]
    if len(parts) <= keep:
        return path
    return "…/" + "/".join(parts[-keep:])


def _session_root(
    logs_dir: str, session_id: str, db_path: str
) -> Optional[Path]:
    if logs_dir and session_id:
        return Path(logs_dir) / session_id
    # Replay or manual use: the database sits somewhere under the session
    # root, so look upward for the launcher's manifest.
    if db_path:
        here = Path(db_path).parent
        for _ in range(4):
            if (here / "manifest.json").is_file():
                return here
            if here.parent == here:
                break
            here = here.parent
    return None


def _load_manifest(root: Optional[Path]) -> Dict[str, Any]:
    if root is None:
        return {}
    try:
        with open(root / "manifest.json", "r", encoding="utf-8") as handle:
            loaded = json.load(handle)
        return loaded if isinstance(loaded, dict) else {}
    except Exception:
        return {}


def _artifact_path(
    logs_dir: str, session_id: str, root: Optional[Path]
) -> str:
    if logs_dir and session_id:
        return str(Path(logs_dir) / session_id / "final_summary.json")
    if root is not None:
        target = root / "final_summary.json"
        try:
            rel = os.path.relpath(target)
        except ValueError:  # different drive on Windows
            return str(target)
        # A relative path that climbs out of cwd is unreadable; show the
        # absolute one instead, which is what a user would copy anyway.
        return str(target) if rel.startswith("..") else rel
    return ""


def resolve_run_identity(settings: Any) -> Dict[str, str]:
    """Identity known before any data arrives.

    run name and script come from the launcher's manifest when it exists
    (script as a basename only: a full path leaks directory layout on a
    shared screen), else from settings, else from the session directory.
    """
    profile = str(getattr(settings, "profile", "run") or "run")
    session_id = str(getattr(settings, "session_id", "") or "")
    logs_dir = str(getattr(settings, "logs_dir", "") or "")
    db_path = str(getattr(settings, "db_path", "") or "")
    root = _session_root(logs_dir, session_id, db_path)
    manifest = _load_manifest(root)
    run_block = manifest.get("run")
    run_block = run_block if isinstance(run_block, dict) else {}
    launch = manifest.get("launch")
    launch = launch if isinstance(launch, dict) else {}
    run_name = ""
    for candidate in (
        run_block.get("run_name"),
        manifest.get("session_id"),
        session_id,
        root.name if root is not None else "",
    ):
        text = str(candidate or "").strip()
        if text:
            run_name = text
            break
    script = str(launch.get("script_path") or "").strip()
    script_name = Path(script).name if script else ""
    source = str(run_block.get("identity_source") or "").strip()
    if not source and _GENERATED_ID.match(run_name):
        source = "generated"
    return {
        "profile": profile,
        "run_name": run_name,
        "run_name_source": source,
        "script_name": script_name,
        "artifact_path": _artifact_path(logs_dir, session_id, root),
    }


def run_name_label(identity: Dict[str, str]) -> Tuple[str, bool]:
    """(text, muted). A launcher-generated id is not a name the user chose,
    so the strip says so instead of showing the id as if it were one; the
    id itself stays visible on the artifact-path line."""
    if identity.get("run_name_source") == "generated":
        return "no run name", True
    name = identity.get("run_name") or ""
    if not name:
        return "no run name", True
    return name, False


class StaleProxy:
    """Let a stalled display loop take precedence over sample freshness."""

    def __init__(self, header) -> None:
        self._header = header
        self._text = ""

    @property
    def text(self):
        return self._text

    @text.setter
    def text(self, value) -> None:
        if bool(value) != bool(self._text):
            if value:
                self._header.classes(add="tml-delayed")
            else:
                self._header.classes(remove="tml-delayed")
        self._text = value


# Fixed paths only. Run data is always rendered by text labels.
_OVERVIEW_ICON = "M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z"
_ICONS = {
    "nodes": (
        "M4 3h16q1 0 1 1v5q0 1-1 1H4q-1 0-1-1V4q0-1 1-1z"
        "M4 14h16q1 0 1 1v5q0 1-1 1H4q-1 0-1-1v-5q0-1 1-1zM6 6.5h.2M6 17.5h.2"
    ),
    "execution": "M2 7 12 2l10 5-10 5z M2 12l10 5 10-5 M2 17l10 5 10-5",
    "step": "M3 18h6v-6h6V6h6",
    "elapsed": "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0 M12 7v5l3 2",
}


def _build_run_details(
    identity: Dict[str, str], cards: Dict[str, Any], long_name: str
) -> None:
    """Build the disclosure once so a refresh keeps the user's open state."""
    button = cards["button"]
    script = identity.get("script_name")
    artifact = identity.get("artifact_path")
    with ui.element("div").classes("tml-details") as panel:
        # None reserves a row for live data. Omit empty manifest fields.
        for key, title, value in (
            ("profile", "Profile", identity.get("profile") or "run"),
            ("name", "Run name", long_name),
            ("age", "Sample age", None),
            ("reporting", "Reporting", None),
            ("gpus", "GPUs observed", None),
            ("script", "Script", script or ""),
        ):
            if value == "":
                continue
            with ui.element("div").classes("tml-detail") as row:
                ui.label(title)
                label = ui.label(value or "")
                if value is None:
                    cards["fields"][key] = (row, label)
                    row.visible = False
                elif key == "script":
                    label.classes("tml-file")

        if artifact:
            with ui.element("div").classes("tml-detail"):
                ui.label("Summary")
                with ui.element("button").classes("tml-file") as copy:
                    copy.props('aria-label="Copy summary path"')
                    ui.label(abbreviate_path(artifact))
                copy.tooltip(f"{artifact}  (click to copy)")

                async def _copy_path() -> None:
                    try:
                        await ui.run_javascript(
                            f"navigator.clipboard.writeText({json.dumps(artifact)})"
                        )
                        ui.notify("Path copied", type="positive", timeout=1500)
                    except Exception:
                        ui.notify("Could not copy path", type="warning")

                copy.on("click", _copy_path)

    # Keep open/closed state in the browser so the disclosure still opens
    # and closes after the run ends and the server disconnects.
    details_open = "window.traceMLNavigation.detailsOpen"
    panel.props[":class"] = f"['tml-details', {{hidden: !{details_open}}}]"
    button.props[":aria-expanded"] = f"String(Boolean({details_open}))"
    button.props(f"aria-controls=c{panel.id}")
    button.on(
        "click",
        js_handler=f"() => {{ {details_open} = !{details_open} }}",
    )

    def set_expanded(expanded: bool) -> None:
        panel.client.run_javascript(
            f"if (window.traceMLNavigation) "
            f"{details_open} = {str(bool(expanded)).lower()}"
        )

    cards["set_expanded"] = set_expanded
    cards["has_details"] = bool(script or artifact or long_name)
    button.visible = cards["has_details"]


def navigation_tab(name: str, icon: Optional[str] = None) -> ui.element:
    """Create a Quasar tab for a browser-controlled tab strip."""
    tab = ui.element("q-tab")
    tab.props.update(name=name, label=name)
    if icon:
        tab.props["icon"] = icon
    return tab


def build_context_section(
    identity: Dict[str, str],
    register_staleness,
    *,
    sampler_interval_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Build the top bar, run heading and metadata widgets."""
    profile = identity.get("profile") or "run"
    name, muted = run_name_label(identity)
    long_name = name if len(name) > 30 else ""
    cards: Dict[str, Any] = {
        "live_threshold_s": live_threshold_s(sampler_interval_s),
        "fields": {},
    }
    with ui.element("header").classes("tml-header w-full") as header:
        register_staleness(StaleProxy(header))
        with ui.element("div").classes("tml-bar"):
            with ui.element("div").classes("tml-wrap tml-toolbar"):
                with ui.element("div").classes("tml-brand"):
                    ui.label("Trace")
                    ui.label("ML")
                with (
                    ui.element("q-tabs")
                    .classes("tml-nav")
                    .props(
                        'inline-label no-caps align="left" breakpoint="0" '
                        'aria-label="Run views"'
                    ) as tabs
                ):
                    navigation_tab("Overview", _OVERVIEW_ICON)
                    navigation_tab("Resources", _ICONS["nodes"])
                cards["tabs"] = tabs
                with ui.element("div").classes("tml-actions"):
                    if profile == "watch":
                        ui.label("Watch")
                    with ui.element("button").classes("tml-action") as button:
                        ui.label("Run details")
                    cards["button"] = button

        with ui.element("div").classes("tml-wrap"):
            with ui.element("div").classes("tml-heading"):
                title = ui.label(name).classes("tml-name")
                title.props("role=heading aria-level=1")
                if muted:
                    title.classes("tml-muted")
                elif long_name:
                    title.tooltip(name)
                cards["liveness"] = ui.label("Waiting for data").classes(
                    "tml-status"
                )
                ui.label("Dashboard delayed").classes("tml-status tml-delay")

            with ui.element("div").classes("tml-meta"):
                for key, path in _ICONS.items():
                    if profile == "watch" and key == "step":
                        continue
                    with ui.element("div").classes(
                        f"tml-fact tml-{key}"
                    ) as row:
                        ui.html(
                            '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" '
                            'stroke-width="1.8" stroke-linecap="round" '
                            'stroke-linejoin="round" aria-hidden="true">'
                            f'<path d="{path}"/></svg>',
                            sanitize=False,
                        )
                        cards["fields"][key] = (row, ui.label())
                        row.visible = False
                        if key == "step":
                            row.tooltip("Latest step shared by all ranks")
                        elif key == "elapsed":
                            row.tooltip(
                                "Time between the oldest and newest retained samples"
                            )
            _build_run_details(identity, cards, long_name)
    cards["on_error"] = lambda: _render_header(cards, "unavailable", {})
    return cards


def update_context_section(
    cards: Dict[str, Any],
    payload: Any,
    *,
    now: Optional[float] = None,
) -> None:
    """Update only the values and visibility of the header fields."""
    if not isinstance(payload, dict) or not _CONTEXT_KEYS.intersection(
        payload
    ):
        return

    fields = format_coverage(payload)
    last = payload.get("last_data_ts")
    age = (
        None
        if last is None
        else (now if now is not None else time.time()) - last
    )
    state = format_liveness(age, cards["live_threshold_s"])
    if state == "stale" and age is not None:
        fields["age"] = format_elapsed(age)

    expected = payload.get("world_size")
    reporting = payload.get("ranks_reporting")
    partial = (
        bool(expected) and reporting is not None and reporting != expected
    )
    _render_header(cards, state, fields, partial=partial)


def _render_header(
    cards: Dict[str, Any],
    state: str,
    fields: Dict[str, str],
    *,
    partial: bool = False,
) -> None:
    """Replace all live fields together, preserving the run's static details."""
    status = cards["liveness"]
    if state == "stale" and "age" in fields:
        status.text = f"Stale · {fields['age']}"
    elif state == "no data":
        status.text = "Waiting for data"
    else:
        status.text = state.capitalize()
    status.classes(
        replace=(
            f"tml-status tml-{state}"
            if state in ("live", "stale")
            else "tml-status"
        )
    )

    for key, (row, label) in cards["fields"].items():
        label.text = fields.get(key, "")
        row.visible = bool(label.text)
        if key == "execution":
            if partial:
                row.classes(add="tml-missing")
            else:
                row.classes(remove="tml-missing")

    button = cards["button"]
    has_details = cards["has_details"] or any(
        key in fields for key in ("reporting", "gpus", "age")
    )
    if button.visible and not has_details:
        cards["set_expanded"](False)
    button.visible = has_details
