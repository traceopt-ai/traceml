"""Aligned Step Time history and selected-rank phases from one live window."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

from nicegui import ui

from traceml_ai.step_time.model import StepTimeValues, StepTimeWindow
from traceml_ai.step_time.pipeline import LiveStepTimeResult

from .charting import drift_axis_bounds, step_time_options

_TIME_DECIMALS = 3
_MIN_TIME = 1 / 10**_TIME_DECIMALS
_PHASES = (
    ("input_wait", "Input wait"),
    ("h2d", "Host to device"),
    ("forward", "Forward"),
    ("backward", "Backward"),
    ("optimizer_step", "Optimizer"),
    ("residual_proxy", "Residual"),
)


def build_model_combined_section() -> Dict[str, Any]:
    with ui.element("div").classes("glass reveal tml-timing"):
        with ui.element("div").classes("tml-timing-head"):
            ui.label("Step time").classes("ctitle")
            win = ui.label("waiting for steps").classes("cmeta")
        with ui.element("div").classes("tml-timing-body") as body:
            with ui.element("div").classes("tml-history") as history:
                value = ui.html("", sanitize=False).classes("tml-step-mean")
                legend = ui.label().classes("cmeta")
                chart = ui.echart(step_time_options()).classes("tml-step-plot")
                ui.label("Training step").classes("cmeta text-center")
            with ui.element("div").classes("tml-breakdown"):
                with ui.element("div").classes("tml-phase-head"):
                    ui.label("Phase breakdown").classes("tml-phase-title")
                    rank = ui.select({}).classes("tml-rank")
                    rank.props(
                        'outlined dense options-dense aria-label="Select rank"'
                    )
                phases = ui.html("", sanitize=False).classes("tml-phases")
        body.visible = history.visible = rank.visible = False

    panel: Dict[str, Any] = {
        "win": win,
        "body": body,
        "history": history,
        "value": value,
        "chart": chart,
        "legend": legend,
        "rank": rank,
        "phases": phases,
        "window": None,
        "selected": None,
    }

    def select_rank() -> None:
        if panel["window"] is not None:
            panel["selected"] = rank.value
            _show_phases(panel, panel["window"])

    rank.on_value_change(select_rank)
    panel["on_error"] = lambda: _clear(panel, "Step Time unavailable")
    return panel


def _time_scale(ms: float) -> tuple[int, str]:
    return (1000, "s") if ms >= 1000 else (1, "ms")


def _duration(ms: Optional[float], *, per_step: bool = False) -> str:
    """Keep phase rows in milliseconds so they are easy to compare."""
    if ms is None:
        return "—"
    scale, unit = _time_scale(ms) if per_step else (1, "ms")
    value = ms / scale
    number = (
        f"&lt;{_MIN_TIME}"
        if 0 < value < _MIN_TIME
        else f"{value:,.{_TIME_DECIMALS}f}"
    )
    if per_step:
        return f"{number} <small>{unit}/step</small>"
    return f"{number} {unit}"


def _show_history(
    panel: Dict[str, Any],
    steps: Sequence[int] = (),
    means: Sequence[Optional[float]] = (),
    distributed: bool = False,
) -> None:
    # Rank selection affects only the breakdown, never the history.
    sig = (tuple(steps), tuple(means), distributed)
    if panel.get("_last_sig") == sig:
        return
    valid = [v for v in means if v is not None]
    visible = bool(valid) and len(steps) == len(means)
    panel["history"].visible = visible
    chart = panel["chart"]
    line = chart.options["series"][0]
    labels: list[str] = []
    points: list[Any] = []
    if visible:
        average = sum(valid) / len(valid)
        panel["value"].content = _duration(average, per_step=True)
        # Keep normal step-to-step jitter from filling the plot.
        low, high, tick = drift_axis_bounds(valid, min_span=average * 0.10)
        axis = chart.options["yAxis"]
        axis.update(min=low, max=high, interval=tick)
        # Use the same unit for every point, even when crossing one second.
        scale, unit = _time_scale(average)
        axis["axisLabel"][":formatter"] = f"v=>(v/{scale})+' {unit}'"
        chart.options["tooltip"][":valueFormatter"] = (
            "v=>{if(v==null)return '—';"
            f"const t=v/{scale};"
            f"return (t>0&&t<{_MIN_TIME}?'<{_MIN_TIME}':"
            f"t.toFixed({_TIME_DECIMALS}))+' {unit}'}}"
        )
        panel["legend"].text = (
            "Average across ranks" if distributed else "Average"
        )
        line["name"] = (
            "Average Step Time across ranks" if distributed else "Step Time"
        )
        for i, step in enumerate(steps):
            # One separator breaks the line even for a very large jump in IDs.
            if i and step != steps[i - 1] + 1:
                labels.append("")
                points.append(None)
            labels.append(f"{step:,}")
            points.append(means[i])
    else:
        panel["value"].content = panel["legend"].text = ""
    chart.options["xAxis"]["data"] = labels
    # Limit tick density on wide cards. ECharts hides overlaps on small ones.
    stride = max(1, round((len(labels) - 1) / 5))
    chart.options["xAxis"]["axisLabel"]["interval"] = stride - 1
    short = len(valid) < 12
    show_symbols = short
    if not short and None in points:
        # A point with no adjacent line segment needs its own marker.
        for i, value in enumerate(points):
            if (
                value is not None
                and (i == 0 or points[i - 1] is None)
                and (i == len(points) - 1 or points[i + 1] is None)
            ):
                points[i] = {"value": value, "symbolSize": 6}
                show_symbols = True
    line.update(
        data=points, showSymbol=show_symbols, symbolSize=6 if short else 0
    )
    chart.update()
    panel["_last_sig"] = sig


def _phase_table(values: StepTimeValues) -> str:
    """Each share uses this rank's own Step Time, even with missing phases."""
    total = values.step_time_ms
    rows = []
    for key, label in _PHASES:
        ms = values.value(key)
        if key == "h2d" and ms is None:
            # No copy events in the window means zero transfer time.
            ms = 0.0
        share = "—"
        style = ""
        if ms is not None and total is not None and total > 0:
            pct = 100 * ms / total
            share = "0%"
            if pct > 0:
                share = "&lt;0.1%" if pct < 0.1 else f"{pct:.1f}%"
                style = f" style='--share:{min(pct, 100):.3f}%'"
        rows.append(
            f"<tr class='tml-{key}'{style}><th scope='row'>{label}</th>"
            f"<td>{_duration(ms)}</td><td>{share}</td></tr>"
        )
    return (
        "<table><thead><tr><th>Phase</th><th>Avg / step</th>"
        "<th>Share</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def _show_phases(panel: Dict[str, Any], window: StepTimeWindow) -> None:
    rank = panel["rank"].value
    facts = window.rank(rank) if rank is not None else None
    count = window.coverage.steps_used
    steps = f"Last {count} steps" if count != 1 else "1 step"
    win = f"{steps} · {window.clock.upper()} clock"
    size = len(window.rank_universe)
    partial = []
    if facts is None:
        html = "Phase breakdown unavailable for the reference rank."
    else:
        values = facts.average
        html = _phase_table(values)
        total = values.step_time_ms
        if size > 1:
            average = _duration(total, per_step=True)
            html += (
                f"<div class='tml-rank-average'>Rank {rank} average"
                f"<strong>{average}</strong></div>"
            )
        if total is None or total <= 0:
            html += "<div class='cmeta'>No phase shares without a positive Step Time.</div>"
        for key, label in _PHASES:
            if key != "h2d" and len(window.ranks_for(key)) < size:
                partial.append(label)
    if len(window.ranks_for("step_time")) < size:
        partial.append("Step Time")
    if partial:
        win += " · partial: " + ", ".join(partial)
    panel["win"].text = win
    panel["phases"].content = html


def _clear(panel: Dict[str, Any], message: str) -> None:
    panel["window"] = panel["selected"] = None
    panel["win"].text = message
    panel["body"].visible = panel["rank"].visible = False
    panel["phases"].content = ""
    if panel["rank"].options:
        panel["rank"].set_options({}, value=None)
    _show_history(panel)


def update_model_combined_section(
    panel: Dict[str, Any], payload: Optional[LiveStepTimeResult]
) -> None:
    if payload is None or payload.freshness == "cold":
        return
    analysis = payload.analysis
    window = analysis.window
    if payload.freshness == "expired" or not window.metrics:
        _clear(panel, "window expired")
        return
    metric = next((m for m in window.metrics if m.metric == "step_time"), None)
    if metric is None:
        _clear(panel, f"{window.clock.upper()} clock · Step Time unavailable")
        return

    distributed = len(window.rank_universe) > 1
    selector = panel["rank"]
    ranks = sorted(f.global_rank for f in window.rank_facts)
    # Follow the diagnostic reference until this viewer picks a rank.
    if panel["selected"] not in ranks:
        panel["selected"] = None
    rank = panel["selected"]
    if not distributed and len(ranks) == 1:
        rank = ranks[0]
    elif rank is None and analysis.diagnosis.reference_rank in ranks:
        rank = analysis.diagnosis.reference_rank
    # Programmatic changes also fire NiceGUI's value handler.
    panel["window"] = None
    if list(selector.options) != ranks:
        selector.set_options({r: f"Rank {r}" for r in ranks}, value=rank)
    elif selector.value != rank:
        selector.value = rank
    selector.visible = distributed and bool(ranks)
    panel["window"] = window
    panel["body"].visible = True
    _show_phases(panel, window)
    _show_history(
        panel,
        window.steps,
        metric.series.mean if metric.series is not None else (),
        distributed,
    )
