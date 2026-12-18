from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import replace

import pytest
from rich.console import Console

from tests.step_time.factories import (
    live_result_from_window,
    rank_average,
    window_from_rank_averages,
)

pytest.importorskip("nicegui")

from traceml_ai.aggregator.display_drivers.nicegui import render_error
from traceml_ai.aggregator.display_drivers.nicegui_sections import (
    model_diagnostics_section as mds,
)
from traceml_ai.aggregator.display_drivers.nicegui_sections.model_combined_section import (
    build_model_combined_section,
    update_model_combined_section,
)
from traceml_ai.diagnostics.model_diagnostics import (
    build_model_diagnostics_payload,
)
from traceml_ai.renderers.step_time.renderer import (
    StepTimeRenderer,
    format_cli_diagnosis,
)
from traceml_ai.reporting.sections.step_time import StepTimeSummarySection
from traceml_ai.step_time.model import (
    StepTimeLoadRequest,
    StepTimeMetric,
    StepTimeSeries,
    StepTimeWindow,
)
from traceml_ai.step_time.pipeline import (
    LiveStepTimeFreshness,
    LiveStepTimeResult,
    LiveStepTimeSession,
)


def _metric(
    name: str,
    value: float,
    worst: float | None = None,
) -> StepTimeMetric:
    return StepTimeMetric(
        metric=name,
        series=None,
        median_total=value,
        worst_total=worst if worst is not None else value,
        worst_rank=0,
        skew_pct=0.0,
    )


_COMPLETE_METRIC_VALUES = {
    "input_wait": 10.0,
    "h2d": 10.0,
    "forward": 20.0,
    "backward": 30.0,
    "optimizer_step": 20.0,
    "residual_proxy": 20.0,
    "traced_step_time": 100.0,
    "step_time": 110.0,
}


def _metrics(
    *,
    omit: tuple[str, ...] = (),
    overrides: dict[str, float] | None = None,
    worst: dict[str, float] | None = None,
) -> list[StepTimeMetric]:
    values = {**_COMPLETE_METRIC_VALUES, **(overrides or {})}
    worst_values = worst or {}
    return [
        _metric(name, value, worst=worst_values.get(name))
        for name, value in values.items()
        if name not in omit
    ]


def _timing(
    *,
    omit: tuple[str, ...] = (),
    **overrides: float,
) -> dict[str, float]:
    values = {**_COMPLETE_METRIC_VALUES, **overrides}
    return _canonical_timing(
        {name: value for name, value in values.items() if name not in omit}
    )


def _canonical_timing(values: dict[str, float]) -> dict[str, float]:
    """Keep direct dashboard fixtures within the canonical timing contract."""
    row = dict(values)
    if "input_wait" not in row or "traced_step_time" not in row:
        row.pop("step_time", None)
    else:
        row["step_time"] = row["input_wait"] + row["traced_step_time"]
    return row


def _payload(
    metrics: list[StepTimeMetric],
    *,
    per_rank_timing: dict[int, dict[str, float]] | None = None,
    clock: str = "cpu",
    freshness: LiveStepTimeFreshness = "live",
) -> LiveStepTimeResult:
    """Build a live result around one canonical Step Time window."""
    if per_rank_timing is None:
        row = {metric.metric: float(metric.median_total) for metric in metrics}
        if "input_wait" not in row or "traced_step_time" not in row:
            row.pop("step_time", None)
        else:
            row["step_time"] = row["input_wait"] + row["traced_step_time"]
        per_rank_timing = {0: row}
    else:
        per_rank_timing = {
            rank: _canonical_timing(values)
            for rank, values in per_rank_timing.items()
        }
    return live_result_from_window(
        window_from_rank_averages(
            per_rank_timing,
            clock="gpu" if clock == "gpu" else "cpu",
            expected_ranks=tuple(sorted(per_rank_timing)),
            metrics=metrics,
            steps_used=5,
        ),
        freshness=freshness,
    )


def _rows(html: str) -> dict[str, tuple[str, str]]:
    return {
        label: (value, share)
        for label, value, share in re.findall(
            r"<th scope='row'>(.*?)</th><td>(.*?)</td><td>(.*?)</td>", html
        )
    }


def test_step_time_dashboard_hero_renders_sparse_metrics() -> None:
    # h2d and residual_proxy were never measured: the hero must still
    # update from the fresh sparse window instead of freezing on the last
    # complete view (issue #259).
    payload = _payload(_metrics(omit=("h2d", "residual_proxy")))
    panel = build_model_combined_section()

    update_model_combined_section(panel, payload)

    assert panel["win"].text == "Last 5 steps · CPU clock · partial: Residual"
    phases = _rows(panel["phases"].content)
    # H2D is occurrence-driven and absent, so it's plain measured-zero.
    assert phases["Host to device"] == ("0.000 ms", "0%")
    # residual_proxy is genuinely unmeasured: a dash, never a fake 0%.
    assert phases["Residual"] == ("—", "—")
    # Measured phases use the canonical 110 ms Step Time denominator directly.
    assert phases["Input wait"] == ("10.000 ms", "9.1%")
    assert "Step Time" not in phases


def test_step_time_dashboard_hero_measured_zero_is_not_partial() -> None:
    payload = _payload(
        _metrics(overrides={"h2d": 0.0, "residual_proxy": 30.0})
    )
    panel = build_model_combined_section()

    update_model_combined_section(panel, payload)

    # A measured-zero H2D is complete coverage, not partial signals.
    assert panel["win"].text == "Last 5 steps · CPU clock"
    assert _rows(panel["phases"].content)["Host to device"] == (
        "0.000 ms",
        "0%",
    )
    assert "—" not in panel["phases"].content


def test_step_time_dashboard_hero_absent_h2d_is_not_partial() -> None:
    # H2D events are occurrence-driven: a run with no host-to-device
    # copies emits none, which is complete coverage, not partial.
    payload = _payload(
        _metrics(omit=("h2d",), overrides={"residual_proxy": 30.0})
    )
    panel = build_model_combined_section()

    update_model_combined_section(panel, payload)

    assert panel["win"].text == "Last 5 steps · CPU clock"
    assert _rows(panel["phases"].content)["Host to device"] == (
        "0.000 ms",
        "0%",
    )


def test_step_time_dashboard_hero_step_time_only_extreme() -> None:
    payload = _payload([_metric("traced_step_time", 100.0)])
    panel = build_model_combined_section()

    update_model_combined_section(panel, payload)

    # The inner envelope alone is not a canonical Step Time denominator.
    # Clear the existing card state rather than substituting it for Step Time.
    assert panel["win"].text == "CPU clock · Step Time unavailable"
    assert panel["phases"].content == ""


def test_absent_optimizer_step_is_not_a_measured_zero() -> None:
    # optimizer_step is occurrence-driven, but "never observed in the whole
    # window" is absence, not an occurrence of zero: the canonical
    # availability rule drops a never-seen optimizer entirely, so the card
    # must not render it as a confident 0%.
    payload = _payload(_metrics(omit=("optimizer_step",)))
    panel = build_model_combined_section()
    update_model_combined_section(panel, payload)

    phases = _rows(panel["phases"].content)
    assert phases["Optimizer"] == ("—", "—")
    assert "Compute" not in phases
    # The available phases keep their own shares rather than rescaling.
    assert phases["Forward"] == ("20.000 ms", "18.2%")
    assert panel["win"].text == "Last 5 steps · CPU clock · partial: Optimizer"


def test_dashboard_clears_when_input_wait_makes_step_time_unavailable() -> (
    None
):
    # residual_proxy can survive an unmeasured input wait, but canonical Step
    # Time cannot. The dashboard must not substitute the inner envelope.
    payload = _payload(
        _metrics(
            omit=("input_wait", "step_time"),
            overrides={"residual_proxy": 10.0},
        )
    )
    panel = build_model_combined_section()
    update_model_combined_section(panel, payload)

    assert panel["win"].text == "CPU clock · Step Time unavailable"
    assert panel["phases"].content == ""

    # Control twin: canonical Step Time restores the existing card.
    with_wait = _payload(_metrics(overrides={"residual_proxy": 10.0}))
    control = build_model_combined_section()
    update_model_combined_section(control, with_wait)
    assert _rows(control["phases"].content)["Residual"] == (
        "10.000 ms",
        "9.1%",
    )


def test_partial_rank_coverage_includes_step_time() -> None:
    # step_time is not a phase, but it is the denominator every share is
    # computed against, so a rank missing it makes the window incomplete
    # exactly as the engine reports it.
    payload = _payload(
        _metrics(),
        per_rank_timing={
            0: _timing(),
            1: _timing(omit=("residual_proxy", "traced_step_time")),
        },
    )
    panel = build_model_combined_section()
    update_model_combined_section(panel, payload)

    assert panel["win"].text == (
        "Last 5 steps · CPU clock · partial: Residual, Step Time"
    )


def test_step_time_dashboard_hero_dark_input_wait_is_not_measured_zero() -> (
    None
):
    # #88/#135 shape: the input stream goes dark while everything else keeps
    # reporting. The card must not derive Step Time from the remaining phases.
    dark_input_wait = _payload(_metrics(omit=("input_wait", "step_time")))
    panel = build_model_combined_section()
    update_model_combined_section(panel, dark_input_wait)

    assert panel["win"].text == "CPU clock · Step Time unavailable"
    assert panel["phases"].content == ""

    # Control twin: input_wait genuinely measured as 0ms is a real 0%,
    # distinct from the unmeasured case above.
    measured_zero_input_wait = _payload(
        _metrics(overrides={"input_wait": 0.0})
    )
    control_panel = build_model_combined_section()
    update_model_combined_section(control_panel, measured_zero_input_wait)
    assert _rows(control_panel["phases"].content)["Input wait"] == (
        "0.000 ms",
        "0%",
    )
    assert control_panel["win"].text == "Last 5 steps · CPU clock"


def test_step_time_dashboard_hero_dead_run_shows_expired() -> None:
    # The CLI sibling distinguishes "no data yet" from "had data, now
    # expired" via live-session freshness; the card must do the same
    # instead of freezing on the last complete view forever.
    good = _payload(_metrics())
    panel = build_model_combined_section()
    update_model_combined_section(panel, good)
    assert panel["win"].text == "Last 5 steps · CPU clock"
    assert _rows(panel["phases"].content)["Backward"] == ("30.000 ms", "27.3%")

    # A never-had-data payload (cold start) must NOT clear the panel --
    # there is nothing to clear yet.
    cold_start = live_result_from_window(StepTimeWindow(), freshness="cold")
    cold_panel = build_model_combined_section()
    update_model_combined_section(cold_panel, cold_start)
    assert cold_panel["win"].text == "waiting for steps"

    # TTL expiry must visibly clear rather than keep showing "good".
    expired = live_result_from_window(StepTimeWindow(), freshness="expired")
    update_model_combined_section(panel, expired)

    assert panel["win"].text == "window expired"
    assert panel["phases"].content == ""


def test_step_time_clears_on_error_and_recovers_the_same_window() -> None:
    series = StepTimeSeries(median=[110], worst=[110], mean=[110])
    metric = replace(_metric("step_time", 110), series=series)
    window = window_from_rank_averages({0: _timing()}, metrics=[metric])
    live = live_result_from_window(replace(window, steps=[1]))
    panel = build_model_combined_section()
    update_model_combined_section(panel, live)
    assert panel["history"].visible

    render_error(panel, "could not update")
    assert panel["win"].text == "Step Time unavailable"
    assert not panel["history"].visible
    assert panel["value"].content == panel["phases"].content == ""
    assert panel["chart"].options["series"][0]["data"] == []

    update_model_combined_section(panel, live)
    assert panel["win"].text == "1 step · CPU clock"
    assert panel["history"].visible
    assert panel["chart"].options["series"][0]["data"] == [110]
    assert _rows(panel["phases"].content)["Backward"] == ("30.000 ms", "27.3%")


def test_step_time_dashboard_hero_recovered_phase_restores_its_row() -> None:
    sparse = _payload(_metrics(omit=("forward",)))
    panel = build_model_combined_section()
    update_model_combined_section(panel, sparse)

    assert _rows(panel["phases"].content)["Forward"] == ("—", "—")
    assert panel["win"].text == "Last 5 steps · CPU clock · partial: Forward"

    # Forward starts reporting again.
    update_model_combined_section(panel, _payload(_metrics()))

    assert _rows(panel["phases"].content)["Forward"] == ("20.000 ms", "18.2%")
    assert panel["win"].text == "Last 5 steps · CPU clock"


def test_step_time_dashboard_hero_flags_partial_rank_coverage() -> None:
    # Aggregate presence is not coverage. Backward is measured on rank 0
    # and absent on rank 1, so the canonical diagnosis calls the window
    # INCOMPLETE; the card must not report it as fully covered just
    # because the aggregate metric exists.
    payload = _payload(
        _metrics(),
        per_rank_timing={
            0: _timing(omit=("residual_proxy",)),
            1: _timing(omit=("backward", "residual_proxy")),
        },
    )
    panel = build_model_combined_section()
    update_model_combined_section(panel, payload)

    assert panel["win"].text == (
        "Last 5 steps · CPU clock · partial: Backward, Residual"
    )

    # Control twin: every rank measured everything -> not partial.
    symmetric = _payload(
        payload.analysis.window.metrics,
        per_rank_timing={rank: _timing() for rank in (0, 1)},
    )
    control = build_model_combined_section()
    update_model_combined_section(control, symmetric)
    assert control["win"].text == "Last 5 steps · CPU clock"


def test_step_time_dashboard_hero_clears_when_step_time_missing() -> None:
    # Stateful: a complete window is drawn first, then a window arrives with
    # no canonical Step Time. The card must clear rather than leave the
    # previous values standing as if they were current.
    panel = build_model_combined_section()
    update_model_combined_section(panel, _payload(_metrics()))
    assert _rows(panel["phases"].content)["Backward"] == ("30.000 ms", "27.3%")

    no_envelope = _payload(
        _metrics(
            omit=(
                "h2d",
                "backward",
                "optimizer_step",
                "residual_proxy",
                "traced_step_time",
                "step_time",
            )
        )
    )
    update_model_combined_section(panel, no_envelope)

    assert panel["win"].text == "CPU clock · Step Time unavailable"
    assert panel["phases"].content == ""


def test_multi_rank_card_defaults_to_reference_rank() -> None:
    payload = _payload(
        _metrics(worst={"step_time": 210.0}),
        per_rank_timing={0: _timing(), 1: _timing()},
        clock="gpu",
    )
    panel = build_model_combined_section()

    update_model_combined_section(panel, payload)

    rows = _rows(panel["phases"].content)
    assert list(rows) == [
        "Input wait",
        "Host to device",
        "Forward",
        "Backward",
        "Optimizer",
        "Residual",
    ]
    assert (
        "Rank 1 average<strong>110.000 <small>ms/step"
        in panel["phases"].content
    )
    assert panel["win"].text == "Last 5 steps · GPU clock"
    assert panel["rank"].visible and panel["rank"].value == 1


def test_single_rank_breakdown_omits_the_rank_label() -> None:
    panel = build_model_combined_section()
    payload = _payload(
        _metrics(
            overrides={
                "h2d": 0.012,
                "optimizer_step": 0.0004,
                "residual_proxy": 49.9876,
            }
        )
    )
    update_model_combined_section(panel, payload)

    phases = _rows(panel["phases"].content)
    assert phases["Backward"] == ("30.000 ms", "27.3%")
    assert phases["Host to device"] == ("0.012 ms", "&lt;0.1%")
    assert phases["Optimizer"] == ("&lt;0.001 ms", "&lt;0.1%")
    assert phases["Residual"] == ("49.988 ms", "45.4%")
    assert not panel["rank"].visible
    assert "Rank" not in panel["phases"].content


def test_rank_selection_only_changes_phases_and_persists() -> None:
    metrics = _metrics(
        omit=("h2d",),
        overrides={
            "input_wait": 50.0,
            "forward": 45.0,
            "backward": 15.0,
            "optimizer_step": 7.5,
            "residual_proxy": 32.5,
        },
    )
    payload = _payload(
        metrics,
        per_rank_timing={
            1: _timing(
                omit=("h2d",),
                input_wait=0.0,
                forward=10.0,
                backward=20.0,
                optimizer_step=10.0,
                residual_proxy=60.0,
            ),
            0: _timing(
                omit=("h2d",),
                input_wait=100.0,
                forward=80.0,
                backward=10.0,
                optimizer_step=5.0,
                residual_proxy=5.0,
            ),
        },
    )
    panel = build_model_combined_section()

    update_model_combined_section(panel, payload)

    # Rank 1 is the diagnostic reference and has a 100 ms mean Step Time.
    assert panel["rank"].visible and panel["rank"].value == 1
    assert _rows(panel["phases"].content) == {
        "Input wait": ("0.000 ms", "0%"),
        "Forward": ("10.000 ms", "10.0%"),
        "Backward": ("20.000 ms", "20.0%"),
        "Optimizer": ("10.000 ms", "10.0%"),
        "Host to device": ("0.000 ms", "0%"),
        "Residual": ("60.000 ms", "60.0%"),
    }

    panel["rank"].value = 0
    assert _rows(panel["phases"].content)["Forward"] == ("80.000 ms", "40.0%")
    update_model_combined_section(panel, payload)
    assert (
        "Rank 0 average<strong>200.000 <small>ms/step"
        in panel["phases"].content
    )

    # A lone reporting rank need not be rank zero.
    update_model_combined_section(
        panel, _payload(_metrics(), per_rank_timing={7: _timing()})
    )
    assert panel["rank"].value == 7
    assert not panel["rank"].visible
    assert "Rank 0" not in panel["phases"].content


@pytest.mark.parametrize("step_ms", (0.0, -1.0))
def test_non_positive_step_time_shows_no_shares(step_ms: float) -> None:
    payload = _payload(
        _metrics(),
        per_rank_timing={0: _timing(input_wait=step_ms, traced_step_time=0.0)},
    )
    panel = build_model_combined_section()

    update_model_combined_section(panel, payload)

    phases = panel["phases"].content
    assert all(share == "—" for _, share in _rows(phases).values())
    assert "--share" not in phases
    assert "No phase shares without a positive Step Time" in phases


def test_disjoint_rank_populations_use_only_reference_rank_phases() -> None:
    payload = _payload(
        _metrics(
            omit=("h2d", "residual_proxy"),
            overrides={
                "forward": 40.0,
                "backward": 40.0,
                "optimizer_step": 10.0,
            },
        ),
        per_rank_timing={
            0: _timing(
                omit=("h2d", "backward", "optimizer_step", "residual_proxy"),
                forward=40.0,
            ),
            1: _timing(
                omit=(
                    "input_wait",
                    "h2d",
                    "forward",
                    "residual_proxy",
                    "traced_step_time",
                ),
                backward=40.0,
                optimizer_step=10.0,
                traced_step_time=120.0,
            ),
        },
    )
    panel = build_model_combined_section()

    update_model_combined_section(panel, payload)

    phases = _rows(panel["phases"].content)
    assert phases["Forward"] == ("40.000 ms", "36.4%")
    assert phases["Backward"] == ("—", "—")


def test_history_without_reference_rank_updates_and_expires() -> None:
    series = StepTimeSeries(median=[], worst=[], mean=[0, None, 100])
    metric = replace(_metric("step_time", 50), series=series)
    window = window_from_rank_averages(
        {7: _timing()}, metrics=[metric], steps_used=3, expected_ranks=(0, 7)
    )
    panel = build_model_combined_section()
    options = panel["chart"].options
    for steps in ([10, 11, 12], [11, 12, 13]):
        live = live_result_from_window(replace(window, steps=steps))
        update_model_combined_section(panel, live)
        assert options["xAxis"]["data"] == [str(s) for s in steps]
    assert options["series"][0]["data"] == [0, None, 100]
    assert panel["history"].visible
    assert panel["value"].content == "50.000 <small>ms/step</small>"
    assert panel["legend"].text == "Average across ranks"
    assert "Phase breakdown unavailable" in panel["phases"].content
    assert _rows(panel["phases"].content) == {}
    panel["rank"].value = 7
    assert "Rank 7 average" in panel["phases"].content
    assert panel["value"].content == "50.000 <small>ms/step</small>"
    assert options["series"][0]["data"] == [0, None, 100]

    update_model_combined_section(panel, replace(live, freshness="expired"))
    assert not panel["history"].visible
    assert not panel["rank"].visible and panel["rank"].value is None
    assert options["series"][0]["data"] == []
    assert options["xAxis"]["data"] == []


def test_history_breaks_at_skipped_step_ids() -> None:
    series = StepTimeSeries(median=[], worst=[], mean=[100, 110, 120])
    metric = replace(_metric("step_time", 110), series=series)
    window = window_from_rank_averages(
        {0: _timing()}, metrics=[metric], steps_used=3
    )
    panel = build_model_combined_section()
    live = live_result_from_window(replace(window, steps=[1, 2, 5]))
    update_model_combined_section(panel, live)

    options = panel["chart"].options
    line = options["series"][0]
    assert options["xAxis"]["data"] == ["1", "2", "", "5"]
    assert line["data"] == [100, 110, None, 120]
    assert line["connectNulls"] is False
    assert panel["value"].content == "110.000 <small>ms/step</small>"


def test_history_uses_one_unit_for_the_entire_window() -> None:
    panel = build_model_combined_section()
    options = panel["chart"].options
    for values, expected, unit in (
        ([999, 1001], "1.000", "s"),
        ([998, 1001], "999.500", "ms"),
    ):
        series = StepTimeSeries(median=[], worst=[], mean=values)
        metric = replace(_metric("step_time", sum(values) / 2), series=series)
        window = window_from_rank_averages(
            {0: _timing()}, metrics=[metric], steps_used=2
        )
        live = live_result_from_window(replace(window, steps=[1, 2]))
        update_model_combined_section(panel, live)
        assert (
            panel["value"].content == f"{expected} <small>{unit}/step</small>"
        )
        assert f" {unit}'" in options["yAxis"]["axisLabel"][":formatter"]
        assert f" {unit}'" in options["tooltip"][":valueFormatter"]
        assert options["series"][0]["data"] == values


def test_steady_history_limits_jitter_and_marks_only_isolated_steps() -> None:
    means: list[float | None] = [109, 111] * 6 + [110]
    series = StepTimeSeries(median=[], worst=[], mean=means)
    metric = replace(_metric("step_time", 110), series=series)
    window = window_from_rank_averages(
        {0: _timing()}, metrics=[metric], steps_used=len(means)
    )
    panel = build_model_combined_section()
    steps = [*range(1, 7), 8, *range(10, 16)]
    update_model_combined_section(
        panel, live_result_from_window(replace(window, steps=steps))
    )

    options = panel["chart"].options
    axis = options["yAxis"]
    assert axis["max"] - axis["min"] >= 0.1 * 110
    line = options["series"][0]
    assert line["showSymbol"] and line["showAllSymbol"]
    assert line["symbolSize"] == 0
    assert line["data"][:6] == means[:6]
    assert line["data"][6:9] == [None, {"value": 109, "symbolSize": 6}, None]


def test_card_builds_without_ribbon_or_verdict() -> None:
    panel = build_model_combined_section()

    assert {"ribbon", "verdict"}.isdisjoint(panel)
    assert not panel["history"].visible
    assert panel["win"].text == "waiting for steps"


def test_sqlite_window_has_one_share_across_live_and_summary_consumers(
    tmp_path,
    monkeypatch,
) -> None:
    db_path = tmp_path / "step-time-pipeline.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("""
            CREATE TABLE step_time_samples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                observed_timestamp_unix_ns INTEGER NOT NULL,
                rank INTEGER,
                global_rank INTEGER,
                local_rank INTEGER,
                world_size INTEGER,
                local_world_size INTEGER,
                node_rank INTEGER,
                hostname TEXT,
                timestamp_unix_ns INTEGER,
                seq INTEGER,
                step INTEGER,
                events_json TEXT NOT NULL
            );
            """)
        conn.execute("""
            CREATE TABLE runtime_environment (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                training_strategy TEXT
            );
            """)
        conn.execute(
            "INSERT INTO runtime_environment(training_strategy) "
            "VALUES ('ddp');"
        )
        values = {
            "_traceml_internal:dataloader_next": 100.0,
            "_traceml_internal:forward_time": 30.0,
            "_traceml_internal:backward_time": 30.0,
            "_traceml_internal:optimizer_step": 30.0,
            "_traceml_internal:step_time": 100.0,
        }
        events_json = json.dumps(
            {
                name: {
                    "cpu": {
                        "duration_ms": value,
                        "cpu_ms": value,
                        "gpu_ms": None,
                        "n_calls": 1,
                    }
                }
                for name, value in values.items()
            }
        )
        conn.executemany(
            """
            INSERT INTO step_time_samples(
                observed_timestamp_unix_ns, rank, global_rank, local_rank, world_size,
                local_world_size, node_rank, hostname, timestamp_unix_ns,
                seq, step, events_json
            ) VALUES (?, 0, 0, 0, 1, 1, 0, 'worker-0', ?, ?, ?, ?);
            """,
            [
                (step, step * 1_000_000_000, step, step, events_json)
                for step in range(1, 31)
            ],
        )
        conn.commit()
    finally:
        conn.close()

    result = LiveStepTimeSession(
        str(db_path),
        request=StepTimeLoadRequest(window_size=30, lookback_factor=4),
    ).refresh()
    window = result.analysis.window
    assert rank_average(window, 0).residual_ms == pytest.approx(10.0)
    assert window.residual_share == pytest.approx(0.05)

    summary = StepTimeSummarySection().build(str(db_path)).payload
    summary_metrics = summary["groups"]["rows"]["0"]["metrics"]
    assert summary_metrics["residual_ms"] == pytest.approx(10.0)
    assert summary_metrics["h2d_ms"] is None

    renderer = StepTimeRenderer(
        LiveStepTimeSession(
            str(db_path),
            request=StepTimeLoadRequest(
                window_size=30,
                lookback_factor=4,
            ),
        )
    )
    console = Console(record=True, width=140, color_system=None)
    console.print(renderer.get_panel_renderable())
    assert "5.0%" in console.export_text()

    diagnostics = build_model_diagnostics_payload(
        step_time_window=window,
        step_time_diagnosis=result.analysis.diagnosis.primary,
        step_memory_metrics=(),
    )
    step_item = next(
        item for item in diagnostics.items if item.source == "step_time"
    )
    assert step_item.evidence["residual"] == "5.0%"

    panel = build_model_combined_section()
    update_model_combined_section(panel, result)
    assert _rows(panel["phases"].content)["Residual"] == ("10.000 ms", "5.0%")
    options = panel["chart"].options
    assert options["xAxis"]["data"] == [str(step) for step in window.steps]
    assert options["series"][0]["data"] == [200.0] * len(window.steps)
    assert panel["legend"].text == "Average"


def test_diagnostics_distinguish_incomplete_balanced_and_info() -> None:
    assert (
        mds._row_sev({"severity": "info", "kind": "INCOMPLETE_DATA"})
        == "neutral"
    )
    assert mds._row_sev({"severity": "info", "kind": "BALANCED"}) == "healthy"
    assert mds._row_sev({"severity": "info", "kind": "CREEP_EARLY"}) == "info"


def test_diagnostics_rail_row_renders_engine_action() -> None:
    # Issue #357: the rail dropped the engine's action, so the dashboard
    # showed a verdict with no next step while the terminal printed one.
    row = mds._row_html(
        {
            "source": "step_time",
            "status": "INPUT-BOUND",
            "reason": "Input wait is 80.0% of the typical CPU Step Time.",
            "action": "Increase workers, prefetch, or storage throughput.",
        }
    )

    assert "Next: Increase workers, prefetch, or storage throughput." in row


def test_diagnostics_rail_row_renders_action_and_note() -> None:
    row = mds._row_html(
        {
            "source": "step_memory",
            "status": "MEMORY-CREEP",
            "reason": "Allocated memory grows across the window.",
            "action": "Check for retained tensors between steps.",
            "note": "peak 12.4 GB on rank 3",
        }
    )

    assert "Next: Check for retained tensors between steps." in row
    assert "peak 12.4 GB on rank 3" in row


@pytest.mark.parametrize("action", (None, "", "   "))
def test_diagnostics_rail_row_omits_next_without_action(
    action: str | None,
) -> None:
    item = {
        "source": "step_time",
        "status": "NO DATA",
        "reason": "Waiting for the first complete window.",
    }
    if action is not None:
        item["action"] = action

    row = mds._row_html(item)

    assert "Next:" not in row
    assert "Waiting for the first complete window." in row


def test_diagnostics_rail_row_truncates_action_like_reason() -> None:
    row = mds._row_html(
        {
            "source": "step_time",
            "status": "INPUT-BOUND",
            "reason": "R" * 300,
            "action": "A" * 300,
            "note": "N" * 300,
        }
    )

    for char in ("R", "A", "N"):
        assert char * 127 + "…" in row
        assert char * 128 not in row


def test_diagnostics_rail_row_never_truncates_inside_an_html_entity() -> None:
    """Cutting escaped text can split ``&amp;`` into literal ``&a``."""
    # Places the '&' where its 5-character entity would straddle the cut.
    long_text = "x" * 125 + "& more text that runs past the cap" + "z" * 40

    row = mds._row_html(
        {
            "source": "step_time",
            "status": "INPUT-BOUND",
            "reason": long_text,
            "action": long_text,
            "note": long_text,
        }
    )

    assert "&amp;" in row
    for broken in ("&a…", "&am…", "&amp…"):
        assert broken not in row


def test_diagnostics_rail_next_line_matches_cli_diagnosis() -> None:
    """One engine verdict reads the same on the terminal and the rail."""
    result = _payload(
        _metrics(
            overrides={
                "input_wait": 80.0,
                "h2d": 0.0,
                "forward": 5.0,
                "backward": 10.0,
                "optimizer_step": 4.0,
                "residual_proxy": 1.0,
                "traced_step_time": 20.0,
            }
        )
    )
    diagnosis = result.analysis.diagnosis.primary
    assert diagnosis.kind == "INPUT_BOUND"
    assert diagnosis.action

    payload = build_model_diagnostics_payload(
        step_time_window=result.analysis.window,
        step_time_diagnosis=diagnosis,
        step_memory_metrics=(),
    ).to_dict()
    item = next(
        entry for entry in payload["items"] if entry["source"] == "step_time"
    )

    assert diagnosis.action in format_cli_diagnosis(diagnosis)
    assert f"Next: {diagnosis.action}" in mds._row_html(item)


@pytest.mark.parametrize(
    ("timing", "memory", "expected"),
    [
        ("info", "info", ["Compute-bound"]),
        ("info", "warn", ["High pressure"]),
        ("warn", "info", ["Input straggler"]),
        ("warn", "warn", ["Input straggler", "High pressure"]),
        ("warn", "crit", ["Critical · High pressure", "Input straggler"]),
    ],
)
def test_diagnostics_summary_keeps_all_alerts_in_priority_order(
    timing: str, memory: str, expected: list[str]
) -> None:
    items = [
        {
            "source": "step_time",
            "severity": timing,
            "status": (
                "INPUT STRAGGLER" if timing == "warn" else "COMPUTE-BOUND"
            ),
        },
        {
            "source": "step_memory",
            "severity": memory,
            "status": "BALANCED" if memory == "info" else "HIGH PRESSURE",
        },
    ]
    overall = memory if memory != "info" else timing
    summary = mds._summary_html(items, overall)
    assert re.findall(r"<strong>(.*?)</strong>", summary) == expected
    assert summary.count("Details") == 1


def test_diagnostics_prefer_time_and_keep_original_details() -> None:
    panel = mds.build_model_diagnostics_section()
    reason = "Compute-bound; forward < backward & optimizer."
    items = [
        {"source": "step_memory", "kind": "NO_GPU", "status": "NO GPU"},
        {"source": "step_time", "status": "COMPUTE-BOUND", "reason": reason},
    ]
    mds.update_model_diagnostics_section(panel, {"items": items})
    summary = panel["summary"].content
    assert summary.count("Compute-bound") == 1
    assert "Forward &lt; backward &amp; optimizer." in summary
    assert "no gpu" not in summary.lower()
    assert "NO GPU" in panel["body"].content
    assert "Compute-bound; forward &lt; backward" in panel["body"].content


@pytest.mark.parametrize("failed", [False, True])
def test_diagnostics_clear_stale_data_and_recover(failed: bool) -> None:
    panel = mds.build_model_diagnostics_section()
    payload = {"items": [{"source": "step_memory", "status": "MEMORY RISING"}]}
    mds.update_model_diagnostics_section(panel, payload)
    assert "Memory rising" in panel["summary"].content

    if failed:
        panel["on_error"]()
    else:
        mds.update_model_diagnostics_section(panel, {"items": []})
    expected = (
        "Diagnostics unavailable" if failed else "Waiting for diagnostics"
    )
    assert expected in panel["placeholder"].content
    assert not panel["disclosure"].visible and panel["placeholder"].visible
    assert not panel["summary"].content and not panel["body"].content

    mds.update_model_diagnostics_section(panel, payload)
    assert panel["disclosure"].visible and not panel["placeholder"].visible
    assert "MEMORY RISING" in panel["body"].content
