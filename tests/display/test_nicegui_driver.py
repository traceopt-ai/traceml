# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the NiceGUI display driver (TRA-68 robustness pass)."""

from __future__ import annotations

import logging
import socket
import tempfile

import pytest

pytest.importorskip("nicegui")

from tests.step_time.factories import (  # noqa: E402
    live_result_from_window,
    summary_step_events,
    window_from_events,
)
from traceml_ai.aggregator.display_drivers.layout import (  # noqa: E402
    CONTEXT_LAYOUT,
    MODEL_COMBINED_LAYOUT,
    MODEL_DIAGNOSTICS_LAYOUT,
    MODEL_MEMORY_LAYOUT,
    PROCESS_LAYOUT,
    SYSTEM_LAYOUT,
)
from traceml_ai.aggregator.display_drivers.nicegui import (  # noqa: E402
    LayoutError,
    NiceGUIDisplayDriver,
    _latest_shared_step,
)
from traceml_ai.runtime.settings import TraceMLSettings  # noqa: E402
from traceml_ai.step_time.model import StepTimeWindow  # noqa: E402
from traceml_ai.step_time.pipeline import (  # noqa: E402
    LiveStepTimeFreshness,
    LiveStepTimeResult,
)


def _driver(**settings_kwargs) -> NiceGUIDisplayDriver:
    settings = TraceMLSettings(
        mode="dashboard",
        db_path=tempfile.mktemp(suffix=".db"),
        **settings_kwargs,
    )
    return NiceGUIDisplayDriver(logging.getLogger("test"), settings)


def test_settings_dashboard_defaults() -> None:
    settings = TraceMLSettings()
    assert settings.dashboard_port == 8765
    assert settings.dashboard_auto_open is True


def test_driver_uses_settings_port() -> None:
    assert _driver(dashboard_port=9999)._port == 9999


def test_driver_uses_settings_auto_open() -> None:
    assert _driver(dashboard_auto_open=False)._show is False


def test_driver_defaults_match_settings_defaults() -> None:
    driver = _driver()
    assert driver._port == 8765
    assert driver._show is True


def test_driver_passes_sampler_interval_to_process_renderer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import traceml_ai.aggregator.display_drivers.nicegui as nicegui_driver

    captured: dict[str, object] = {}

    class ProcessRendererSpy:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(
        nicegui_driver,
        "ProcessRenderer",
        ProcessRendererSpy,
    )

    _driver(sampler_interval_sec=60.0)

    assert captured["sampler_interval_s"] == 60.0


def test_staleness_text_empty_before_any_data() -> None:
    driver = _driver()
    assert driver._last_data_monotonic is None
    assert driver.staleness_text(now=100.0) == ""


def test_staleness_text_fresh_after_recent_update() -> None:
    driver = _driver()
    driver._last_data_monotonic = 100.0
    assert driver.staleness_text(now=101.0) == ""


def test_staleness_text_stale_after_gap() -> None:
    driver = _driver()
    driver._last_data_monotonic = 100.0
    assert driver.staleness_text(now=120.0) == "stale 20s"


def test_update_display_records_timestamp_on_success() -> None:
    driver = _driver(profile="watch")
    driver._ui_ready = True
    driver._layout_content_fns = {"sys": lambda: {"ok": 1}}
    assert driver._last_data_monotonic is None
    driver.update_display()
    assert driver._last_data_monotonic is not None


def test_update_display_keeps_stale_when_all_payloads_error() -> None:
    driver = _driver(profile="watch")
    driver._ui_ready = True

    def boom() -> None:
        raise RuntimeError("x")

    driver._layout_content_fns = {"sys": boom}
    driver.update_display()
    # All sections errored -> not "fresh", timestamp stays unset.
    assert driver._last_data_monotonic is None


def test_ui_loop_updates_staleness_label() -> None:
    driver = _driver()
    driver._ui_ready = True
    driver._last_data_monotonic = 0.0  # ancient -> stale

    class _FakeLabel:
        def __init__(self) -> None:
            self.text = ""

    label = _FakeLabel()
    driver._staleness_labels = {None: label}
    driver._ui_update_loop()
    assert "stale" in label.text


def test_start_returns_when_port_already_in_use() -> None:
    # TRA-68 integration: a held port must not hang start(); the pre-check
    # short-circuits to a failure without launching a doomed server thread.
    blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    blocker.bind(("127.0.0.1", 0))
    blocker.listen(1)
    port = blocker.getsockname()[1]
    try:
        driver = _driver(dashboard_port=port)
        driver.start()
        assert driver._ui_started is True
        assert driver._server_thread is None  # never launched
    finally:
        blocker.close()


def test_define_pages_registers_without_error() -> None:
    from traceml_ai.aggregator.display_drivers.nicegui_sections.pages import (
        define_pages,
    )

    # Smoke: page/route registration (incl. the staleness-label wiring path)
    # must import and run without raising.
    define_pages(_driver())


def _render_main_page(
    monkeypatch: pytest.MonkeyPatch,
    profile: str,
    add_body_html=lambda _html: None,
):
    """Render the client once and capture its actual layout subscriptions."""
    from nicegui import ui

    from traceml_ai.aggregator.display_drivers.nicegui_sections import pages

    page_funcs = []
    monkeypatch.setattr(
        pages.ui, "page", lambda _path: lambda f: page_funcs.append(f) or f
    )
    monkeypatch.setattr(pages.ui, "add_head_html", lambda _html: None)
    monkeypatch.setattr(pages.ui, "add_body_html", add_body_html)

    subscribed = {}

    def record(layout, cards, update):
        assert layout not in subscribed
        subscribed[layout] = (cards, update)

    driver = _driver(profile=profile)
    monkeypatch.setattr(driver, "subscribe_layout", record)
    monkeypatch.setattr(driver, "ensure_ui_timer", lambda _s: None)
    pages.define_pages(driver)
    with ui.column() as page:
        page_funcs[-1]()
    return page, subscribed


def _tab_name(element):
    return next(
        (
            p.props["name"]
            for p in element.ancestors()
            if p.tag == "q-tab-panel"
        ),
        None,
    )


@pytest.mark.parametrize("profile", ("run", "watch"))
def test_shared_header_and_resource_tabs(
    monkeypatch: pytest.MonkeyPatch, profile: str
) -> None:
    from traceml_ai.aggregator.display_drivers.nicegui_sections import pages

    page, subscribed = _render_main_page(monkeypatch, profile)
    header, _ = subscribed[CONTEXT_LAYOUT]
    assert _tab_name(header["button"]) is None

    # Each tab strip shares a browser-side selection with its own panels.
    main, resources = (e for e in page.descendants() if e.tag == "q-tabs")
    views, details, trainer = (
        e for e in page.descendants() if e.tag == "q-tab-panels"
    )
    assert (
        trainer.props[":model-value"]
        == "window.traceMLNavigation.trainerMetric"
    )
    assert main.props[":model-value"] == views.props[":model-value"]
    assert resources.props[":model-value"] == details.props[":model-value"]
    assert main.props[":model-value"] != resources.props[":model-value"]
    assert _tab_name(resources) == "Resources"

    system, _ = subscribed[SYSTEM_LAYOUT]
    process, _ = subscribed[PROCESS_LAYOUT]
    assert _tab_name(system["grid"]) == "Overview"
    assert _tab_name(system["gpu_chart"]) == "GPUs"
    assert _tab_name(system["device_summary"]) == "GPUs"
    assert _tab_name(system["cpu_chart"]) == "Host system"
    assert _tab_name(system["ram_chart"]) == "Host system"
    assert _tab_name(process["grid"]) == "Trainer process"

    if profile == "watch":
        assert set(subscribed) == {
            CONTEXT_LAYOUT,
            SYSTEM_LAYOUT,
            PROCESS_LAYOUT,
        }
    else:
        diagnostics, update = subscribed[MODEL_DIAGNOSTICS_LAYOUT]
        timing, _ = subscribed[MODEL_COMBINED_LAYOUT]
        memory, _ = subscribed[MODEL_MEMORY_LAYOUT]
        assert update is pages.update_model_diagnostics_section
        assert _tab_name(diagnostics["disclosure"]) == "Overview"
        assert _tab_name(timing["chart"]) == "Overview"
        assert _tab_name(memory["container"]) == "Overview"


def test_run_details_start_closed_in_the_browser(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Without a start value, aria-expanded is missing until the first click.
    body = []
    _render_main_page(monkeypatch, "run", body.append)
    assert "runDetails: false" in "".join(body)


def test_cpu_only_hides_gpu_tab_when_host_data_arrives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from traceml_ai.renderers.system.dashboard_models import (
        SystemDashboardPayload,
    )

    page, subscribed = _render_main_page(monkeypatch, "run")
    system, update = subscribed[SYSTEM_LAYOUT]
    gpu_tab = next(
        e
        for e in page.descendants()
        if e.tag == "q-tab" and e.props["name"] == "GPUs"
    )
    scripts = []
    monkeypatch.setattr(gpu_tab.client, "run_javascript", scripts.append)
    update(system, SystemDashboardPayload())
    assert gpu_tab.visible
    assert not scripts

    cpu_only = SystemDashboardPayload(window_len=1)
    update(system, cpu_only)
    update(system, cpu_only)
    assert not gpu_tab.visible
    assert len(scripts) == 1

    update(system, SystemDashboardPayload(window_len=1, gpu_available=True))
    assert gpu_tab.visible
    assert len(scripts) == 1


def test_watch_updates_rank_coverage_without_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, subscribed = _render_main_page(monkeypatch, "watch")
    header, update = subscribed[CONTEXT_LAYOUT]
    assert "step" not in header["fields"]

    payload = {"world_size": 2, "ranks_reporting": 1, "last_data_ts": 100.0}
    update(header, payload, now=101.0)
    row, label = header["fields"]["execution"]
    assert row.visible and label.text == "1/2 ranks reporting"
    assert "tml-missing" in row.classes

    payload["ranks_reporting"] = 2
    update(header, payload, now=101.0)
    assert label.text == "2 ranks"
    assert "tml-missing" not in row.classes


def test_dashboard_sections_build_without_error() -> None:
    from traceml_ai.aggregator.display_drivers.nicegui_sections.model_combined_section import (
        build_model_combined_section,
    )
    from traceml_ai.aggregator.display_drivers.nicegui_sections.model_diagnostics_section import (
        build_model_diagnostics_section,
    )
    from traceml_ai.aggregator.display_drivers.nicegui_sections.process_section import (
        build_process_section,
    )
    from traceml_ai.aggregator.display_drivers.nicegui_sections.step_memory_section import (
        build_step_memory_section,
    )
    from traceml_ai.aggregator.display_drivers.nicegui_sections.system_section import (
        build_system_section,
    )

    # Smoke the actual section construction performed when a browser renders
    # the dashboard route. This catches NiceGUI element signature changes.
    build_model_combined_section()
    build_system_section()
    build_process_section()
    build_step_memory_section()
    build_model_diagnostics_section()


@pytest.mark.parametrize(
    "freshness",
    ("cold", "live", "bridged", "expired"),
)
def test_dashboard_tick_fans_out_one_step_time_result(
    monkeypatch: pytest.MonkeyPatch,
    freshness: LiveStepTimeFreshness,
) -> None:
    """Only a successful read can supply progress to the header."""
    driver = _driver()
    context = {"world_size": 2, "ranks_reporting": 2}
    event = summary_step_events(input_wait_gpu=None, steps=1)[0]
    window = window_from_events(
        {0: {997: event, 1000: event}, 1: {997: event}}, max_rows=100
    )
    result = live_result_from_window(
        window,
        freshness=freshness,
    )
    refreshes: list[object] = []
    diagnostics_inputs: list[object] = []

    def refresh() -> LiveStepTimeResult:
        refreshes.append(result)
        return result

    def render_diagnostics(
        step_time: LiveStepTimeResult,
    ) -> dict[str, list[object]]:
        diagnostics_inputs.append(step_time)
        return {"items": []}

    monkeypatch.setattr(driver._step_time_session, "refresh", refresh)
    monkeypatch.setattr(
        driver._model_diagnostics,
        "get_dashboard_renderable",
        render_diagnostics,
    )
    for renderer in driver._renderers:
        payload = (
            context if renderer.layout_section_name == CONTEXT_LAYOUT else {}
        )
        monkeypatch.setattr(
            renderer,
            "get_dashboard_renderable",
            lambda data=payload: data,
        )

    driver._ui_ready = True
    driver.tick()

    assert refreshes == [result]
    assert diagnostics_inputs == [result]
    assert driver.latest_data[MODEL_COMBINED_LAYOUT] is result
    assert driver.latest_data[MODEL_DIAGNOSTICS_LAYOUT] == {"items": []}
    progress = driver.latest_data[CONTEXT_LAYOUT]["latest_shared_step"]
    assert progress == (997 if freshness == "live" else None)
    assert "latest_shared_step" not in context


def test_progress_requires_both_reporting_and_timing_for_every_rank() -> None:
    event = summary_step_events(input_wait_gpu=None, steps=1)[0]
    context = {"world_size": 2, "ranks_reporting": 2}
    for ranks, reporting in [((0,), 2), ((0, 2), 2), ((0, 1), 1)]:
        window = window_from_events(
            {rank: {1000: event} for rank in ranks}, max_rows=100
        )
        context["ranks_reporting"] = reporting
        assert (
            _latest_shared_step(context, live_result_from_window(window))
            is None
        )
    assert _latest_shared_step(context, LayoutError("read failed")) is None


def test_diagnostics_failure_does_not_hide_shared_step_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rail presentation failure must not discard a valid hero result."""
    driver = _driver()
    result = live_result_from_window(StepTimeWindow())

    monkeypatch.setattr(
        driver._step_time_session,
        "refresh",
        lambda: result,
    )

    def fail(_step_time: LiveStepTimeResult) -> None:
        raise RuntimeError("rail failed")

    monkeypatch.setattr(
        driver._model_diagnostics,
        "get_dashboard_renderable",
        fail,
    )

    payloads = driver._compute_model_payloads()

    assert payloads[MODEL_COMBINED_LAYOUT] is result
    assert isinstance(payloads[MODEL_DIAGNOSTICS_LAYOUT], LayoutError)
