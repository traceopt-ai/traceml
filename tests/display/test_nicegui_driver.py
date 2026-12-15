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
from traceml_ai.aggregator.display_drivers.nicegui import (  # noqa: E402
    LayoutError,
    NiceGUIDisplayDriver,
    _latest_shared_step,
)
from traceml_ai.aggregator.display_drivers.layout import (  # noqa: E402
    CONTEXT_LAYOUT,
    MODEL_COMBINED_LAYOUT,
    MODEL_DIAGNOSTICS_LAYOUT,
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
    driver = _driver()
    driver._ui_ready = True
    driver._layout_content_fns = {"sys": lambda: {"ok": 1}}
    assert driver._last_data_monotonic is None
    driver.update_display()
    assert driver._last_data_monotonic is not None


def test_update_display_keeps_stale_when_all_payloads_error() -> None:
    driver = _driver()
    driver._ui_ready = True
    driver._compute_model_payloads = lambda: {}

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


def _render_main_page(monkeypatch: pytest.MonkeyPatch, profile: str):
    """Build the dashboard page for ``profile`` and record, per section, the
    row it landed in, in build order, plus each layout subscription."""
    from nicegui import ui

    from traceml_ai.aggregator.display_drivers.nicegui_sections import pages

    page_funcs = []
    monkeypatch.setattr(
        pages.ui, "page", lambda _path: lambda f: page_funcs.append(f) or f
    )
    monkeypatch.setattr(pages.ui, "add_head_html", lambda _html: None)

    placed: list[tuple[str, int]] = []

    def recording(name, build):
        def wrapper(*args, **kwargs):
            cell = ui.context.slot.parent
            placed.append((name, id(cell.parent_slot.parent)))
            return build(*args, **kwargs)

        return wrapper

    for name in (
        "context",
        "model_diagnostics",
        "model_combined",
        "system",
        "process",
        "step_memory",
    ):
        attr = f"build_{name}_section"
        monkeypatch.setattr(pages, attr, recording(name, getattr(pages, attr)))

    driver = _driver(profile=profile)
    subscribed: dict = {}
    monkeypatch.setattr(
        driver,
        "subscribe_layout",
        lambda layout, cards, update: subscribed.setdefault(
            layout, (cards, update)
        ),
    )
    monkeypatch.setattr(driver, "ensure_ui_timer", lambda _s: None)
    pages.define_pages(driver)
    with ui.column():
        page_funcs[-1]()
    return placed, subscribed


@pytest.mark.parametrize("profile", ("run", "deep"))
def test_diagnostics_follows_the_full_width_header(
    monkeypatch: pytest.MonkeyPatch, profile: str
) -> None:
    from traceml_ai.aggregator.display_drivers.nicegui_sections import pages

    placed, subscribed = _render_main_page(monkeypatch, profile)
    names = [name for name, _row in placed]
    rows = dict(placed)

    assert names[:2] == ["context", "model_diagnostics"]
    assert names.count("model_diagnostics") == 1
    assert rows["context"] != rows["model_diagnostics"]
    assert rows["step_memory"] != rows["model_diagnostics"]
    assert sum(row == rows["step_memory"] for _n, row in placed) == 1
    assert names[2:] == ["model_combined", "system", "process", "step_memory"]

    # The diagnostic payload still updates the card, through one subscriber.
    _cards, update = subscribed[MODEL_DIAGNOSTICS_LAYOUT]
    assert update is pages.update_model_diagnostics_section


def test_watch_keeps_run_information_alone_in_the_top_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    placed, subscribed = _render_main_page(monkeypatch, "watch")
    names = [name for name, _row in placed]
    rows = dict(placed)

    assert "model_diagnostics" not in names
    assert MODEL_DIAGNOSTICS_LAYOUT not in subscribed
    header, update = subscribed[CONTEXT_LAYOUT]
    assert "step" not in header["fields"]
    assert sum(row == rows["context"] for _n, row in placed) == 1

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
