# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Dashboard error surfacing tests (TRA-68 robustness pass)."""

from __future__ import annotations

import logging
import tempfile

import pytest

pytest.importorskip("nicegui")

from traceml_ai.aggregator.display_drivers.nicegui import (  # noqa: E402
    MODEL_COMBINED_LAYOUT,
    MODEL_DIAGNOSTICS_LAYOUT,
    LayoutError,
    NiceGUIDisplayDriver,
    render_error,
)
from traceml_ai.aggregator.display_drivers.nicegui_sections.step_memory_section import (  # noqa: E402
    update_step_memory_section,
)
from traceml_ai.runtime.settings import TraceMLSettings  # noqa: E402


class _FakeWidget:
    def __init__(self) -> None:
        self.text = ""


class _BrokenLogger:
    def error(self, *args: object, **kwargs: object) -> None:
        raise OSError("disk full")


def _driver(logger: object | None = None) -> NiceGUIDisplayDriver:
    settings = TraceMLSettings(
        mode="dashboard", db_path=tempfile.mktemp(suffix=".db")
    )
    resolved_logger = (
        logging.getLogger("test_nicegui_errors") if logger is None else logger
    )
    return NiceGUIDisplayDriver(resolved_logger, settings)


def test_update_display_captures_error_as_layout_error() -> None:
    driver = _driver()
    driver._ui_ready = True

    def boom() -> None:
        raise RuntimeError("db is locked")

    driver._layout_content_fns = {"sys": boom}
    driver.update_display()
    payload = driver.latest_data["sys"]
    assert isinstance(payload, LayoutError)
    assert "db is locked" in payload.message


def test_render_error_sets_visible_message() -> None:
    cards = {"a": _FakeWidget(), "b": _FakeWidget()}
    render_error(cards, "db is locked")
    assert all("db is locked" in widget.text for widget in cards.values())


def test_ui_update_loop_surfaces_error_and_skips_update_fn() -> None:
    driver = _driver()
    driver._ui_ready = True
    cards = {"a": _FakeWidget()}
    called: list = []
    driver._layout_subscribers = {
        "sys": [(None, cards, lambda c, d: called.append(d))]
    }
    driver.latest_data = {"sys": LayoutError("db is locked")}
    driver._ui_update_loop()
    assert "db is locked" in cards["a"].text
    assert called == []  # update_fn is skipped for error payloads


def test_ui_update_loop_logs_once_per_card_and_continues(
    caplog: pytest.LogCaptureFixture,
) -> None:
    driver = _driver()
    driver._ui_ready = True
    sys_cards = {"a": _FakeWidget()}
    proc_cards = {"b": _FakeWidget()}
    updated_proc: list = []

    def fail_sys(_cards: dict, _data: object) -> None:
        raise KeyError("missing_metric")

    def update_proc(cards: dict, data: object) -> None:
        updated_proc.append(data)
        cards["b"].text = f"ok:{data}"

    driver._layout_subscribers = {
        "sys": [(None, sys_cards, fail_sys)],
        "process": [(None, proc_cards, update_proc)],
    }
    driver.latest_data = {"sys": {"cpu": 1}, "process": "healthy"}

    with caplog.at_level(logging.ERROR, logger="test_nicegui_errors"):
        driver._ui_update_loop()
        driver._ui_update_loop()

    assert len(caplog.records) == 1
    msg = caplog.records[0].getMessage()
    assert "sys" in msg
    assert "Traceback (most recent call last):" in msg
    assert "KeyError" in msg
    assert "could not update" in sys_cards["a"].text
    assert updated_proc == ["healthy", "healthy"]
    assert proc_cards["b"].text == "ok:healthy"


def test_ui_update_loop_logs_distinct_entry_for_second_card_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    driver = _driver()
    driver._ui_ready = True
    sys_cards = {"a": _FakeWidget()}
    proc_cards = {"b": _FakeWidget()}

    def fail_sys(_cards: dict, _data: object) -> None:
        raise KeyError("sys_key")

    def fail_proc(_cards: dict, _data: object) -> None:
        raise ValueError("bad_proc")

    driver._layout_subscribers = {
        "sys": [(None, sys_cards, fail_sys)],
        "process": [(None, proc_cards, fail_proc)],
    }
    driver.latest_data = {"sys": {}, "process": {}}

    with caplog.at_level(logging.ERROR, logger="test_nicegui_errors"):
        driver._ui_update_loop()

    assert len(caplog.records) == 2
    assert "sys" in caplog.records[0].getMessage()
    assert "KeyError" in caplog.records[0].getMessage()
    assert "process" in caplog.records[1].getMessage()
    assert "ValueError" in caplog.records[1].getMessage()


def test_ui_update_loop_logs_distinct_errors_on_same_card(
    caplog: pytest.LogCaptureFixture,
) -> None:
    driver = _driver()
    driver._ui_ready = True
    sys_cards = {"a": _FakeWidget()}
    errors: list[Exception] = [
        KeyError("first_error"),
        ValueError("second_error"),
    ]

    def fail_sys(_cards: dict, _data: object) -> None:
        raise errors.pop(0)

    driver._layout_subscribers = {"sys": [(None, sys_cards, fail_sys)]}
    driver.latest_data = {"sys": {}}

    with caplog.at_level(logging.ERROR, logger="test_nicegui_errors"):
        driver._ui_update_loop()
        driver._ui_update_loop()

    assert len(caplog.records) == 2
    assert "sys" in caplog.records[0].getMessage()
    assert "KeyError" in caplog.records[0].getMessage()
    assert "first_error" in caplog.records[0].getMessage()
    assert "sys" in caplog.records[1].getMessage()
    assert "ValueError" in caplog.records[1].getMessage()
    assert "second_error" in caplog.records[1].getMessage()


def test_update_display_logs_content_fn_error_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    driver = _driver()
    driver._ui_ready = True

    def boom() -> None:
        raise RuntimeError("sqlite read failed")

    driver._layout_content_fns = {"sys": boom}

    with caplog.at_level(logging.ERROR, logger="test_nicegui_errors"):
        driver.update_display()
        driver.update_display()

    driver_records = [
        r for r in caplog.records if r.name == "test_nicegui_errors"
    ]
    assert len(driver_records) == 1
    msg = driver_records[0].getMessage()
    assert "sys" in msg
    assert "Traceback (most recent call last):" in msg
    assert "sqlite read failed" in msg


def test_compute_model_payloads_logs_refresh_and_diagnostics_errors(
    caplog: pytest.LogCaptureFixture,
) -> None:
    driver = _driver()

    class _FailingSession:
        def refresh(self) -> object:
            raise RuntimeError("refresh boom")

    class _OkSession:
        def refresh(self) -> object:
            return {"step": 1}

    class _FailingDiagnostics:
        def get_dashboard_renderable(self, _step_time: object) -> object:
            raise ValueError("diag boom")

    driver._step_time_session = _FailingSession()
    driver._model_diagnostics = _FailingDiagnostics()

    with caplog.at_level(logging.ERROR, logger="test_nicegui_errors"):
        res1 = driver._compute_model_payloads()
        driver._compute_model_payloads()

    assert isinstance(res1[MODEL_COMBINED_LAYOUT], LayoutError)
    assert len(caplog.records) == 1
    assert MODEL_COMBINED_LAYOUT in caplog.records[0].getMessage()
    assert (
        "Traceback (most recent call last):" in caplog.records[0].getMessage()
    )

    caplog.clear()
    driver._step_time_session = _OkSession()

    with caplog.at_level(logging.ERROR, logger="test_nicegui_errors"):
        res2 = driver._compute_model_payloads()
        driver._compute_model_payloads()

    assert isinstance(res2[MODEL_DIAGNOSTICS_LAYOUT], LayoutError)
    assert len(caplog.records) == 1
    assert MODEL_DIAGNOSTICS_LAYOUT in caplog.records[0].getMessage()
    assert (
        "Traceback (most recent call last):" in caplog.records[0].getMessage()
    )


def test_step_memory_section_propagates_errors_to_update_loop(
    caplog: pytest.LogCaptureFixture,
) -> None:
    driver = _driver()
    driver._ui_ready = True
    cards = {"win": _FakeWidget(), "hint": _FakeWidget()}

    class _BrokenPayload:
        @property
        def metrics(self) -> object:
            raise RuntimeError("broken step memory")

    driver._layout_subscribers = {
        "step_memory": [(None, cards, update_step_memory_section)]
    }
    driver.latest_data = {"step_memory": _BrokenPayload()}

    with caplog.at_level(logging.ERROR, logger="test_nicegui_errors"):
        driver._ui_update_loop()

    assert len(caplog.records) == 1
    assert "step_memory" in caplog.records[0].getMessage()
    assert (
        "Traceback (most recent call last):" in caplog.records[0].getMessage()
    )
    assert "could not update" in cards["win"].text


def test_logging_failure_never_raises_into_update_loop() -> None:
    driver = _driver(logger=_BrokenLogger())
    driver._ui_ready = True
    cards = {"a": _FakeWidget()}

    def fail(_cards: dict, _data: object) -> None:
        raise RuntimeError("boom")

    driver._layout_subscribers = {"sys": [(None, cards, fail)]}
    driver.latest_data = {"sys": {}}
    driver._ui_update_loop()
    assert "could not update" in cards["a"].text
