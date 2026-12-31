# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Subscriber/timer leak-prune tests (TRA-68 robustness pass)."""

from __future__ import annotations

import logging
import tempfile

import pytest

pytest.importorskip("nicegui")

from traceml_ai.aggregator.display_drivers.nicegui import (  # noqa: E402
    NiceGUIDisplayDriver,
)
from traceml_ai.runtime.settings import TraceMLSettings  # noqa: E402


def _driver() -> NiceGUIDisplayDriver:
    settings = TraceMLSettings(
        mode="dashboard", db_path=tempfile.mktemp(suffix=".db")
    )
    return NiceGUIDisplayDriver(logging.getLogger("test"), settings)


def _fn(cards, data) -> None:  # noqa: ANN001 - test stub
    pass


def test_prune_client_removes_only_that_clients_subscribers() -> None:
    driver = _driver()
    driver._layout_subscribers = {
        "sys": [("c1", {}, _fn), ("c2", {}, _fn)],
        "proc": [("c1", {}, _fn)],
    }
    driver._timer_clients = {"c1", "c2"}

    driver._prune_client("c1")

    # c1 gone everywhere; the now-empty "proc" layout is dropped.
    assert driver._layout_subscribers == {"sys": [("c2", {}, _fn)]}
    assert driver._timer_clients == {"c2"}


def test_prune_client_unknown_id_is_noop() -> None:
    driver = _driver()
    driver._layout_subscribers = {"sys": [("c1", {}, _fn)]}
    driver._timer_clients = {"c1"}

    driver._prune_client("does-not-exist")

    assert driver._layout_subscribers == {"sys": [("c1", {}, _fn)]}
    assert driver._timer_clients == {"c1"}


def test_handle_disconnect_prunes_via_client_id() -> None:
    driver = _driver()
    driver._layout_subscribers = {"sys": [("c1", {}, _fn)]}
    driver._timer_clients = {"c1"}

    class _FakeClient:
        id = "c1"

    driver._handle_disconnect(_FakeClient())

    assert driver._layout_subscribers == {}
    assert driver._timer_clients == set()


def test_prune_client_removes_staleness_label() -> None:
    driver = _driver()
    driver._staleness_labels = {"c1": object(), "c2": object()}
    driver._prune_client("c1")
    assert "c1" not in driver._staleness_labels
    assert "c2" in driver._staleness_labels


def test_repeated_connect_disconnect_does_not_leak() -> None:
    driver = _driver()
    for i in range(100):
        cid = f"client-{i}"
        driver._layout_subscribers.setdefault("sys", []).append((cid, {}, _fn))
        driver._timer_clients.add(cid)
        driver._prune_client(cid)

    assert driver._layout_subscribers == {}
    assert driver._timer_clients == set()


def test_deleted_page_does_not_stop_updates_of_other_pages() -> None:
    """A page whose client was deleted must not freeze the other pages."""
    driver = _driver()
    driver._ui_ready = True
    seen = []

    def gone_update(cards, data) -> None:  # noqa: ANN001 - test stub
        raise RuntimeError(
            "The client this element belongs to has been deleted."
        )

    def gone_on_error() -> None:
        raise RuntimeError(
            "The client this element belongs to has been deleted."
        )

    def live_update(cards, data) -> None:  # noqa: ANN001 - test stub
        seen.append(data)

    driver.latest_data = {"sys": "payload"}
    driver._layout_subscribers = {
        "sys": [
            ("gone", {"on_error": gone_on_error}, gone_update),
            ("live", {}, live_update),
        ]
    }
    driver._timer_clients = {"gone", "live"}

    driver._ui_update_loop()

    assert seen == ["payload"]
    assert [s[0] for s in driver._layout_subscribers["sys"]] == ["live"]
    assert driver._timer_clients == {"live"}


def test_page_deleted_without_a_disconnect_is_dropped(monkeypatch) -> None:
    """NiceGUI deletes a page that never connected; no disconnect fires."""
    from nicegui import app, ui
    from nicegui.client import Client
    from nicegui.page import page

    if not hasattr(app, "on_delete"):
        pytest.skip("app.on_delete needs NiceGUI 3.0")
    monkeypatch.setattr(app, "_disconnect_handlers", [])
    monkeypatch.setattr(app, "_delete_handlers", [])
    monkeypatch.setattr(ui, "run", lambda **_kwargs: None)
    driver = _driver()
    driver._start_ui_server()
    with Client(page("/")) as client:
        driver.subscribe_layout("sys", {}, _fn)
        driver.register_staleness_label(ui.label())
    driver._timer_clients.add(client.id)
    assert driver._layout_subscribers == {"sys": [(client.id, {}, _fn)]}

    client.delete()

    assert driver._layout_subscribers == {}
    assert driver._timer_clients == set()
    assert driver._staleness_labels == {}


def test_page_that_reconnects_keeps_its_updates(monkeypatch) -> None:
    """A brief disconnect must not drop a page until NiceGUI deletes it."""
    from nicegui import app, ui
    from nicegui.client import Client
    from nicegui.page import page

    if not hasattr(app, "on_delete"):
        pytest.skip("app.on_delete needs NiceGUI 3.0")
    monkeypatch.setattr(app, "_disconnect_handlers", [])
    monkeypatch.setattr(app, "_delete_handlers", [])
    monkeypatch.setattr(ui, "run", lambda **_kwargs: None)
    driver = _driver()
    driver._start_ui_server()
    with Client(page("/")) as client:
        driver.subscribe_layout("sys", {}, _fn)
        label = ui.label()
        driver.register_staleness_label(label)
    driver._timer_clients.add(client.id)

    for handler in list(app._disconnect_handlers):
        handler(client)

    assert driver._layout_subscribers == {"sys": [(client.id, {}, _fn)]}
    assert driver._timer_clients == {client.id}
    assert driver._staleness_labels == {client.id: label}

    client.delete()

    assert driver._layout_subscribers == {}
    assert driver._timer_clients == set()
    assert driver._staleness_labels == {}


def test_disconnect_fallback_when_on_delete_missing(monkeypatch) -> None:
    """Older NiceGUI without app.on_delete falls back to app.on_disconnect."""
    from types import SimpleNamespace

    from traceml_ai.aggregator.display_drivers import nicegui as nicegui_mod

    disconnect_handlers = []
    fake_app = SimpleNamespace(
        on_startup=lambda _fn: None,
        on_disconnect=disconnect_handlers.append,
    )
    monkeypatch.setattr(nicegui_mod, "app", fake_app)
    monkeypatch.setattr(nicegui_mod, "define_pages", lambda _driver: None)
    monkeypatch.setattr(nicegui_mod.ui, "run", lambda **_kwargs: None)

    driver = _driver()
    driver._start_ui_server()
    driver._layout_subscribers = {"sys": [("c1", {}, _fn)]}
    driver._timer_clients = {"c1"}
    driver._staleness_labels = {"c1": object()}

    assert len(disconnect_handlers) == 1
    disconnect_handlers[0](SimpleNamespace(id="c1"))

    assert driver._layout_subscribers == {}
    assert driver._timer_clients == set()
    assert driver._staleness_labels == {}
