# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""The context strip has its own renderer, layout key, and subscription.

The strip must not ride on the System payload: a System window that is
empty or stale says nothing about which run this is or which ranks are
reporting. The driver feeds CONTEXT_LAYOUT from ``ContextRenderer`` on
every tick, in both profiles, and ``update_context_section`` consumes that
payload directly.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

pytest.importorskip("nicegui")

from tests.sqlite_fixtures import (  # noqa: E402
    init_summary_schema,
    insert_process_sample,
    insert_system_sample,
    sqlite_database,
)
from traceml_ai.aggregator.display_drivers.layout import (  # noqa: E402
    CONTEXT_LAYOUT,
    SYSTEM_LAYOUT,
)
from traceml_ai.aggregator.display_drivers.nicegui import (  # noqa: E402
    LayoutError,
    NiceGUIDisplayDriver,
)
from traceml_ai.aggregator.display_drivers.nicegui_sections.context_section import (  # noqa: E402,E501
    build_context_section,
    update_context_section,
)
from traceml_ai.renderers.base_renderer import DashboardRenderer  # noqa: E402
from traceml_ai.renderers.context.renderer import ContextRenderer  # noqa: E402
from traceml_ai.runtime.settings import TraceMLSettings  # noqa: E402


def _write(db: Path) -> None:
    with sqlite_database(db, init_summary_schema) as conn:
        for seq in range(3):
            insert_system_sample(
                conn,
                row_id=seq + 1,
                rank=0,
                ts=100.0 + 2.0 * seq,
                gpu_available=False,
                gpu_count=0,
                world_size=2,
                hostname="node-a",
                seq=seq,
            )
            for rank in range(2):
                insert_process_sample(
                    conn,
                    row_id=10 + seq * 2 + rank,
                    rank=rank,
                    ts=100.0 + 2.0 * seq,
                    gpu_available=False,
                    gpu_count=0,
                    global_rank=rank,
                    world_size=2,
                    hostname="node-a",
                    seq=seq,
                )


def _driver(db: Path, profile: str) -> NiceGUIDisplayDriver:
    settings = TraceMLSettings(
        mode="dashboard", profile=profile, db_path=str(db)
    )
    return NiceGUIDisplayDriver(logging.getLogger("test"), settings)


def test_context_renderer_owns_its_layout(tmp_path: Path) -> None:
    db = tmp_path / "t.db"
    _write(db)
    renderer = ContextRenderer(db_path=str(db))
    assert isinstance(renderer, DashboardRenderer)
    assert renderer.layout_section_name == CONTEXT_LAYOUT
    payload = renderer.get_dashboard_renderable()
    assert payload["world_size"] == 2
    assert payload["ranks_reporting"] == 2
    assert payload["last_data_ts"] == 104.0


@pytest.mark.parametrize("profile", ("run", "watch"))
def test_driver_feeds_context_layout_in_both_profiles(
    tmp_path: Path, profile: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "t.db"
    _write(db)
    driver = _driver(db, profile)
    monkeypatch.setattr(
        driver._step_time_session, "refresh", lambda: {"steps": []}
    )
    monkeypatch.setattr(
        driver._model_diagnostics,
        "get_dashboard_renderable",
        lambda _st: {"items": []},
    )
    driver._register_once()
    assert CONTEXT_LAYOUT in driver._layout_content_fns
    driver._ui_ready = True
    driver.tick()
    ctx = driver.latest_data[CONTEXT_LAYOUT]
    assert ctx["ranks_reporting"] == 2
    assert ctx["world_size"] == 2
    # The System payload no longer carries the strip's facts.
    system = driver.latest_data[SYSTEM_LAYOUT]
    # The System payload is typed now; its context carries only the fields
    # the System block owns, and the strip's cross-rank count is not one.
    assert not hasattr(system.rollups.ctx, "ranks_reporting")


def test_update_context_section_consumes_the_context_payload() -> None:
    cards = build_context_section({"run_name": "demo"}, lambda _: None)
    step, number = cards["fields"]["step"]
    _, execution = cards["fields"]["execution"]
    payload = {
        "world_size": 4,
        "ranks_reporting": 4,
        "latest_shared_step": 997,
        "gpu_count": 4,
        "gpus_observed": 4,
        "node_count": 1,
        "training_strategy": "ddp",
        "first_data_ts": 1000.0,
        "last_data_ts": 1146.0,
    }
    update_context_section(cards, payload, now=1147.0)
    assert execution.text == "4 ranks · DDP"
    assert step.visible and number.text == "Step 997"
    assert cards["liveness"].text == "Live"

    # A missing rank clears the previous step on the same widgets.
    payload.update(ranks_reporting=3, latest_shared_step=None)
    update_context_section(cards, payload, now=1200.0)
    assert not step.visible
    assert execution.text == "3/4 ranks reporting · DDP"
    assert cards["liveness"].text == "Stale · 54s"
    assert cards["fields"]["age"][1].text == "54s"
    # A payload shaped like the old System rollups is ignored, not misread.
    update_context_section(cards, {"rollups": {"ctx": payload}})
    assert execution.text == "3/4 ranks reporting · DDP"

    payload.update(
        last_data_ts=1200.0, ranks_reporting=4, latest_shared_step=998
    )
    update_context_section(cards, payload, now=1201.0)
    assert cards["liveness"].text == "Live"
    assert not cards["fields"]["age"][0].visible
    assert step.visible and number.text == "Step 998"


@pytest.mark.parametrize(
    "failure", [LayoutError("read failed"), {"last_data_ts": "invalid"}]
)
def test_header_clears_live_data_on_error_and_recovers(
    tmp_path: Path, failure: object
) -> None:
    driver = _driver(tmp_path / "t.db", "run")
    driver._ui_ready = True
    cards = build_context_section(
        {"run_name": "demo", "script_name": "train.py"}, lambda _: None
    )
    driver.subscribe_layout(
        CONTEXT_LAYOUT,
        cards,
        lambda c, data: update_context_section(c, data, now=101.0),
    )
    status = cards["liveness"]
    step, number = cards["fields"]["step"]
    live = {
        "last_data_ts": 100.0,
        "ranks_reporting": 1,
        "latest_shared_step": 7,
    }
    driver.latest_data = {CONTEXT_LAYOUT: live}
    driver._ui_update_loop()
    assert "tml-live" in status.classes and step.visible

    driver.latest_data = {CONTEXT_LAYOUT: failure}
    driver._ui_update_loop()
    assert status.text == "Unavailable" and "tml-live" not in status.classes
    assert all(
        not row.visible and not label.text
        for row, label in cards["fields"].values()
    )
    assert cards["button"].visible  # The script is still available.

    driver.latest_data = {CONTEXT_LAYOUT: {**live, "latest_shared_step": 8}}
    driver._ui_update_loop()
    assert status.text == "Live" and "tml-live" in status.classes
    assert step.visible and number.text == "Step 8"
