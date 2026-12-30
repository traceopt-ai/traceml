# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""The terminal card's GPU aggregate, over devices that did not report.

The dashboard and the terminal card read the same rows and answered this
differently: the dashboard learned to skip a device the sampler could not
read, the terminal card kept averaging its zeros in. Both surfaces are in
this package, so a fix that lands in one of them is half a fix.
"""

from __future__ import annotations

import sqlite3

import pytest
from rich.console import Console

from tests.renderers.system.conftest import GB, gpu
from traceml_ai.renderers.system.cli_compute import SystemCLIComputer
from traceml_ai.renderers.system.renderer import SystemRenderer

NVML_FAILED = {
    "gpu_idx": 1,
    "util": 0.0,
    "mem_used_bytes": 0.0,
    "mem_total_bytes": 0.0,
    "temperature_c": 0.0,
    "power_usage_w": 0.0,
    "power_limit_w": 0.0,
}


def _render_text(path: str) -> str:
    console = Console(record=True, width=100, color_system=None)
    console.print(SystemRenderer(path).get_panel_renderable())
    return console.export_text()


def test_four_busy_gpus_average_to_full(system_db):
    path = system_db(ticks=20, gpus=lambda seq: [gpu(i) for i in range(4)])
    out = SystemCLIComputer(path).compute()
    assert out["gpu_util_avg"] == 100.0
    assert out["gpu_util_skew"] == 0.0


def test_an_nvml_failed_gpu_is_not_averaged_in(system_db):
    """The zeros are a failed read, not an idle device.

    Before this, a healthy four-GPU host read 75% with a 100-point skew.
    """
    path = system_db(
        ticks=20,
        gpus=lambda seq: [gpu(0), dict(NVML_FAILED), gpu(2), gpu(3)],
    )
    out = SystemCLIComputer(path).compute()
    assert out["gpu_util_devices"] == 3
    assert out["gpu_util_avg"] == 100.0
    assert out["gpu_util_skew"] == 0.0
    # Power is a sum over the same rows and must drop the failed device
    # rather than adding its 0 W.
    assert out["gpu_power_usage"] == 66.0 * 3


def test_a_null_util_column_is_not_a_zero_reading(system_db):
    """The other trigger: the device reports, the metric does not.

    `reported` is about the DEVICE. The util mean counts READINGS, so a
    live device with no util value is absent from it.
    """
    path = system_db(
        ticks=20,
        gpus=lambda seq: [gpu(0), gpu(1, util=None), gpu(2), gpu(3)],
    )
    out = SystemCLIComputer(path).compute()
    assert out["gpu_util_devices"] == 3
    assert out["gpu_util_avg"] == 100.0
    assert out["gpu_util_skew"] == 0.0


def test_no_util_readings_render_as_unavailable(system_db):
    """An empty set of readings is unavailable, not an idle measurement."""
    path = system_db(
        ticks=20,
        gpus=lambda seq: [dict(NVML_FAILED, gpu_idx=i) for i in range(4)],
    )

    out = SystemCLIComputer(path).compute()
    assert out["gpu_util_devices"] == 0
    assert out["gpu_util_total"] is None
    assert out["gpu_util_avg"] is None

    text = _render_text(path)
    assert "GPU UTIL N/A" in text
    assert "GPU UTIL 0.0%" not in text


def _null_host_readings(path: str) -> None:
    """Drop the CPU and memory readings on every row.

    Written directly rather than through the fixture: passing None for
    ``cpu_percent`` means "unspecified" there and substitutes a default,
    so the fixture cannot express a NULL column. The dashboard tests take
    the same route for the same reason.
    """
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            "UPDATE system_samples SET cpu_percent = NULL, "
            "ram_used_bytes = NULL"
        )
        conn.commit()
    finally:
        conn.close()


def test_an_unread_host_is_not_an_idle_host(system_db):
    """No CPU or RAM reading on the newest row is not 0%.

    The terminal card reads one row rather than a window, so the trigger
    is narrower than the dashboard's, but the confusion is identical: the
    card read "CPU 0.0%" and "RAM 0.0%" for a host whose readings simply
    never arrived.
    """
    path = system_db(ticks=5)
    _null_host_readings(path)

    out = SystemCLIComputer(path).compute()

    assert out["cpu"] is None
    assert out["ram_used"] is None
    # The capacity is a separate reading and this row still carries it.
    assert out["ram_total"] == 16.0 * GB

    text = _render_text(path)
    assert "CPU N/A" in text
    assert "RAM N/A" in text
    # The exact fabrication being removed: the card read 0.0% for both.
    assert "0.0%" not in text


def test_memory_used_and_total_describe_the_same_devices(system_db):
    """One count, not one per metric.

    The sampler reads memory used and total in one NVML query, so the
    pair arrives together or not at all; other readings can be missing
    on their own. Counting each metric separately let memory USED be
    summed over one set of devices and memory TOTAL over another, and
    the card renders their ratio, which would then describe no real
    machine. Both abstain on the same count now.
    """
    path = system_db(
        ticks=5,
        gpus=lambda seq: [gpu(0), dict(NVML_FAILED), gpu(2), gpu(3)],
    )

    out = SystemCLIComputer(path).compute()

    # Three devices reported; the failed one is in neither sum.
    assert out["gpu_mem_used"] == 3 * 6.3 * GB
    assert out["gpu_mem_total"] == 3 * 16.1 * GB
    assert out["gpu_power_limit"] == 3 * 70.0


def test_a_partly_read_host_still_reports(system_db):
    """One device reading is enough; abstention is for none at all."""
    path = system_db(
        ticks=5,
        gpus=lambda seq: [gpu(0)]
        + [
            gpu(i, util=None, temp=None, power=None, mem_used=None)
            for i in range(1, 4)
        ],
    )

    out = SystemCLIComputer(path).compute()

    assert out["gpu_util_avg"] == 100.0
    assert out["gpu_util_devices"] == 1
    assert out["gpu_temp_max"] == 45.0
    assert out["gpu_power_usage"] == 66.0
    assert out["gpu_mem_used"] == 6.3 * GB


def test_a_genuine_zero_reading_is_reported_as_zero(system_db):
    """The invariant that keeps this change from becoming suppression.

    Every value here is deliberately 0, which is the whole point: a
    device really can sit at 0% with no power draw, and that is a
    measurement. If absence and zero are confused in the other
    direction, this is the test that fails. The devices still carry
    their capacities, because a card at rest reports what it is.
    """
    path = system_db(
        ticks=5,
        cpu=lambda seq: 0.0,
        gpus=lambda seq: [
            gpu(i, util=0.0, temp=0.0, power=0.0, mem_used=0.0)
            for i in range(4)
        ],
    )

    out = SystemCLIComputer(path).compute()

    assert out["cpu"] == 0.0
    assert out["gpu_util_avg"] == 0.0
    assert out["gpu_util_devices"] == 4
    assert out["gpu_mem_used"] == 0.0
    assert out["gpu_temp_max"] == 0.0
    assert out["gpu_power_usage"] == 0.0
    # Nothing was used, so the whole card is free. That is a real
    # headroom, unlike the one an unread level produces.
    assert out["gpu_mem_headroom_min"] == 16.1 * GB

    text = _render_text(path)
    assert "N/A" not in text


def test_a_placeholder_gpu_node_is_not_averaged_into_the_cluster(system_db):
    """An all-zero GPU row on one node is a failed read, not an idle node.

    Older traces wrote the placeholder instead of NULL. Without the skip,
    node-1 contributed 0% util and 0 C, so it won the "worst util" rollup
    and the cluster median fell to 40%.
    """
    path = system_db(
        ticks=5,
        hostnames=("node-0", "node-1"),
        gpus=lambda seq: [gpu(0, util=80.0)],
    )
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            "UPDATE system_gpu_samples SET util = 0, mem_used_bytes = 0, "
            "mem_total_bytes = 0, temperature_c = 0, power_usage_w = 0, "
            "power_limit_w = 0 WHERE hostname = 'node-1'"
        )
        conn.commit()
    finally:
        conn.close()

    out = SystemCLIComputer(path).compute()

    assert out["view"] == "cluster"
    assert out["metrics"]["gpu_util"]["median"] == 80.0
    assert out["metrics"]["gpu_util"]["worst_node"] == "n0"
    assert out["metrics"]["gpu_temp"]["median"] == 45.0
    assert out["metrics"]["gpu_mem"]["median"] == 6.3 / 16.1 * 100.0
    assert out["gpu_available"] is True


def test_a_database_with_no_samples_is_not_an_idle_host(tmp_path):
    """Before the first sample lands there is nothing to report.

    The terminal renderer is registered unconditionally, so this payload
    is what the card draws while a run is starting, and again after a
    read failure once the stale window lapses. It hardcoded zeros, so
    the card opened every run by reporting a host at 0% CPU.
    """
    import sqlite3 as _sqlite3

    from tests.sqlite_fixtures import init_summary_schema

    path = str(tmp_path / "empty.db")
    conn = _sqlite3.connect(path)
    try:
        init_summary_schema(conn)
        conn.commit()
    finally:
        conn.close()

    out = SystemCLIComputer(path).compute()

    assert out["cpu"] is None
    assert out["ram_used"] is None
    assert out["ram_total"] is None
    assert "CPU 0.0%" not in _render_text(path)


@pytest.mark.parametrize(
    ("readings", "expected", "display"),
    [
        ((10.0, None), (10.0, 10.0, "n0"), "CPU 10.0% / 10.0% n0"),
        ((None, None), (None, None, None), "CPU N/A / N/A"),
        ((0.0, None), (0.0, 0.0, "n0"), "CPU 0.0% / 0.0% n0"),
        ((0.0, 10.0), (5.0, 10.0, "n1"), "CPU 5.0% / 10.0% n1"),
    ],
)
def test_cluster_cpu_rollup_distinguishes_missing_from_zero(
    system_db, readings, expected, display
):
    path = system_db(ticks=5, hostnames=("node-0", "node-1"))
    with sqlite3.connect(path) as conn:
        for rank, reading in enumerate(readings):
            conn.execute(
                "UPDATE system_samples SET cpu_percent = ? WHERE node_rank = ?",
                (reading, rank),
            )

    snapshot = SystemCLIComputer(path).compute()
    assert snapshot["view"] == "cluster"
    cpu = snapshot["metrics"]["cpu"]
    assert (cpu["median"], cpu["worst"], cpu["worst_node"]) == expected
    assert display in _render_text(path)
