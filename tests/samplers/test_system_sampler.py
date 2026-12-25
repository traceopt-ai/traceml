# Copyright 2026 OptAI UG (haftungsbeschraenkt)
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace

import pytest

import traceml_ai.samplers.system_sampler as system_module
from traceml_ai.samplers.schema.system import GPUMetrics, SystemSample
from traceml_ai.samplers.system_sampler import SystemSampler


class _Logger:
    def error(self, *args, **kwargs) -> None:
        return None


def _raise_unavailable(*args, **kwargs):
    raise RuntimeError("unavailable")


def test_collection_failures_are_unavailable_not_zero(monkeypatch) -> None:
    sampler = SystemSampler.__new__(SystemSampler)
    sampler.logger = _Logger()
    sampler.gpu_available = True
    sampler.gpu_count = 1

    monkeypatch.setattr(
        system_module.psutil,
        "cpu_percent",
        _raise_unavailable,
    )
    monkeypatch.setattr(
        system_module.psutil,
        "virtual_memory",
        _raise_unavailable,
    )
    monkeypatch.setattr(
        system_module,
        "nvmlDeviceGetHandleByIndex",
        _raise_unavailable,
    )

    sampler._init_ram()

    assert sampler.ram_total_memory is None
    assert sampler._sample_cpu() is None
    assert sampler._sample_ram() is None
    assert sampler._sample_gpus()[0].to_wire() == [None] * 6

    timestamp_unix_ns = 1_700_000_000_000_000_001
    sent = []
    sampler.sample_idx = 0
    sampler._add_record = sent.append
    monkeypatch.setattr(
        system_module.time, "time_ns", lambda: timestamp_unix_ns
    )

    sampler.sample()

    assert sent[0]["timestamp_unix_ns"] == timestamp_unix_ns


@pytest.mark.parametrize(
    "query, unavailable",
    [
        ("nvmlDeviceGetUtilizationRates", {"util"}),
        ("nvmlDeviceGetMemoryInfo", {"mem_used", "mem_total"}),
        ("nvmlDeviceGetTemperature", {"temperature"}),
        ("nvmlDeviceGetPowerUsage", {"power_usage"}),
        ("nvmlDeviceGetPowerManagementLimit", {"power_limit"}),
    ],
)
def test_unsupported_nvml_query_keeps_other_gpu_readings(
    monkeypatch, query, unavailable
) -> None:
    sampler = SystemSampler.__new__(SystemSampler)
    sampler.logger = _Logger()
    sampler.gpu_available = True
    sampler.gpu_count = 2

    queries = {
        "nvmlDeviceGetUtilizationRates": SimpleNamespace(gpu=97),
        "nvmlDeviceGetMemoryInfo": SimpleNamespace(used=6e9, total=8e9),
        "nvmlDeviceGetTemperature": 71,
        "nvmlDeviceGetPowerUsage": 80_000,
        "nvmlDeviceGetPowerManagementLimit": 250_000,
    }
    monkeypatch.setattr(
        system_module, "nvmlDeviceGetHandleByIndex", lambda index: index
    )
    for name, value in queries.items():

        def fake(handle, *args, _name=name, _value=value):
            if handle == 0 and _name == query:
                _raise_unavailable()
            return _value

        monkeypatch.setattr(system_module, name, fake)

    first, second = sampler._sample_gpus()

    complete = {
        "util": 97.0,
        "mem_used": 6e9,
        "mem_total": 8e9,
        "temperature": 71.0,
        "power_usage": 80.0,
        "power_limit": 250.0,
    }
    assert first == GPUMetrics(
        **{k: None if k in unavailable else v for k, v in complete.items()}
    )
    assert second == GPUMetrics(**complete)


def test_nullable_system_sample_round_trips_through_wire_schema() -> None:
    sample = SystemSample(
        sample_idx=1,
        timestamp_unix_ns=2_000_000_001,
        cpu_percent=None,
        ram_used=None,
        ram_total=None,
        gpu_available=True,
        gpu_count=1,
        gpus=[GPUMetrics(None, None, None, None, None, None)],
    )

    wire = sample.to_wire()
    assert "ts" not in wire
    assert SystemSample.from_wire(wire) == sample
