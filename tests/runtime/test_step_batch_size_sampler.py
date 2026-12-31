# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from queue import Queue

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from traceml_ai.instrumentation import step_events
from traceml_ai.instrumentation.patches import dataloader_patch
from traceml_ai.instrumentation.step_events import (
    StepBatchSizeBatch,
    StepBatchSizeEvent,
    StepCapture,
)
from traceml_ai.runtime.state import configure_trace_recording
from traceml_ai.samplers.schema.step_batch_size import StepBatchSizeSample
from traceml_ai.samplers.step_batch_size_sampler import StepBatchSizeSampler
from traceml_ai.sdk import wrappers as sdk_wrappers
from traceml_ai.utils import batch_size as batch_size_module


@pytest.fixture
def isolated_batch_size_queue(monkeypatch):
    monkeypatch.delenv("TRACEML_DISABLED", raising=False)
    monkeypatch.setattr(
        step_events, "_STEP_BATCH_SIZE_QUEUE", Queue(maxsize=2048)
    )
    monkeypatch.setattr(step_events, "_ACTIVE_STEP_CAPTURE", StepCapture())
    configure_trace_recording()
    yield
    configure_trace_recording()


@dataclass
class _DataclassBatch:
    inputs: torch.Tensor
    targets: torch.Tensor
    tag: str


def test_compute_batch_bytes_handles_common_containers_and_dedups() -> None:
    t1 = torch.zeros((2, 4), dtype=torch.float32)  # 32 bytes
    t2 = torch.zeros((3,), dtype=torch.int64)  # 24 bytes
    arr = np.zeros((5,), dtype=np.float16)  # 10 bytes

    assert batch_size_module.compute_batch_bytes(t1) == 32
    assert (
        batch_size_module.compute_batch_bytes({"x": t1, "y": (t2, t1)}) == 56
    )
    assert (
        batch_size_module.compute_batch_bytes(
            _DataclassBatch(inputs=t1, targets=t2, tag="meta")
        )
        == 56
    )
    assert batch_size_module.compute_batch_bytes([arr, t1]) == 42
    assert batch_size_module.compute_batch_bytes(torch.empty(0)) == 0
    assert batch_size_module.compute_batch_bytes({"meta": "only"}) is None


def test_compute_batch_bytes_handles_cycles_safely() -> None:
    t = torch.zeros((2, 2), dtype=torch.float32)
    cyclic: list[object] = [t]
    cyclic.append(cyclic)

    assert batch_size_module.compute_batch_bytes(cyclic) == 16


def test_compute_batch_bytes_counts_tensors_built_on_access() -> None:
    class LazyBatch(Mapping):
        def __getitem__(self, key: int) -> torch.Tensor:
            return torch.zeros(4, 8)

        def __iter__(self):
            return iter(range(5))

        def __len__(self) -> int:
            return 5

    assert batch_size_module.compute_batch_bytes(LazyBatch()) == 5 * 128


def test_step_batch_size_sampler_sums_microbatches_per_step(
    isolated_batch_size_queue, monkeypatch
) -> None:
    timestamps = iter([1_000_000_001, 1_000_000_002, 2_000_000_001])
    monkeypatch.setattr(
        batch_size_module.time, "time_ns", lambda: next(timestamps)
    )

    capture_1 = step_events.begin_step_capture()
    batch_size_module.record_step_batch_size(
        torch.zeros((2, 4), dtype=torch.float32)
    )
    batch_size_module.record_step_batch_size(
        torch.zeros((3, 4), dtype=torch.float32)
    )
    assert step_events.complete_step_capture(capture_1, 1)

    capture_2 = step_events.begin_step_capture()
    batch_size_module.record_step_batch_size(
        torch.zeros((1, 4), dtype=torch.float32)
    )
    assert step_events.complete_step_capture(capture_2, 2)

    sampler = StepBatchSizeSampler()
    sampler.sample()

    rows = list(sampler.db.get_table("StepBatchSizeTable") or [])
    assert rows == [
        {
            "seq": 1,
            "timestamp_unix_ns": 1_000_000_002,
            "step": 1,
            "batch_bytes": 80,
            "n_batches": 2,
        },
        {
            "seq": 1,
            "timestamp_unix_ns": 2_000_000_001,
            "step": 2,
            "batch_bytes": 16,
            "n_batches": 1,
        },
    ]
    assert StepBatchSizeSample.from_wire(rows[0]).batch_bytes == 80


def test_aborted_step_capture_discards_batch_size_events(
    isolated_batch_size_queue,
) -> None:
    capture = step_events.begin_step_capture()
    batch_size_module.record_step_batch_size(
        torch.zeros((4, 4), dtype=torch.float32)
    )
    assert step_events.abort_step_capture(capture)
    assert step_events.drain_step_batch_size_batches() == []


def test_completed_batches_drain_after_recording_stops(
    isolated_batch_size_queue, monkeypatch
) -> None:
    capture = step_events.begin_step_capture()
    batch_size_module.record_step_batch_size(
        torch.zeros((2, 2), dtype=torch.float32)
    )
    assert step_events.complete_step_capture(capture, 1)

    configure_trace_recording(max_steps=1).mark_step_flushed(1)
    monkeypatch.setenv("TRACEML_DISABLED", "1")
    sampler = StepBatchSizeSampler()
    sampler.sample()

    rows = list(sampler.db.get_table("StepBatchSizeTable") or [])
    assert len(rows) == 1
    assert rows[0]["step"] == 1
    assert rows[0]["batch_bytes"] == 16
    assert rows[0]["n_batches"] == 1


def test_dataloader_patch_and_manual_wrapper_capture_batch_size(
    isolated_batch_size_queue, monkeypatch
) -> None:
    monkeypatch.setattr(dataloader_patch, "is_tracing_armed", lambda: True)
    loader = DataLoader(
        [torch.ones(4, dtype=torch.float32) for _ in range(2)],
        batch_size=1,
    )

    capture = step_events.begin_step_capture()
    for _ in dataloader_patch._traceml_dataloader_iter(loader):
        pass
    assert step_events.complete_step_capture(capture, 1)

    batches = step_events.drain_step_batch_size_batches()
    assert len(batches) == 1
    assert [evt.batch_bytes for evt in batches[0].events] == [16, 16]

    # Manual wrapper path
    wrapped = sdk_wrappers._WrappedDataLoaderIterator(
        iter([torch.ones(3, dtype=torch.float32)])
    )
    capture_2 = step_events.begin_step_capture()
    next(wrapped)
    assert step_events.complete_step_capture(capture_2, 2)

    batches_2 = step_events.drain_step_batch_size_batches()
    assert len(batches_2) == 1
    assert [evt.batch_bytes for evt in batches_2[0].events] == [12]


def test_manual_wrapper_and_dataloader_patch_count_a_batch_once(
    isolated_batch_size_queue, monkeypatch
) -> None:
    monkeypatch.setattr(dataloader_patch, "is_tracing_armed", lambda: True)
    loader = DataLoader([torch.ones(4) for _ in range(2)], batch_size=1)
    batches = dataloader_patch._traceml_dataloader_iter(loader)
    wrapped = sdk_wrappers._WrappedDataLoaderIterator(x for x in batches)

    for step in (1, 2):
        capture = step_events.begin_step_capture()
        next(wrapped)
        assert step_events.complete_step_capture(capture, step)

    recorded = step_events.drain_step_batch_size_batches()
    assert [[e.batch_bytes for e in b.events] for b in recorded] == [
        [16],
        [16],
    ]


def test_full_batch_size_queue_drops_only_new_batch(
    isolated_batch_size_queue, capsys
) -> None:
    batches = [StepBatchSizeBatch(step) for step in range(2048)]
    for batch in batches:
        step_events.publish_step_batch_size_batch(batch)
    step_events.publish_step_batch_size_batch(
        StepBatchSizeBatch(
            2048,
            [
                StepBatchSizeEvent(
                    batch_bytes=8, timestamp_unix_ns=1, step=2048
                )
            ],
        )
    )

    drained = step_events.drain_step_batch_size_batches()
    assert len(drained) == 2048
    assert "dropping step batch 2048" in capsys.readouterr().err
