# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Input batch byte-size measurement for TraceML instrumentation."""

from __future__ import annotations

import os
import time
from collections.abc import Mapping
from dataclasses import fields as dataclass_fields
from dataclasses import is_dataclass
from typing import Any, Optional

import numpy as np
import torch

from traceml_ai.instrumentation.step_events import (
    StepBatchSizeEvent,
    record_step_batch_size_event,
)
from traceml_ai.runtime.state import should_record_trace_events


def _traceml_disabled() -> bool:
    return os.environ.get("TRACEML_DISABLED") == "1"


def _tensor_bytes(tensor: torch.Tensor) -> int:
    """Return payload bytes for a PyTorch tensor without syncing CUDA."""
    try:
        if getattr(tensor, "is_sparse", False):
            return _tensor_bytes(tensor._values()) + _tensor_bytes(
                tensor._indices()
            )
        return int(tensor.numel()) * int(tensor.element_size())
    except Exception:
        return 0


def compute_batch_bytes(batch: Any) -> Optional[int]:
    """Return total tensor/array payload bytes in ``batch``, or ``None``.

    Walks common container types (mappings, lists, tuples, sets, dataclasses)
    and deduplicates repeated object references by ``id`` to avoid double
    counting and cycles. Returns ``None`` when no tensor or ndarray is found.
    """
    # Holding the visited objects keeps Python from reusing their ids for
    # tensors that a container builds on access.
    seen: dict[int, Any] = {}
    total = 0
    found = False

    def _visit(obj: Any) -> None:
        nonlocal total, found
        if obj is None or isinstance(
            obj, (str, bytes, bytearray, memoryview, int, float, bool)
        ):
            return

        obj_id = id(obj)
        if obj_id in seen:
            return

        if isinstance(obj, torch.Tensor):
            seen[obj_id] = obj
            found = True
            total += _tensor_bytes(obj)
            return

        if isinstance(obj, np.ndarray):
            seen[obj_id] = obj
            found = True
            total += int(obj.nbytes)
            return

        if isinstance(obj, Mapping):
            seen[obj_id] = obj
            for value in obj.values():
                _visit(value)
            return

        if isinstance(obj, (list, tuple, set, frozenset)):
            seen[obj_id] = obj
            for item in obj:
                _visit(item)
            return

        if is_dataclass(obj) and not isinstance(obj, type):
            seen[obj_id] = obj
            for field in dataclass_fields(obj):
                _visit(getattr(obj, field.name, None))

    _visit(batch)
    return int(total) if found else None


def record_step_batch_size(batch: Any, *, prefetched: bool = False) -> None:
    """Measure ``batch`` size in bytes and submit it to the active capture."""
    if _traceml_disabled() or not should_record_trace_events():
        return
    try:
        batch_bytes = compute_batch_bytes(batch)
        if batch_bytes is None:
            return
        record_step_batch_size_event(
            StepBatchSizeEvent(
                batch_bytes=int(batch_bytes),
                timestamp_unix_ns=time.time_ns(),
                prefetched=prefetched,
            )
        )
    except Exception:
        # Instrumentation must never interrupt training.
        return


__all__ = ["compute_batch_bytes", "record_step_batch_size"]
