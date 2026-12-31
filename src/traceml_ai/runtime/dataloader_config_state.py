# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Process-local queue and deduplication state for DataLoader config rows."""

from __future__ import annotations

import threading
import time
from queue import Empty, Full, Queue
from typing import Any, Optional

from traceml_ai.runtime.dataloader_config import (
    DataLoaderConfigInfo,
    fingerprint_dataloader_config,
)

MAX_DISTINCT_CONFIGS = 8
OVERFLOW_FINGERPRINT = "overflow"

_LOCK = threading.Lock()
_QUEUE: Queue = Queue(maxsize=16)
_SEEN_FINGERPRINTS: set[str] = set()
_NEXT_LOADER_INDEX = 0
_NEXT_SEQ = 0
_OVERFLOW_EMITTED = False
_OVERFLOW_COUNT = 0


def publish_dataloader_config(
    info: DataLoaderConfigInfo,
    step_at_capture: Optional[int] = None,
) -> bool:
    """Queue a resolved DataLoader config if its fingerprint is new.

    Deduplicates by config fingerprint per process. After
    ``MAX_DISTINCT_CONFIGS`` distinct configs have been queued, a single
    overflow marker row is emitted so dynamic loaders cannot flood telemetry.
    Returns True only when a new row was enqueued.
    """
    global _NEXT_LOADER_INDEX, _NEXT_SEQ, _OVERFLOW_EMITTED, _OVERFLOW_COUNT

    fingerprint = fingerprint_dataloader_config(info)

    with _LOCK:
        if fingerprint in _SEEN_FINGERPRINTS:
            return False

        if _NEXT_LOADER_INDEX >= MAX_DISTINCT_CONFIGS:
            _OVERFLOW_COUNT += 1
            if _OVERFLOW_EMITTED:
                return False
            row: dict[str, Any] = {
                "seq": _NEXT_SEQ,
                "timestamp_unix_ns": time.time_ns(),
                "loader_index": _NEXT_LOADER_INDEX,
                "fingerprint": OVERFLOW_FINGERPRINT,
                "step_at_capture": step_at_capture,
                "overflow_count": _OVERFLOW_COUNT,
            }
            try:
                _QUEUE.put_nowait(row)
            except Full:
                return False
            _NEXT_SEQ += 1
            _OVERFLOW_EMITTED = True
            return True

        row = {
            "seq": _NEXT_SEQ,
            "timestamp_unix_ns": time.time_ns(),
            "loader_index": _NEXT_LOADER_INDEX,
            "fingerprint": fingerprint,
            "step_at_capture": step_at_capture,
            "overflow_count": 0,
            **info.to_record(),
        }
        try:
            _QUEUE.put_nowait(row)
        except Full:
            return False

        _SEEN_FINGERPRINTS.add(fingerprint)
        _NEXT_LOADER_INDEX += 1
        _NEXT_SEQ += 1
        return True


def pop_dataloader_config_record() -> Optional[dict[str, Any]]:
    """Return one pending DataLoader config row, if present."""
    try:
        row = _QUEUE.get_nowait()
    except Empty:
        return None
    return row if isinstance(row, dict) else None


def has_dataloader_config() -> bool:
    """Return True after this process has recorded at least one config."""
    with _LOCK:
        return bool(_SEEN_FINGERPRINTS)


def reset_dataloader_config_state() -> None:
    """Reset process-local DataLoader config state for tests."""
    global _NEXT_LOADER_INDEX, _NEXT_SEQ, _OVERFLOW_EMITTED, _OVERFLOW_COUNT

    with _LOCK:
        while True:
            try:
                _QUEUE.get_nowait()
            except Empty:
                break
        _SEEN_FINGERPRINTS.clear()
        _NEXT_LOADER_INDEX = 0
        _NEXT_SEQ = 0
        _OVERFLOW_EMITTED = False
        _OVERFLOW_COUNT = 0


__all__ = [
    "MAX_DISTINCT_CONFIGS",
    "OVERFLOW_FINGERPRINT",
    "has_dataloader_config",
    "pop_dataloader_config_record",
    "publish_dataloader_config",
    "reset_dataloader_config_state",
]
