# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Process-local state for resolved DataLoader configuration telemetry.

Each distinct configuration a completed training step used becomes one row.
This module must not import torch: the sampler registry imports it on the
torch-free ``watch`` path.
"""

from __future__ import annotations

import time
from queue import Empty, Queue
from typing import Any

# A loop that rebuilds its loader with new settings every step must not flood
# telemetry, so later distinct configurations are ignored.
MAX_CONFIGS = 8

_CONFIG_QUEUE: Queue = Queue()
_SEEN: set[tuple] = set()


def _read(obj: Any, name: str, kind: type) -> Any:
    """Return an attribute of exactly ``kind``, else None for unknown."""
    try:
        value = getattr(obj, name)
    except Exception:
        return None
    return value if type(value) is kind else None


def _class_name(obj: Any, name: str) -> str | None:
    """Return an attribute's class name, never its repr."""
    try:
        value = getattr(obj, name)
    except Exception:
        return None
    return type(value).__name__ if value is not None else None


def read_dataloader_config(loader: Any) -> dict[str, Any]:
    """Read the settings a DataLoader resolved to. Unknown values are None."""
    batch_size = _read(loader, "batch_size", int)
    if batch_size is None:
        # DataLoader drops its own batch_size when given a batch_sampler.
        try:
            batch_size = _read(loader.batch_sampler, "batch_size", int)
        except Exception:
            pass
    return {
        "batch_size": batch_size,
        "num_workers": _read(loader, "num_workers", int),
        "pin_memory": _read(loader, "pin_memory", bool),
        "persistent_workers": _read(loader, "persistent_workers", bool),
        "prefetch_factor": _read(loader, "prefetch_factor", int),
        "sampler_type": _class_name(loader, "sampler"),
        "batch_sampler_type": _class_name(loader, "batch_sampler"),
    }


def publish_dataloader_config(config: dict[str, Any], step: int) -> bool:
    """Queue a configuration the first time this process uses it."""
    key = tuple(config.values())
    if key in _SEEN or len(_SEEN) >= MAX_CONFIGS:
        return False
    _CONFIG_QUEUE.put_nowait(
        {
            "seq": len(_SEEN),
            "timestamp_unix_ns": time.time_ns(),
            "step_at_capture": step,
            **config,
        }
    )
    _SEEN.add(key)
    return True


def pop_dataloader_config_record() -> dict[str, Any] | None:
    """Return one pending configuration row, if present."""
    try:
        return _CONFIG_QUEUE.get_nowait()
    except Empty:
        return None


def reset_dataloader_config_state() -> None:
    """Reset process-local DataLoader configuration state for tests."""
    while pop_dataloader_config_record() is not None:
        pass
    _SEEN.clear()


__all__ = [
    "MAX_CONFIGS",
    "pop_dataloader_config_record",
    "publish_dataloader_config",
    "read_dataloader_config",
    "reset_dataloader_config_state",
]
