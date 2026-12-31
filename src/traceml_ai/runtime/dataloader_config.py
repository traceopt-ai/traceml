# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Safe, privacy-preserving runtime extraction of DataLoader settings."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any, Optional


def _safe_getattr(obj: Any, name: str) -> Any:
    """Read an attribute without letting custom properties raise."""
    try:
        return getattr(obj, name)
    except Exception:
        return None


def _safe_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except Exception:
        return None


def _safe_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except Exception:
        return None


def _safe_bool(value: Any) -> Optional[bool]:
    if value is None:
        return None
    try:
        return bool(value)
    except Exception:
        return None


def _safe_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    try:
        text = str(value).strip()
        return text if text else None
    except Exception:
        return None


def _safe_type_name(obj: Any) -> Optional[str]:
    if obj is None:
        return None
    try:
        return type(obj).__name__
    except Exception:
        return None


def _extract_multiprocessing_context(raw: Any) -> Optional[str]:
    if raw is None:
        return None
    if isinstance(raw, str):
        return _safe_str(raw)
    name = _safe_getattr(raw, "name")
    if name is not None:
        return _safe_str(name)
    get_start_method = _safe_getattr(raw, "get_start_method")
    if callable(get_start_method):
        try:
            return _safe_str(get_start_method())
        except Exception:
            return None
    return _safe_type_name(raw)


def _is_iterable_dataset(dataset: Any) -> Optional[bool]:
    if dataset is None:
        return None
    try:
        from torch.utils.data import IterableDataset  # type: ignore

        return isinstance(dataset, IterableDataset)
    except Exception:
        pass
    try:
        # Fallback when torch is unavailable in lightweight test environments.
        return any(
            cls.__name__ == "IterableDataset" for cls in type(dataset).__mro__
        )
    except Exception:
        return None


def _is_custom_collate_fn(collate_fn: Any) -> Optional[bool]:
    if collate_fn is None:
        return None
    try:
        from torch.utils.data._utils.collate import (  # type: ignore
            default_collate,
        )

        return collate_fn is not default_collate
    except Exception:
        pass
    try:
        return getattr(collate_fn, "__name__", None) != "default_collate"
    except Exception:
        return None


@dataclass(frozen=True)
class DataLoaderConfigInfo:
    """Resolved DataLoader configuration captured at runtime.

    Only scalar settings, class names, and booleans are kept. No dataset,
    sampler, or callable reprs leave the process.
    """

    batch_size: Optional[int] = None
    num_workers: Optional[int] = None
    pin_memory: Optional[bool] = None
    pin_memory_device: Optional[str] = None
    persistent_workers: Optional[bool] = None
    prefetch_factor: Optional[int] = None
    drop_last: Optional[bool] = None
    timeout: Optional[float] = None
    multiprocessing_context: Optional[str] = None
    sampler_type: Optional[str] = None
    batch_sampler_type: Optional[str] = None
    dataset_type: Optional[str] = None
    dataset_len: Optional[int] = None
    is_iterable_dataset: Optional[bool] = None
    custom_collate_fn: Optional[bool] = None
    has_worker_init_fn: Optional[bool] = None

    def to_record(self) -> dict[str, Any]:
        """Return a JSON-serializable dict of configuration fields."""
        return asdict(self)


def extract_dataloader_config(loader: Any) -> DataLoaderConfigInfo:
    """Extract resolved settings from a DataLoader-like object.

    Each field is read independently so one missing or raising attribute
    becomes None without dropping the rest of the record.
    """
    batch_sampler = _safe_getattr(loader, "batch_sampler")
    batch_size = _safe_int(_safe_getattr(loader, "batch_size"))
    if batch_size is None and batch_sampler is not None:
        batch_size = _safe_int(_safe_getattr(batch_sampler, "batch_size"))

    num_workers = _safe_int(_safe_getattr(loader, "num_workers"))
    prefetch_factor = (
        None
        if num_workers == 0
        else _safe_int(_safe_getattr(loader, "prefetch_factor"))
    )

    dataset = _safe_getattr(loader, "dataset")
    is_iterable = _is_iterable_dataset(dataset)
    dataset_len: Optional[int] = None
    if dataset is not None and not is_iterable:
        try:
            dataset_len = int(len(dataset))
        except Exception:
            dataset_len = None

    raw_worker_init = _safe_getattr(loader, "worker_init_fn")
    has_worker_init_fn: Optional[bool] = None
    try:
        has_worker_init_fn = raw_worker_init is not None
    except Exception:
        has_worker_init_fn = None

    return DataLoaderConfigInfo(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=_safe_bool(_safe_getattr(loader, "pin_memory")),
        pin_memory_device=_safe_str(_safe_getattr(loader, "pin_memory_device")),
        persistent_workers=_safe_bool(
            _safe_getattr(loader, "persistent_workers")
        ),
        prefetch_factor=prefetch_factor,
        drop_last=_safe_bool(_safe_getattr(loader, "drop_last")),
        timeout=_safe_float(_safe_getattr(loader, "timeout")),
        multiprocessing_context=_extract_multiprocessing_context(
            _safe_getattr(loader, "multiprocessing_context")
        ),
        sampler_type=_safe_type_name(_safe_getattr(loader, "sampler")),
        batch_sampler_type=_safe_type_name(batch_sampler),
        dataset_type=_safe_type_name(dataset),
        dataset_len=dataset_len,
        is_iterable_dataset=is_iterable,
        custom_collate_fn=_is_custom_collate_fn(
            _safe_getattr(loader, "collate_fn")
        ),
        has_worker_init_fn=has_worker_init_fn,
    )


def fingerprint_dataloader_config(info: DataLoaderConfigInfo) -> str:
    """Return a stable short SHA-256 fingerprint for deduplication."""
    payload = json.dumps(
        info.to_record(),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


__all__ = [
    "DataLoaderConfigInfo",
    "extract_dataloader_config",
    "fingerprint_dataloader_config",
]
