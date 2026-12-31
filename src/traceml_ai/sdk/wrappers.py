"""Manual instrumentation wrappers."""

from __future__ import annotations

import functools
import types
from typing import Any, Callable, Iterator

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from traceml_ai.instrumentation.h2d import should_time_h2d
from traceml_ai.instrumentation.patches.dataloader_patch import (
    _timing_allowed as _dataloader_timing_allowed,
)
from traceml_ai.instrumentation.patches.dataloader_patch import (
    is_traceml_dataloader_iterator,
)
from traceml_ai.instrumentation.patches.forward_auto_timer_patch import (
    _enabled as _in_traced_step,
)
from traceml_ai.instrumentation.patches.h2d_auto_timer_patch import (
    _enabled as _in_h2d_scope,
)
from traceml_ai.instrumentation.step_events import TimeScope
from traceml_ai.sdk.instrumentation_policy import (
    manual_instrumentation_active,
    manual_wrapper_disabled,
    require_manual_wrapper_allowed,
)
from traceml_ai.utils.batch_size import record_step_batch_size
from traceml_ai.utils.timing import in_active_step_region, timed_region


def _is_torch_dataloader_iterator(obj: Any) -> bool:
    """
    Detect native and TraceML-patched iterators returned by torch DataLoader.
    """
    typ = type(obj)
    module = str(getattr(typ, "__module__", "") or "")
    name = str(getattr(typ, "__name__", "") or "")
    if module.startswith("torch.utils.data") and name.endswith(
        "DataLoaderIter"
    ):
        return True

    return is_traceml_dataloader_iterator(obj)


class _WrappedDataLoaderIterator:
    """
    Iterator proxy that times `next(...)` as TraceML dataloader fetch.

    This emits the same event name currently used by the automatic DataLoader
    patch path: `_traceml_internal:dataloader_next`.
    """

    def __init__(self, iterator: Iterator[Any]) -> None:
        self._iterator = iterator

    def __iter__(self) -> "_WrappedDataLoaderIterator":
        return self

    def __next__(self) -> Any:
        if (
            not _dataloader_timing_allowed()
            or torch.is_inference_mode_enabled()
            or not torch.is_grad_enabled()
        ):
            return next(self._iterator)

        with timed_region(
            name="_traceml_internal:dataloader_next",
            scope=TimeScope.STEP,
            record_gpu_events=True,
        ):
            batch = next(self._iterator)
        record_step_batch_size(batch)
        return batch


class _WrappedDataLoaderFetch:
    """
    Loader proxy that returns wrapped iterators.

    This is intended for manual Python training loops. It forwards unknown
    attributes to the original loader so existing user code remains natural.
    """

    def __init__(self, loader: Any) -> None:
        self._loader = loader

    def __iter__(self) -> _WrappedDataLoaderIterator:
        return _WrappedDataLoaderIterator(iter(self._loader))

    def __len__(self) -> int:
        return len(self._loader)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._loader, name)


class _WrappedBackwardHandle:
    """
    Thin proxy that times `.backward(...)` on a loss-like object.
    """

    def __init__(self, loss: Any) -> None:
        self._loss = loss

    def backward(self, *args: Any, **kwargs: Any) -> Any:
        if not in_active_step_region() or not manual_instrumentation_active(
            "backward"
        ):
            return self._loss.backward(*args, **kwargs)

        with timed_region(
            name="_traceml_internal:backward_time",
            scope=TimeScope.STEP,
            record_gpu_events=True,
        ):
            return self._loss.backward(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._loss, name)


def wrap_dataloader_fetch(obj: Any) -> Any:
    """
    Wrap a dataloader or iterator for step-scoped fetch timing.

    Supported inputs
    ----------------
    - loader objects that implement `__iter__`
    - iterator objects that implement `__next__`

    Notes
    -----
    - TraceML must be initialized before this wrapper is created.
    - If automatic DataLoader patching owns a torch DataLoader, this raises to
      prevent duplicate instrumentation.
    - Custom iterators remain allowed even when torch DataLoader auto patching
      is active.
    - During inference, wrap the entire loop (including batch fetching) in
      `torch.no_grad()` or `torch.inference_mode()`; `model.eval()` alone does
      not disable fetch timing.
    """
    if manual_wrapper_disabled():
        return obj

    is_iterator = callable(getattr(obj, "__next__", None))
    is_iterable = callable(getattr(obj, "__iter__", None))
    if not is_iterator and not is_iterable:
        raise TypeError(
            "wrap_dataloader_fetch() expects a loader or iterator object."
        )

    is_torch_target = isinstance(obj, DataLoader) or (
        _is_torch_dataloader_iterator(obj)
    )
    if not require_manual_wrapper_allowed(
        "dataloader_fetch",
        "wrap_dataloader_fetch",
        covered_by_automatic_instrumentation=is_torch_target,
    ):
        return obj

    if is_iterator:
        return _WrappedDataLoaderIterator(obj)

    return _WrappedDataLoaderFetch(obj)


def _timed_forward(
    original_forward: Callable[..., Any], /, *args: Any, **kwargs: Any
) -> Any:
    if not _in_traced_step() or not manual_instrumentation_active("forward"):
        return original_forward(*args, **kwargs)

    with timed_region(
        name="_traceml_internal:forward_time",
        scope=TimeScope.STEP,
        record_gpu_events=True,
    ):
        return original_forward(*args, **kwargs)


def wrap_forward(model: nn.Module) -> nn.Module:
    """
    Wrap one model instance's `forward(...)` for step-scoped timing.

    This wrapper mutates the provided model instance in place, but only for that
    instance. It does not patch `nn.Module` globally.
    """
    if manual_wrapper_disabled():
        return model

    if not isinstance(model, nn.Module):
        raise TypeError("wrap_forward() expects an nn.Module instance.")

    if getattr(model, "_traceml_forward_instance_wrapped", False):
        return model

    original_forward = getattr(model, "forward", None)
    if original_forward is None or not callable(original_forward):
        raise TypeError("wrap_forward() requires a callable model.forward.")

    if not require_manual_wrapper_allowed("forward", "wrap_forward"):
        return model

    # A partial, unlike a closure, is deep-copied and pickled together with
    # its bound method, so a copied model runs its own forward.
    wrapped_forward = functools.update_wrapper(
        functools.partial(_timed_forward, original_forward), original_forward
    )

    try:
        model.forward = wrapped_forward  # type: ignore[method-assign]
        model._traceml_forward_instance_wrapped = True  # type: ignore[attr-defined]
        model._traceml_original_forward = original_forward  # type: ignore[attr-defined]
    except Exception as exc:
        raise RuntimeError(
            "TraceML failed to wrap model.forward() in place. "
            "This is fatal for manual forward instrumentation because the "
            "model would otherwise run with inconsistent timing behavior."
        ) from exc

    return model


def wrap_backward(loss: Any) -> Any:
    """
    Wrap a loss-like object so `.backward(...)` emits TraceML backward timing.
    """
    if manual_wrapper_disabled():
        return loss

    backward = getattr(loss, "backward", None)
    if backward is None or not callable(backward):
        raise TypeError(
            "wrap_backward() expects an object with a callable backward() method."
        )

    if not require_manual_wrapper_allowed("backward", "wrap_backward"):
        return loss

    return _WrappedBackwardHandle(loss)


def wrap_optimizer(optimizer: Any) -> Any:
    """
    Wrap one optimizer instance's `.step(...)` in place for TraceML timing.

    This preserves optimizer identity, which is important for integrations like
    `torch.cuda.amp.GradScaler.step(optimizer)` and other tooling that expects
    the real optimizer object.
    """
    if manual_wrapper_disabled():
        return optimizer

    step_fn = getattr(optimizer, "step", None)
    if step_fn is None or not callable(step_fn):
        raise TypeError(
            "wrap_optimizer() expects an object with a callable step() method."
        )

    if not require_manual_wrapper_allowed("optimizer", "wrap_optimizer"):
        return optimizer

    if getattr(optimizer, "_traceml_step_instance_wrapped", False):
        return optimizer

    # Bind the wrapper as a method instead of closing over step_fn. PyTorch
    # schedulers read step.__func__, and deepcopy rebinds a method to the copy.
    @functools.wraps(getattr(step_fn, "__func__", step_fn))
    def _wrapped_step(self: Any, /, *args: Any, **kwargs: Any) -> Any:
        if not in_active_step_region() or not manual_instrumentation_active(
            "optimizer"
        ):
            return self._traceml_original_step(*args, **kwargs)

        with timed_region(
            name="_traceml_internal:optimizer_step",
            scope=TimeScope.STEP,
            record_gpu_events=True,
        ):
            return self._traceml_original_step(*args, **kwargs)

    try:
        optimizer._traceml_original_step = step_fn  # type: ignore[attr-defined]
        optimizer.step = types.MethodType(_wrapped_step, optimizer)  # type: ignore[method-assign]
        optimizer._traceml_step_instance_wrapped = True  # type: ignore[attr-defined]
    except Exception as exc:
        raise RuntimeError(
            "TraceML failed to wrap optimizer.step() in place. "
            "This is fatal for manual optimizer instrumentation because the "
            "optimizer would otherwise run with inconsistent timing behavior."
        ) from exc

    return optimizer


class _WrappedH2D:
    """
    Proxy for a tensor or batch object that times ``.to(...)`` calls.

    This wrapper is consumed by the first ``.to(...)`` invocation: that call
    returns the real transferred tensor/object, not another proxy.  For the
    common pattern of ``x = traceml.wrap_h2d(x); x = x.to(device)`` this
    is sufficient and keeps usage straightforward.

    ``.to(...)`` uses CUDA events when CUDA is available so the measurement
    aligns with GPU-side DMA timing, consistent with forward/backward timing.

    Unknown attributes are forwarded to the wrapped object so code that reads
    tensor attributes (shape, dtype, ...) before calling ``.to(...)`` continues
    to work naturally.
    """

    def __init__(self, obj: Any) -> None:
        self._obj = obj

    def to(self, *args: Any, **kwargs: Any) -> Any:
        if (
            not _in_h2d_scope()
            or not manual_instrumentation_active("h2d")
            or not should_time_h2d(self._obj, args, kwargs)
        ):
            return self._obj.to(*args, **kwargs)

        with timed_region(
            name="_traceml_internal:h2d_time",
            scope=TimeScope.STEP,
            record_gpu_events=True,
        ):
            return self._obj.to(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._obj, name)

    def __len__(self) -> int:
        return len(self._obj)

    def __iter__(self) -> Any:
        return iter(self._obj)

    def __getitem__(self, key: Any) -> Any:
        return self._obj[key]

    def __contains__(self, item: Any) -> bool:
        return item in self._obj

    def __repr__(self) -> str:
        return f"_WrappedH2D({self._obj!r})"


def wrap_h2d(obj: Any) -> Any:
    """
    Wrap a tensor or batch object so qualifying CPU-to-CUDA .to(...) calls are timed.

    Intended for ``manual`` or ``selective`` initialization modes where the
    automatic ``torch.Tensor.to()`` patch is not installed.

    Usage
    -----
    .. code-block:: python

        x = traceml.wrap_h2d(x)
        with traceml.trace_step(model):
            x = x.to(device)       # timed as _traceml_internal:h2d_time

    Notes
    -----
    - TraceML must be initialized before this wrapper is created.
    - The wrapper does not need the object to be a ``torch.Tensor``; any
      object with a ``.to(...)`` method is accepted (e.g. custom batch
      containers).
    - Automatic H2D instrumentation and this manual wrapper are mutually
      exclusive.
    """
    if manual_wrapper_disabled():
        return obj

    to_fn = getattr(obj, "to", None)
    if to_fn is None or not callable(to_fn):
        raise TypeError(
            "wrap_h2d() expects an object with a callable .to() method."
        )

    if not require_manual_wrapper_allowed("h2d", "wrap_h2d"):
        return obj

    return _WrappedH2D(obj)


__all__ = [
    "wrap_dataloader_fetch",
    "wrap_forward",
    "wrap_backward",
    "wrap_optimizer",
    "wrap_h2d",
]
