import threading
import time

import torch
from torch.optim.optimizer import (
    register_optimizer_step_post_hook,
    register_optimizer_step_pre_hook,
)

from traceml_ai.instrumentation import collectives
from traceml_ai.instrumentation.step_events import TimeEvent, TimeScope
from traceml_ai.runtime.arming import is_tracing_armed
from traceml_ai.runtime.state import should_record_trace_events
from traceml_ai.utils.cuda_event_pool import get_cuda_event
from traceml_ai.utils.timing import _traceml_disabled, record_event

_OPT_TLS = threading.local()
_HANDLES = None


def _enabled() -> bool:
    return bool(getattr(_OPT_TLS, "_traceml_optimizer_enabled", False))


def _inflight() -> dict[int, tuple]:
    inflight = getattr(_OPT_TLS, "_traceml_opt_inflight", None)
    if inflight is None:
        inflight = {}
        _OPT_TLS._traceml_opt_inflight = inflight
    return inflight


def _should_time_optimizer_step() -> bool:
    return (
        is_tracing_armed()
        and _enabled()
        and not _traceml_disabled()
        and should_record_trace_events()
    )


class optimizer_auto_timer:
    """
    Context manager that enables automatic optimizer step timing during its
    scope.

    The previous thread-local state is restored on exit so nested tracing
    contexts preserve the outer context's timing state. Exiting the outermost
    scope clears any in-flight optimizer timing left behind by an exception;
    unresolved CUDA event references are dropped rather than returned to the
    reuse pool, matching ``StepCapture._abort()``.
    """

    def __init__(self, enabled: bool = True) -> None:
        self._enabled = bool(enabled)
        self._prev_enabled = False

    def __enter__(self) -> "optimizer_auto_timer":
        self._prev_enabled = _enabled()
        _OPT_TLS._traceml_optimizer_enabled = self._enabled
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        _OPT_TLS._traceml_optimizer_enabled = self._prev_enabled
        if not self._prev_enabled:
            # Drop unresolved CUDA event references so PyTorch retires them
            # safely instead of returning unrecorded/in-flight events to the
            # reuse pool.
            _inflight().clear()
        return False


def install_optimizer_time_hooks() -> None:
    """
    Install async optimizer step timing.

    - Emits a TimeEvent named `_traceml_internal:optimizer_step`
    - Uses CUDA events without synchronization
    - GPU timing is resolved later by the sampler
    - Safe for AMP, non-AMP, DDP
    - Only records while inside an active automatic traced step on this thread
    - Idempotent
    """
    global _HANDLES
    if _HANDLES is not None:
        return

    def pre_hook(optimizer, args, kwargs):
        inflight = _inflight()
        opt_id = id(optimizer)
        if not _should_time_optimizer_step():
            inflight.pop(opt_id, None)
            return

        cpu_start = time.time()

        gpu_start = gpu_end = None
        device = "cpu"

        if torch.cuda.is_available():
            try:
                device = f"cuda:{torch.cuda.current_device()}"
                gpu_start = get_cuda_event()
                gpu_end = get_cuda_event()
                gpu_start.record()
            except Exception:
                gpu_start = gpu_end = None
                device = "cpu"

        inflight[opt_id] = (
            cpu_start,
            gpu_start,
            gpu_end,
            device,
            collectives.enter_region("_traceml_internal:optimizer_step"),
        )

    def post_hook(optimizer, args, kwargs):
        rec = _inflight().pop(id(optimizer), None)
        if rec is None or not _should_time_optimizer_step():
            return

        cpu_start, gpu_start, gpu_end, device, previous = rec
        collectives.restore_region(previous)
        cpu_end = time.time()

        try:
            if gpu_start and gpu_end:
                gpu_end.record()
                evt = TimeEvent(
                    name="_traceml_internal:optimizer_step",
                    device=device,
                    cpu_start=cpu_start,
                    cpu_end=cpu_end,
                    gpu_start=gpu_start,
                    gpu_end=gpu_end,
                    scope=TimeScope.STEP,
                )
            else:
                evt = TimeEvent(
                    name="_traceml_internal:optimizer_step",
                    device="cpu",
                    cpu_start=cpu_start,
                    cpu_end=cpu_end,
                    scope=TimeScope.STEP,
                )

            record_event(evt)

        except Exception:
            # Absolutely nothing here may break training
            pass

    _HANDLES = (
        register_optimizer_step_pre_hook(pre_hook),
        register_optimizer_step_post_hook(post_hook),
    )


def ensure_optimizer_timing_installed() -> None:
    import torch

    if getattr(torch.optim.Optimizer, "_traceml_opt_hooks_installed", False):
        return
    install_optimizer_time_hooks()
    torch.optim.Optimizer._traceml_opt_hooks_installed = True


def reset_optimizer_timing() -> None:
    """
    Remove the global optimizer-step timing hooks, clear in-flight state, and
    reset the installed flag.

    Inverse of ``ensure_optimizer_timing_installed()``; intended for test
    cleanup. Best-effort and never raises. The auto path can reinstall the
    hooks, but this does not change the declared init configuration or permit
    ``wrap_optimizer()`` when auto mode owns optimizer timing.
    """
    global _HANDLES
    if _HANDLES is not None:
        for handle in _HANDLES:
            try:
                handle.remove()
            except Exception:
                pass
        _HANDLES = None
    _inflight().clear()
    _OPT_TLS._traceml_optimizer_enabled = False
    try:
        if hasattr(torch.optim.Optimizer, "_traceml_opt_hooks_installed"):
            torch.optim.Optimizer._traceml_opt_hooks_installed = False
    except Exception:
        pass
