"""Regression tests for step-scoped backward and optimizer timing (#767)."""

from __future__ import annotations

import threading

import pytest
import torch
import torch.nn as nn

import traceml_ai as traceml
from traceml_ai.instrumentation.hooks import optimizer_hooks
from traceml_ai.instrumentation.patches import (
    backward_auto_timer_patch,
    forward_auto_timer_patch,
    h2d_auto_timer_patch,
)
from traceml_ai.instrumentation.patches.backward_auto_timer_patch import (
    patch_backward,
)
from traceml_ai.instrumentation.patches.forward_auto_timer_patch import (
    patch_forward,
)
from traceml_ai.instrumentation.patches.h2d_auto_timer_patch import (
    h2d_auto_timer,
)
from traceml_ai.instrumentation.step_events import (
    TimeEvent,
    TimeScope,
    abort_step_capture,
    begin_step_capture,
    complete_step_capture,
    drain_step_memory_events,
    drain_step_time_batches,
)
from traceml_ai.runtime.arming import _set_tracing_armed, is_tracing_armed
from traceml_ai.runtime.state import (
    configure_trace_recording,
    reset_trace_session_state,
)
from traceml_ai.sdk import initial, instrumentation
from traceml_ai.utils.timing import (
    in_active_step_region,
    record_event,
    timed_region,
)

BACKWARD_EVENT = "_traceml_internal:backward_time"
OPTIMIZER_EVENT = "_traceml_internal:optimizer_step"
DATALOADER_EVENT = "_traceml_internal:dataloader_next"
H2D_EVENT = "_traceml_internal:h2d_time"
STEP_EVENT = "_traceml_internal:step_time"


@pytest.fixture(autouse=True)
def _clean_traceml_state(monkeypatch):
    """Isolate TraceML global config, hooks, arming, and queues per test."""
    prev_armed = is_tracing_armed()
    prev_config = initial._INIT_CONFIG
    monkeypatch.setattr(
        torch.Tensor,
        "backward",
        backward_auto_timer_patch._ORIG_TENSOR_BACKWARD,
    )
    monkeypatch.setattr(
        torch.autograd,
        "backward",
        backward_auto_timer_patch._ORIG_AUTOGRAD_BACKWARD,
    )
    monkeypatch.setattr(
        torch, "_traceml_backward_patched", False, raising=False
    )
    monkeypatch.setattr(
        nn.Module, "__call__", forward_auto_timer_patch._ORIG_MODULE_CALL
    )
    monkeypatch.setattr(
        nn.Module, "_traceml_forward_patched", False, raising=False
    )
    monkeypatch.setattr(
        torch.Tensor, "to", h2d_auto_timer_patch._ORIG_TENSOR_TO
    )
    monkeypatch.setattr(
        torch.Tensor, "_traceml_h2d_patched", False, raising=False
    )
    monkeypatch.delenv("TRACEML_DISABLED", raising=False)
    monkeypatch.setattr(
        instrumentation, "_publish_runtime_environment", lambda model: None
    )
    optimizer_hooks.reset_optimizer_timing()
    abort_step_capture(begin_step_capture())
    drain_step_time_batches()
    drain_step_memory_events()
    reset_trace_session_state()
    configure_trace_recording(max_steps=None)
    try:
        yield
    finally:
        optimizer_hooks.reset_optimizer_timing()
        abort_step_capture(begin_step_capture())
        drain_step_time_batches()
        drain_step_memory_events()
        reset_trace_session_state()
        configure_trace_recording()
        initial._INIT_CONFIG = prev_config
        _set_tracing_armed(prev_armed)


def _configure_mode(mode: str) -> None:
    if mode == "auto":
        initial._INIT_CONFIG = initial.TraceMLInitConfig(
            mode="auto",
            patch_dataloader=True,
            patch_forward=True,
            patch_backward=True,
            patch_h2d=True,
            source="test",
        )
        patch_forward()
        patch_backward()
        _set_tracing_armed(True)
    elif mode == "manual":
        initial._INIT_CONFIG = initial.TraceMLInitConfig(
            mode="manual",
            patch_dataloader=False,
            patch_forward=False,
            patch_backward=False,
            patch_h2d=False,
            source="test",
        )
        _set_tracing_armed(False)
    elif mode == "selective":
        initial._INIT_CONFIG = initial.TraceMLInitConfig(
            mode="selective",
            patch_dataloader=False,
            patch_forward=True,
            patch_backward=False,
            patch_h2d=False,
            source="test",
        )
        patch_forward()
        _set_tracing_armed(True)
    else:
        raise ValueError(f"Unsupported mode: {mode}")


def _count_events(batch, name: str) -> int:
    return sum(1 for event in batch.events if event.name == name)


@pytest.mark.parametrize("mode", ["manual", "selective", "auto"])
def test_untraced_updates_do_not_carry_over_backward_or_optimizer_events(mode):
    """Issue #767: 1 traced + 3 untraced + 1 traced -> 1 bwd, 1 opt."""
    _configure_mode(mode)
    model = nn.Linear(4, 2, bias=False)
    nn.init.constant_(model.weight, 1.0)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    if mode in ("manual", "selective"):
        optimizer = traceml.wrap_optimizer(optimizer)

    def run_update() -> None:
        optimizer.zero_grad()
        loss = model(torch.ones(2, 4)).sum()
        if mode in ("manual", "selective"):
            traceml.wrap_backward(loss).backward()
        else:
            loss.backward()
        assert model.weight.grad is not None
        assert torch.all(model.weight.grad != 0)
        before = model.weight.detach().clone()
        optimizer.step()
        assert not torch.equal(model.weight.detach(), before)

    # Step 1: traced (also installs auto optimizer hooks in auto mode)
    with instrumentation.trace_step(model):
        run_update()

    # Valid pre-step input timing already in the shared capture must survive
    record_event(TimeEvent(DATALOADER_EVENT, "cpu", 0.0, 0.01))

    # 3 untraced updates: must compute gradients and update parameters
    # without appending backward or optimizer events to the pending capture.
    for _ in range(3):
        run_update()

    pending_names = [e.name for e in begin_step_capture().timing_events]
    assert pending_names == [DATALOADER_EVENT]

    # Step 2: traced
    with instrumentation.trace_step(model):
        run_update()

    batches = drain_step_time_batches()
    assert len(batches) == 2

    first, last = batches[0], batches[1]
    assert first.step == 1
    assert _count_events(first, BACKWARD_EVENT) == 1
    assert _count_events(first, OPTIMIZER_EVENT) == 1

    assert last.step == 2
    assert _count_events(last, BACKWARD_EVENT) == 1
    assert _count_events(last, OPTIMIZER_EVENT) == 1
    assert _count_events(last, DATALOADER_EVENT) == 1


@pytest.mark.parametrize("mode", ["manual", "selective", "auto"])
def test_gradient_accumulation_preserves_multiple_backward_events(mode):
    """Multiple backward calls inside one traced step are all recorded."""
    _configure_mode(mode)
    model = nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    if mode in ("manual", "selective"):
        optimizer = traceml.wrap_optimizer(optimizer)

    with instrumentation.trace_step(model):
        optimizer.zero_grad()
        for _ in range(3):
            loss = model(torch.ones(2, 4)).sum() / 3.0
            if mode in ("manual", "selective"):
                traceml.wrap_backward(loss).backward()
            else:
                loss.backward()
        optimizer.step()

    (batch,) = drain_step_time_batches()
    assert _count_events(batch, BACKWARD_EVENT) == 3
    assert _count_events(batch, OPTIMIZER_EVENT) == 1


@pytest.mark.parametrize("mode", ["manual", "selective", "auto"])
def test_multi_optimizer_steps_are_each_timed_once_inside_step(mode):
    """Two optimizers in one step emit 2 optimizer events; 0 outside."""
    _configure_mode(mode)
    model_a = nn.Linear(4, 2)
    model_b = nn.Linear(2, 1)
    opt_a = torch.optim.SGD(model_a.parameters(), lr=0.1)
    opt_b = torch.optim.SGD(model_b.parameters(), lr=0.1)
    if mode in ("manual", "selective"):
        opt_a = traceml.wrap_optimizer(opt_a)
        opt_b = traceml.wrap_optimizer(opt_b)

    with instrumentation.trace_step(model_a):
        opt_a.zero_grad()
        opt_b.zero_grad()
        loss = model_b(model_a(torch.ones(2, 4))).sum()
        if mode in ("manual", "selective"):
            traceml.wrap_backward(loss).backward()
        else:
            loss.backward()
        opt_a.step()
        opt_b.step()

    drain_step_time_batches()

    # Untraced updates for both optimizers emit nothing
    opt_a.zero_grad()
    opt_b.zero_grad()
    loss = model_b(model_a(torch.ones(2, 4))).sum()
    if mode in ("manual", "selective"):
        traceml.wrap_backward(loss).backward()
    else:
        loss.backward()
    opt_a.step()
    opt_b.step()
    assert begin_step_capture().timing_events == []

    # Second traced step emits exactly 2 optimizer events and 1 backward
    with instrumentation.trace_step(model_a):
        opt_a.zero_grad()
        opt_b.zero_grad()
        loss = model_b(model_a(torch.ones(2, 4))).sum()
        if mode in ("manual", "selective"):
            traceml.wrap_backward(loss).backward()
        else:
            loss.backward()
        opt_a.step()
        opt_b.step()

    (batch,) = drain_step_time_batches()
    assert _count_events(batch, BACKWARD_EVENT) == 1
    assert _count_events(batch, OPTIMIZER_EVENT) == 2


def test_monai_step_region_times_sdk_wrapped_optimizer_without_trace_step():
    """MONAI manages step boundaries via step_time region, not trace_step."""
    initial._INIT_CONFIG = initial.TraceMLInitConfig(
        mode="selective",
        patch_dataloader=False,
        patch_forward=False,
        patch_backward=False,
        patch_h2d=True,
        source="test",
    )
    _set_tracing_armed(True)

    model = nn.Linear(4, 2)
    optimizer = traceml.wrap_optimizer(
        torch.optim.SGD(model.parameters(), lr=0.1)
    )

    # Calls outside MONAI's step_time region update weights but emit nothing
    for _ in range(2):
        optimizer.zero_grad()
        model(torch.ones(2, 4)).sum().backward()
        before = model.weight.detach().clone()
        optimizer.step()
        assert not torch.equal(model.weight.detach(), before)
    assert begin_step_capture().timing_events == []

    # Inside MONAI's step_time region, wrapped backward and optimizer record
    for step_idx in (1, 2):
        capture = begin_step_capture()
        with timed_region(STEP_EVENT, scope=TimeScope.STEP):
            optimizer.zero_grad()
            loss = model(torch.ones(2, 4)).sum()
            traceml.wrap_backward(loss).backward()
            optimizer.step()
        complete_step_capture(capture, step_idx)

    # Another call outside MONAI's step_time region must not leak into capture
    optimizer.zero_grad()
    traceml.wrap_backward(model(torch.ones(2, 4)).sum()).backward()
    optimizer.step()
    assert begin_step_capture().timing_events == []

    batches = drain_step_time_batches()
    assert [b.step for b in batches] == [1, 2]
    assert all(_count_events(b, BACKWARD_EVENT) == 1 for b in batches)
    assert all(_count_events(b, OPTIMIZER_EVENT) == 1 for b in batches)


def test_wrapped_backward_and_optimizer_share_the_step_region_condition():
    """Both wrappers follow the step region, not the auto timers' flags."""
    _configure_mode("manual")
    model = nn.Linear(4, 2)
    optimizer = traceml.wrap_optimizer(
        torch.optim.SGD(model.parameters(), lr=0.1)
    )

    def run_update() -> None:
        optimizer.zero_grad()
        loss = model(torch.ones(2, 4)).sum()
        traceml.wrap_backward(loss).backward()
        optimizer.step()

    with (
        forward_auto_timer_patch.forward_auto_timer(model),
        backward_auto_timer_patch.backward_auto_timer(),
    ):
        run_update()
    assert begin_step_capture().timing_events == []

    with timed_region(STEP_EVENT, scope=TimeScope.STEP):
        run_update()
    names = [event.name for event in begin_step_capture().timing_events]
    assert names == [BACKWARD_EVENT, OPTIMIZER_EVENT, STEP_EVENT]


def test_nested_trace_step_inside_step_region_does_not_double_count():
    """Nesting trace_step in an outer step_time region preserves balance."""
    _configure_mode("selective")
    model = nn.Linear(4, 2)
    optimizer = traceml.wrap_optimizer(
        torch.optim.SGD(model.parameters(), lr=0.1)
    )

    assert in_active_step_region() is False
    with timed_region(STEP_EVENT, scope=TimeScope.STEP):
        assert in_active_step_region() is True
        with instrumentation.trace_step(model):
            assert in_active_step_region() is True
            optimizer.zero_grad()
            loss = model(torch.ones(2, 4)).sum()
            traceml.wrap_backward(loss).backward()
            optimizer.step()
        assert in_active_step_region() is True
    assert in_active_step_region() is False

    (batch,) = drain_step_time_batches()
    assert _count_events(batch, BACKWARD_EVENT) == 1
    assert _count_events(batch, OPTIMIZER_EVENT) == 1


def test_auto_mode_rejects_wrap_optimizer_and_rechecks_previous_wrappers(
    monkeypatch,
):
    """Auto mode rejects new wrappers and prevents double-timing old ones."""
    _configure_mode("auto")
    model = nn.Linear(4, 2)
    with pytest.raises(RuntimeError, match="wrap_optimizer"):
        traceml.wrap_optimizer(torch.optim.SGD(model.parameters(), lr=0.1))

    # Wrap in manual mode, then switch to auto mode
    _configure_mode("manual")
    optimizer = traceml.wrap_optimizer(
        torch.optim.SGD(model.parameters(), lr=0.1)
    )
    loss = model(torch.ones(2, 4)).sum()
    wrapped_loss = traceml.wrap_backward(loss)

    _configure_mode("auto")
    with instrumentation.trace_step(model):
        optimizer.zero_grad()
        wrapped_loss.backward()
        optimizer.step()

    (batch,) = drain_step_time_batches()
    assert _count_events(batch, BACKWARD_EVENT) == 1
    assert _count_events(batch, OPTIMIZER_EVENT) == 1

    # Flip kill switch: user computation still runs, 0 events emitted
    monkeypatch.setenv("TRACEML_DISABLED", "1")
    with instrumentation.trace_step(model):
        optimizer.zero_grad()
        loss2 = model(torch.ones(2, 4)).sum()
        traceml.wrap_backward(loss2).backward()
        assert model.weight.grad is not None
        before = model.weight.detach().clone()
        optimizer.step()
        assert not torch.equal(model.weight.detach(), before)
    assert drain_step_time_batches() == []
    assert in_active_step_region() is False


def test_stale_auto_optimizer_hooks_silent_in_manual_and_selective():
    """Global auto hooks left from an auto run stay silent in manual/sel."""
    _configure_mode("auto")
    model = nn.Linear(4, 2)
    auto_opt = torch.optim.SGD(model.parameters(), lr=0.1)
    with instrumentation.trace_step(model):
        auto_opt.zero_grad()
        model(torch.ones(2, 4)).sum().backward()
        auto_opt.step()
    drain_step_time_batches()

    _configure_mode("manual")
    manual_opt = traceml.wrap_optimizer(
        torch.optim.SGD(model.parameters(), lr=0.1)
    )
    with instrumentation.trace_step(model):
        manual_opt.zero_grad()
        loss = model(torch.ones(2, 4)).sum()
        traceml.wrap_backward(loss).backward()
        manual_opt.step()

    (batch_manual,) = drain_step_time_batches()
    assert _count_events(batch_manual, BACKWARD_EVENT) == 1
    assert _count_events(batch_manual, OPTIMIZER_EVENT) == 1

    # Selective mode with patch_forward=True keeps is_tracing_armed() == True;
    # stale auto optimizer hooks must still remain silenced.
    _configure_mode("selective")
    selective_opt = traceml.wrap_optimizer(
        torch.optim.SGD(model.parameters(), lr=0.1)
    )
    with instrumentation.trace_step(model):
        selective_opt.zero_grad()
        model(torch.ones(2, 4)).sum().backward()
        selective_opt.step()

    (batch_selective,) = drain_step_time_batches()
    assert _count_events(batch_selective, OPTIMIZER_EVENT) == 1


def test_directly_installed_optimizer_hooks_are_step_scoped_without_init():
    """Hooks installed without init() record inside a step, never outside."""
    initial._INIT_CONFIG = None
    _set_tracing_armed(True)
    optimizer_hooks.ensure_optimizer_timing_installed()
    model = nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    def run_update() -> None:
        optimizer.zero_grad()
        model(torch.ones(2, 4)).sum().backward()
        optimizer.step()

    for _ in range(2):
        with instrumentation.trace_step(model):
            run_update()
        run_update()

    assert begin_step_capture().timing_events == []
    batches = drain_step_time_batches()
    assert [_count_events(b, OPTIMIZER_EVENT) for b in batches] == [1, 1]


def test_step_region_depth_symmetric_across_disabled_budget_and_exceptions(
    monkeypatch,
):
    """in_active_step_region stays balanced on kill switch, budget, exc."""
    assert in_active_step_region() is False

    # Kill switch
    monkeypatch.setenv("TRACEML_DISABLED", "1")
    with timed_region(STEP_EVENT, scope=TimeScope.STEP):
        assert in_active_step_region() is False
    assert in_active_step_region() is False
    monkeypatch.delenv("TRACEML_DISABLED", raising=False)

    # Exception inside step_time region
    with pytest.raises(RuntimeError, match="step boom"):
        with timed_region(STEP_EVENT, scope=TimeScope.STEP):
            assert in_active_step_region() is True
            raise RuntimeError("step boom")
    assert in_active_step_region() is False

    # max_steps budget exhaustion
    _configure_mode("auto")
    configure_trace_recording(max_steps=1)
    model = nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    with instrumentation.trace_step(model):
        optimizer.zero_grad()
        model(torch.ones(2, 4)).sum().backward()
        optimizer.step()
    assert len(drain_step_time_batches()) == 1

    # Past max_steps: step runs normally, step region inactive, 0 batches
    with instrumentation.trace_step(model):
        assert in_active_step_region() is False
        optimizer.zero_grad()
        model(torch.ones(2, 4)).sum().backward()
        before = model.weight.detach().clone()
        optimizer.step()
        assert not torch.equal(model.weight.detach(), before)
    assert drain_step_time_batches() == []
    assert begin_step_capture().timing_events == []
    assert in_active_step_region() is False


def test_h2d_include_step_time_does_not_leak_active_step_region(monkeypatch):
    """h2d_auto_timer(include_step_time=True) leaves step region off after."""
    _configure_mode("selective")
    h2d_auto_timer_patch.patch_h2d()
    model = nn.Linear(4, 2)
    optimizer = traceml.wrap_optimizer(
        torch.optim.SGD(model.parameters(), lr=0.1)
    )
    t = torch.ones(2, 4)
    region_during_transfer = []

    def fake_to(tensor, *args, **kwargs):
        # Stands in for the real copy, so a CUDA target needs no GPU.
        region_during_transfer.append(in_active_step_region())
        return tensor

    monkeypatch.setattr(h2d_auto_timer_patch, "_ORIG_TENSOR_TO", fake_to)

    with h2d_auto_timer(include_step_time=True):
        _ = t.to("cuda:0")
    assert region_during_transfer == [True]
    assert in_active_step_region() is False

    optimizer.zero_grad()
    model(t).sum().backward()
    optimizer.step()
    names = [event.name for event in begin_step_capture().timing_events]
    assert names == [H2D_EVENT, STEP_EVENT]


def test_worker_thread_optimizer_step_is_not_attributed_to_main_step():
    """Thread-local step scoping prevents cross-thread event attribution."""
    _configure_mode("auto")
    model_main = nn.Linear(4, 2)
    opt_main = torch.optim.SGD(model_main.parameters(), lr=0.1)
    model_bg = nn.Linear(4, 2)
    opt_bg = torch.optim.SGD(model_bg.parameters(), lr=0.1)

    # Install auto optimizer hooks on step 1
    with instrumentation.trace_step(model_main):
        opt_main.zero_grad()
        model_main(torch.ones(2, 4)).sum().backward()
        opt_main.step()
    drain_step_time_batches()

    def bg_step() -> None:
        opt_bg.zero_grad()
        model_bg(torch.ones(2, 4)).sum().backward()
        opt_bg.step()

    with instrumentation.trace_step(model_main):
        worker = threading.Thread(target=bg_step)
        worker.start()
        worker.join()
        opt_main.zero_grad()
        model_main(torch.ones(2, 4)).sum().backward()
        opt_main.step()

    (batch,) = drain_step_time_batches()
    assert _count_events(batch, OPTIMIZER_EVENT) == 1


@pytest.mark.parametrize("mode", ["manual", "selective"])
def test_wrapped_calls_on_a_worker_thread_run_but_are_not_recorded(mode):
    """A step covers its own thread; wrapped calls elsewhere only run."""
    _configure_mode(mode)
    model_main = nn.Linear(4, 2)
    opt_main = traceml.wrap_optimizer(
        torch.optim.SGD(model_main.parameters(), lr=0.1)
    )
    model_bg = nn.Linear(4, 2)
    opt_bg = traceml.wrap_optimizer(
        torch.optim.SGD(model_bg.parameters(), lr=0.1)
    )
    before = model_bg.weight.detach().clone()

    def bg_step() -> None:
        loss = model_bg(torch.ones(2, 4)).sum()
        traceml.wrap_backward(loss).backward()
        opt_bg.step()

    with instrumentation.trace_step(model_main):
        worker = threading.Thread(target=bg_step)
        worker.start()
        worker.join()
        assert model_bg.weight.grad is not None
        assert not torch.equal(model_bg.weight.detach(), before)
        assert begin_step_capture().timing_events == []

        loss = model_main(torch.ones(2, 4)).sum()
        traceml.wrap_backward(loss).backward()
        opt_main.step()

    (batch,) = drain_step_time_batches()
    assert _count_events(batch, BACKWARD_EVENT) == 1
    assert _count_events(batch, OPTIMIZER_EVENT) == 1


def test_subclass_optimizer_and_exception_cleanup_in_auto_mode():
    """Subclass super().step() records once; exception clears inflight."""
    _configure_mode("auto")
    model = nn.Linear(4, 2)

    class FlakySGD(torch.optim.SGD):
        def __init__(self, params, lr):
            super().__init__(params, lr=lr)
            self.should_fail = False

        def step(self, closure=None):
            if self.should_fail:
                raise RuntimeError("boom in optimizer step")
            return super().step(closure)

    optimizer = FlakySGD(model.parameters(), lr=0.1)

    # First step installs hooks cleanly and records subclass step once
    with instrumentation.trace_step(model):
        optimizer.zero_grad()
        model(torch.ones(2, 4)).sum().backward()
        optimizer.step()
    (first_batch,) = drain_step_time_batches()
    assert _count_events(first_batch, OPTIMIZER_EVENT) == 1

    # Second step raises inside optimizer.step() so post_hook does not run
    optimizer.should_fail = True
    with pytest.raises(RuntimeError, match="boom in optimizer step"):
        with instrumentation.trace_step(model):
            optimizer.zero_grad()
            model(torch.ones(2, 4)).sum().backward()
            optimizer.step()

    # Untraced call afterward must not pop stale inflight state or record
    optimizer.should_fail = False
    optimizer.zero_grad()
    model(torch.ones(2, 4)).sum().backward()
    optimizer.step()
    assert begin_step_capture().timing_events == []

    # Subsequent traced step records exactly one optimizer event
    with instrumentation.trace_step(model):
        optimizer.zero_grad()
        model(torch.ones(2, 4)).sum().backward()
        optimizer.step()

    (batch,) = drain_step_time_batches()
    assert _count_events(batch, OPTIMIZER_EVENT) == 1


def test_nested_optimizer_auto_timer_restores_previous_state():
    """Nested optimizer_auto_timer restores state and clears on outer exit."""
    assert optimizer_hooks._enabled() is False
    with optimizer_hooks.optimizer_auto_timer(enabled=True):
        assert optimizer_hooks._enabled() is True
        optimizer_hooks._inflight()[123] = (0.0, None, None, "cpu")
        with optimizer_hooks.optimizer_auto_timer(enabled=False):
            assert optimizer_hooks._enabled() is False
        assert optimizer_hooks._enabled() is True
        assert 123 in optimizer_hooks._inflight()
    assert optimizer_hooks._enabled() is False
    assert optimizer_hooks._inflight() == {}
