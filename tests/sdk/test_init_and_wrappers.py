import copy
import importlib
import inspect
import pickle
import re
import sys
import types
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from traceml_ai.instrumentation.patches import (  # noqa: E402
    forward_auto_timer_patch as forward_patch,
)
from traceml_ai.instrumentation.patches.forward_auto_timer_patch import (  # noqa: E402
    forward_auto_timer,
)
from traceml_ai.instrumentation.step_events import TimeScope  # noqa: E402
from traceml_ai.utils.timing import timed_region  # noqa: E402


def _reload_initialization_module():
    import traceml_ai.sdk.initial as initialization

    importlib.reload(initialization)
    # These tests exercise instrumentation patch policy, not runtime startup.
    # Stub the runtime bootstrap so init() does not try to reach an aggregator.
    initialization._start_runtime_for_init = lambda **kwargs: None
    return initialization


def _reload_instrumentation_module():
    import traceml_ai.sdk.instrumentation as instrumentation

    return importlib.reload(instrumentation)


def _reload_wrappers_module():
    import traceml_ai.sdk.wrappers as wrappers

    return importlib.reload(wrappers)


def _set_wrapper_config(
    monkeypatch,
    mode="manual",
    *,
    patch_dataloader=False,
    patch_forward=False,
    patch_backward=False,
    patch_h2d=False,
    disabled=False,
):
    import traceml_ai.sdk.initial as initialization

    config = initialization.TraceMLInitConfig(
        mode=mode,
        patch_dataloader=patch_dataloader,
        patch_forward=patch_forward,
        patch_backward=patch_backward,
        patch_h2d=patch_h2d,
        disabled=disabled,
    )
    monkeypatch.setattr(initialization, "get_init_config", lambda: config)
    return config


def test_init_auto_enables_all_supported_patches(monkeypatch):
    initialization = _reload_initialization_module()

    calls = []

    import traceml_ai.instrumentation.patches.backward_auto_timer_patch as backward_patch
    import traceml_ai.instrumentation.patches.dataloader_patch as dataloader_patch
    import traceml_ai.instrumentation.patches.forward_auto_timer_patch as forward_patch

    monkeypatch.setattr(
        dataloader_patch,
        "patch_dataloader",
        lambda: calls.append("dataloader"),
    )
    monkeypatch.setattr(
        forward_patch,
        "patch_forward",
        lambda: calls.append("forward"),
    )
    monkeypatch.setattr(
        backward_patch,
        "patch_backward",
        lambda: calls.append("backward"),
    )

    cfg = initialization.init(mode="auto")

    assert cfg.mode == "auto"
    assert cfg.patch_dataloader is True
    assert cfg.patch_forward is True
    assert cfg.patch_backward is True
    assert calls == ["dataloader", "forward", "backward"]


def test_init_manual_installs_no_patches():
    initialization = _reload_initialization_module()

    cfg = initialization.init(mode="manual")

    assert cfg.mode == "manual"
    assert cfg.patch_dataloader is False
    assert cfg.patch_forward is False
    assert cfg.patch_backward is False


def test_init_selective_only_installs_requested_patches(monkeypatch):
    initialization = _reload_initialization_module()

    calls = []

    import traceml_ai.instrumentation.patches.backward_auto_timer_patch as backward_patch
    import traceml_ai.instrumentation.patches.dataloader_patch as dataloader_patch
    import traceml_ai.instrumentation.patches.forward_auto_timer_patch as forward_patch

    monkeypatch.setattr(
        dataloader_patch,
        "patch_dataloader",
        lambda: calls.append("dataloader"),
    )
    monkeypatch.setattr(
        forward_patch,
        "patch_forward",
        lambda: calls.append("forward"),
    )
    monkeypatch.setattr(
        backward_patch,
        "patch_backward",
        lambda: calls.append("backward"),
    )

    cfg = initialization.init(
        mode="selective",
        patch_dataloader=True,
        patch_forward=False,
        patch_backward=True,
    )

    assert cfg.mode == "selective"
    assert cfg.patch_dataloader is True
    assert cfg.patch_forward is False
    assert cfg.patch_backward is True
    assert calls == ["dataloader", "backward"]


@pytest.mark.parametrize(
    ("mode", "init_kwargs", "forward_is_manual"),
    [
        ("auto", {}, False),
        ("manual", {}, True),
        (
            "selective",
            {
                "patch_dataloader": True,
                "patch_forward": False,
                "patch_backward": False,
                "patch_h2d": False,
            },
            True,
        ),
    ],
)
def test_real_init_config_drives_wrapper_ownership(
    monkeypatch, mode, init_kwargs, forward_is_manual
):
    initialization = _reload_initialization_module()
    wrappers = _reload_wrappers_module()
    monkeypatch.setattr(
        initialization,
        "_apply_requested_patches",
        lambda _config: None,
    )

    config = initialization.init(mode=mode, **init_kwargs)
    model = nn.Linear(1, 1)

    assert config.mode == mode
    if forward_is_manual:
        assert wrappers.wrap_forward(model) is model
        assert model._traceml_forward_instance_wrapped is True
    else:
        with pytest.raises(RuntimeError, match="already owns"):
            wrappers.wrap_forward(model)


def test_init_auto_and_manual_reject_patch_overrides():
    initialization = _reload_initialization_module()

    with pytest.raises(ValueError, match="may only be provided"):
        initialization.init(mode="auto", patch_forward=True)

    initialization = _reload_initialization_module()

    with pytest.raises(ValueError, match="may only be provided"):
        initialization.init(mode="manual", patch_backward=True)


def test_init_selective_requires_meaningful_overrides():
    initialization = _reload_initialization_module()

    with pytest.raises(ValueError, match="requires at least one explicit"):
        initialization.init(mode="selective")

    initialization = _reload_initialization_module()

    with pytest.raises(ValueError, match="must enable at least one"):
        initialization.init(
            mode="selective",
            patch_dataloader=False,
            patch_forward=False,
            patch_backward=False,
        )


def test_init_custom_alias_maps_to_selective(monkeypatch):
    initialization = _reload_initialization_module()

    calls = []

    import traceml_ai.instrumentation.patches.forward_auto_timer_patch as forward_patch

    monkeypatch.setattr(
        forward_patch,
        "patch_forward",
        lambda: calls.append("forward"),
    )

    cfg = initialization.init(mode="custom", patch_forward=True)

    assert cfg.mode == "selective"
    assert cfg.patch_dataloader is False
    assert cfg.patch_forward is True
    assert cfg.patch_backward is False
    assert calls == ["forward"]


def test_init_is_idempotent_for_same_config_and_rejects_conflicts():
    initialization = _reload_initialization_module()

    cfg_a = initialization.init(mode="manual")
    cfg_b = initialization.init(mode="manual")

    assert cfg_a == cfg_b

    with pytest.raises(RuntimeError, match="already been initialized"):
        initialization.init(mode="auto")


def test_start_is_alias_for_init():
    initialization = _reload_initialization_module()

    cfg = initialization.start(mode="manual")

    assert cfg.mode == "manual"
    assert cfg.patch_dataloader is False
    assert cfg.patch_forward is False
    assert cfg.patch_backward is False


def test_start_forwards_missing_aggregator_policy(monkeypatch):
    initialization = _reload_initialization_module()
    captured = {}
    expected = object()

    def fake_init(**kwargs):
        captured.update(kwargs)
        return expected

    monkeypatch.setattr(initialization, "init", fake_init)

    assert (
        initialization.start(mode="manual", on_missing_aggregator="raise")
        is expected
    )
    assert captured["mode"] == "manual"
    assert captured["on_missing_aggregator"] == "raise"


def test_public_start_matches_init_and_forwards_missing_aggregator_policy(
    monkeypatch,
):
    import traceml_ai.api as api
    import traceml_ai.sdk.initial as initialization

    captured = {}
    expected = object()

    def fake_start(**kwargs):
        captured.update(kwargs)
        return expected

    monkeypatch.setattr(initialization, "start", fake_start)

    assert inspect.signature(api.start) == inspect.signature(api.init)
    assert api.start(on_missing_aggregator="raise") is expected
    assert captured["on_missing_aggregator"] == "raise"


def test_api_import_does_not_initialize_implicitly():
    initialization = _reload_initialization_module()

    import traceml_ai.api as api

    importlib.reload(api)

    assert initialization.get_init_config() is None


@contextmanager
def _noop_context_manager(*args, **kwargs):
    yield


class _NoopStepMemoryTracker:
    def __init__(self, model):
        self.model = model

    def reset(self):
        return None

    def record(self):
        return None


def _run_trace_step_once(*, mode, monkeypatch):
    initialization = _reload_initialization_module()
    instrumentation = _reload_instrumentation_module()

    initialization.init(
        mode=mode,
        patch_forward=(False if mode == "selective" else None),
        patch_backward=(False if mode == "selective" else None),
        patch_dataloader=(True if mode == "selective" else None),
    )

    calls = []

    monkeypatch.setattr(
        instrumentation,
        "timed_region",
        _noop_context_manager,
    )
    monkeypatch.setattr(
        instrumentation,
        "forward_auto_timer",
        _noop_context_manager,
    )
    monkeypatch.setattr(
        instrumentation,
        "backward_auto_timer",
        _noop_context_manager,
    )
    monkeypatch.setattr(
        instrumentation,
        "StepMemoryTracker",
        _NoopStepMemoryTracker,
    )
    monkeypatch.setattr(
        instrumentation,
        "ensure_optimizer_timing_installed",
        lambda: calls.append("optimizer"),
    )
    monkeypatch.setattr(
        instrumentation,
        "_publish_runtime_environment",
        lambda model: None,
    )

    model = nn.Linear(2, 2)
    with instrumentation.trace_step(model):
        pass

    return calls


def test_trace_step_only_auto_installs_optimizer_timing(monkeypatch):
    assert _run_trace_step_once(mode="auto", monkeypatch=monkeypatch) == [
        "optimizer"
    ]
    assert _run_trace_step_once(mode="manual", monkeypatch=monkeypatch) == []
    assert (
        _run_trace_step_once(mode="selective", monkeypatch=monkeypatch) == []
    )


def test_trace_step_publishes_runtime_environment_once(monkeypatch):
    _reload_initialization_module()
    instrumentation = _reload_instrumentation_module()
    published = []

    monkeypatch.setattr(
        instrumentation,
        "timed_region",
        _noop_context_manager,
    )
    monkeypatch.setattr(
        instrumentation,
        "forward_auto_timer",
        _noop_context_manager,
    )
    monkeypatch.setattr(
        instrumentation,
        "backward_auto_timer",
        _noop_context_manager,
    )
    monkeypatch.setattr(
        instrumentation,
        "h2d_auto_timer",
        _noop_context_manager,
    )
    monkeypatch.setattr(
        instrumentation,
        "StepMemoryTracker",
        _NoopStepMemoryTracker,
    )
    monkeypatch.setattr(
        instrumentation,
        "ensure_optimizer_timing_installed",
        lambda: None,
    )
    monkeypatch.setattr(
        instrumentation,
        "has_runtime_environment_info",
        lambda: bool(published),
    )
    monkeypatch.setattr(
        instrumentation,
        "detect_runtime_environment",
        lambda model: ("runtime-info", id(model)),
    )
    monkeypatch.setattr(
        instrumentation,
        "publish_runtime_environment_once",
        lambda info: published.append(info) or True,
    )

    model = nn.Linear(2, 2)
    with instrumentation.trace_step(model):
        pass
    with instrumentation.trace_step(model):
        pass

    assert published == [("runtime-info", id(model))]


def test_trace_step_without_init_does_not_auto_install_optimizer_timing(
    monkeypatch,
):
    _reload_initialization_module()
    instrumentation = _reload_instrumentation_module()
    calls = []

    monkeypatch.setattr(
        instrumentation,
        "timed_region",
        _noop_context_manager,
    )
    monkeypatch.setattr(
        instrumentation,
        "forward_auto_timer",
        _noop_context_manager,
    )
    monkeypatch.setattr(
        instrumentation,
        "backward_auto_timer",
        _noop_context_manager,
    )
    monkeypatch.setattr(
        instrumentation,
        "h2d_auto_timer",
        _noop_context_manager,
    )
    monkeypatch.setattr(
        instrumentation,
        "StepMemoryTracker",
        _NoopStepMemoryTracker,
    )
    monkeypatch.setattr(
        instrumentation,
        "ensure_optimizer_timing_installed",
        lambda: calls.append("optimizer"),
    )

    with instrumentation.trace_step(nn.Linear(2, 2)):
        pass

    assert calls == []


def test_trace_step_records_gpu_events_for_step_envelope(monkeypatch):
    _reload_initialization_module()
    instrumentation = _reload_instrumentation_module()
    calls = []

    @contextmanager
    def fake_timed_region(name, scope, record_gpu_events):
        calls.append((name, scope, record_gpu_events))
        yield

    monkeypatch.setattr(
        instrumentation,
        "timed_region",
        fake_timed_region,
    )
    monkeypatch.setattr(
        instrumentation,
        "forward_auto_timer",
        _noop_context_manager,
    )
    monkeypatch.setattr(
        instrumentation,
        "backward_auto_timer",
        _noop_context_manager,
    )
    monkeypatch.setattr(
        instrumentation,
        "h2d_auto_timer",
        _noop_context_manager,
    )
    monkeypatch.setattr(
        instrumentation,
        "StepMemoryTracker",
        _NoopStepMemoryTracker,
    )
    monkeypatch.setattr(
        instrumentation,
        "ensure_optimizer_timing_installed",
        lambda: None,
    )

    with instrumentation.trace_step(nn.Linear(2, 2)):
        pass

    assert calls == [("_traceml_internal:step_time", "step", True)]


def test_trace_step_discards_failure_before_publishing_next_step(monkeypatch):
    from queue import Queue

    from traceml_ai.instrumentation import step_events
    from traceml_ai.instrumentation.step_events import (
        StepCapture,
        StepMemoryEvent,
        TimeEvent,
        complete_step_capture,
    )
    from traceml_ai.runtime.state import (
        configure_trace_recording,
        get_trace_session_state,
        reset_trace_session_state,
    )
    from traceml_ai.utils.timing import record_event

    instrumentation = _reload_instrumentation_module()
    monkeypatch.delenv("TRACEML_DISABLED", raising=False)
    monkeypatch.setattr(step_events, "_STEP_TIME_QUEUE", Queue(maxsize=2048))
    monkeypatch.setattr(step_events, "_STEP_MEMORY_QUEUE", Queue(maxsize=2048))
    monkeypatch.setattr(step_events, "_ACTIVE_STEP_CAPTURE", StepCapture())
    monkeypatch.setattr(
        instrumentation, "_publish_runtime_environment", lambda model: None
    )
    monkeypatch.setattr(
        instrumentation, "_should_auto_install_optimizer_timing", lambda: False
    )
    reset_trace_session_state()
    configure_trace_recording(max_steps=None)

    # Establish a completed step that a subsequent failure must not reuse.
    with instrumentation.trace_step(nn.Linear(1, 1)):
        record_event(TimeEvent("previous_body", "cpu", 0.0, 1.0))
    (previous_batch,) = step_events.drain_step_time_batches()
    (previous_memory,) = step_events.drain_step_memory_events()
    assert previous_batch.step == previous_memory.step == 1

    failed_capture = step_events.begin_step_capture()
    record_event(TimeEvent("failed_input", "cpu", 1.0, 2.0))
    with pytest.raises(RuntimeError, match="user step failed"):
        with instrumentation.trace_step(nn.Linear(1, 1)):
            record_event(TimeEvent("failed_body", "cpu", 2.0, 3.0))
            step_events.record_step_memory_event(
                StepMemoryEvent(-1, "cpu", 3_000_000_000, None, None)
            )
            raise RuntimeError("user step failed")

    assert get_trace_session_state().step == 1
    assert step_events.drain_step_time_batches() == []
    assert step_events.drain_step_memory_events() == []
    assert not complete_step_capture(failed_capture, 99)

    with instrumentation.trace_step(nn.Linear(1, 1)):
        record_event(TimeEvent("successful_body", "cpu", 4.0, 5.0))

    assert get_trace_session_state().step == 2
    (batch,) = step_events.drain_step_time_batches()
    assert batch.step == 2
    assert "successful_body" in {event.name for event in batch.events}
    assert not {"previous_body", "failed_input", "failed_body"} & {
        event.name for event in batch.events
    }
    (memory_event,) = step_events.drain_step_memory_events()
    assert memory_event.step == 2

    configure_trace_recording()
    reset_trace_session_state()


def test_trace_step_marks_recording_draining_after_configured_step(
    monkeypatch,
):
    from traceml_ai.runtime.state import (
        TraceMLRecordingStatus,
        configure_trace_recording,
        get_trace_recording_state,
        reset_trace_session_state,
    )

    instrumentation = _reload_instrumentation_module()
    reset_trace_session_state()
    configure_trace_recording(max_steps=1)

    monkeypatch.setattr(
        instrumentation,
        "timed_region",
        _noop_context_manager,
    )
    monkeypatch.setattr(
        instrumentation,
        "forward_auto_timer",
        _noop_context_manager,
    )
    monkeypatch.setattr(
        instrumentation,
        "backward_auto_timer",
        _noop_context_manager,
    )
    monkeypatch.setattr(
        instrumentation,
        "h2d_auto_timer",
        _noop_context_manager,
    )
    monkeypatch.setattr(
        instrumentation,
        "StepMemoryTracker",
        _NoopStepMemoryTracker,
    )
    monkeypatch.setattr(
        instrumentation,
        "ensure_optimizer_timing_installed",
        lambda: None,
    )

    with instrumentation.trace_step(nn.Linear(2, 2)):
        pass

    assert (
        get_trace_recording_state().status == TraceMLRecordingStatus.DRAINING
    )

    configure_trace_recording()
    reset_trace_session_state()


def test_public_wrappers_require_init(monkeypatch):
    wrappers = _reload_wrappers_module()

    import traceml_ai.sdk.initial as initialization

    monkeypatch.setattr(initialization, "get_init_config", lambda: None)

    class Loss:
        def backward(self):
            return None

    class Optimizer:
        def step(self):
            return None

    class Batch:
        def to(self, _device):
            return self

    calls = [
        lambda: wrappers.wrap_dataloader_fetch(iter([1])),
        lambda: wrappers.wrap_forward(nn.Linear(1, 1)),
        lambda: wrappers.wrap_backward(Loss()),
        lambda: wrappers.wrap_optimizer(Optimizer()),
        lambda: wrappers.wrap_h2d(Batch()),
    ]
    for call in calls:
        with pytest.raises(RuntimeError, match=r"traceml\.init"):
            call()


@pytest.mark.parametrize(
    ("wrapper_name", "call"),
    [
        (
            "wrap_dataloader_fetch",
            lambda wrappers: wrappers.wrap_dataloader_fetch(123),
        ),
        ("wrap_forward", lambda wrappers: wrappers.wrap_forward(object())),
        ("wrap_backward", lambda wrappers: wrappers.wrap_backward(object())),
        ("wrap_optimizer", lambda wrappers: wrappers.wrap_optimizer(object())),
        ("wrap_h2d", lambda wrappers: wrappers.wrap_h2d(object())),
    ],
)
def test_invalid_wrapper_target_precedes_missing_init(
    monkeypatch, wrapper_name, call
):
    wrappers = _reload_wrappers_module()

    import traceml_ai.sdk.initial as initialization

    monkeypatch.setattr(initialization, "get_init_config", lambda: None)

    with pytest.raises(TypeError, match=wrapper_name):
        call(wrappers)


def _assert_public_wrappers_are_identity_noops(wrappers):
    class Loss:
        def backward(self):
            return None

    class Optimizer:
        def step(self):
            return None

    class Batch:
        def to(self, _device):
            return self

    loader = [1, 2, 3]
    model = nn.Linear(1, 1)
    loss = Loss()
    optimizer = Optimizer()
    batch = Batch()

    assert wrappers.wrap_dataloader_fetch(loader) is loader
    assert wrappers.wrap_forward(model) is model
    assert wrappers.wrap_backward(loss) is loss
    assert wrappers.wrap_optimizer(optimizer) is optimizer
    assert wrappers.wrap_h2d(batch) is batch
    assert not hasattr(model, "_traceml_forward_instance_wrapped")
    assert not hasattr(optimizer, "_traceml_step_instance_wrapped")


@pytest.mark.parametrize("disabled_via", ["environment", "config"])
def test_disabled_public_wrappers_are_identity_noops(
    monkeypatch, disabled_via
):
    wrappers = _reload_wrappers_module()

    import traceml_ai.sdk.initial as initialization

    if disabled_via == "environment":
        monkeypatch.setenv("TRACEML_DISABLED", "1")
        monkeypatch.setattr(initialization, "get_init_config", lambda: None)
    else:
        monkeypatch.delenv("TRACEML_DISABLED", raising=False)
        _set_wrapper_config(
            monkeypatch,
            "auto",
            patch_dataloader=True,
            patch_forward=True,
            patch_backward=True,
            patch_h2d=True,
            disabled=True,
        )

    _assert_public_wrappers_are_identity_noops(wrappers)


def test_disabled_public_wrappers_skip_target_validation(monkeypatch):
    wrappers = _reload_wrappers_module()
    monkeypatch.setenv("TRACEML_DISABLED", "1")

    invalid = object()
    assert wrappers.wrap_dataloader_fetch(invalid) is invalid
    assert wrappers.wrap_forward(invalid) is invalid
    assert wrappers.wrap_backward(invalid) is invalid
    assert wrappers.wrap_optimizer(invalid) is invalid
    assert wrappers.wrap_h2d(invalid) is invalid


def test_init_disabled_makes_public_wrappers_identity_noops(monkeypatch):
    initialization = _reload_initialization_module()
    wrappers = _reload_wrappers_module()

    config = initialization.init(disabled=True)

    assert config.disabled is True
    _assert_public_wrappers_are_identity_noops(wrappers)


def test_standard_wrappers_reject_auto_ownership(monkeypatch):
    wrappers = _reload_wrappers_module()
    _set_wrapper_config(
        monkeypatch,
        "auto",
        patch_dataloader=True,
        patch_forward=True,
        patch_backward=True,
        patch_h2d=True,
    )

    class Loss:
        def backward(self):
            raise AssertionError("ownership must be checked before execution")

    class Optimizer:
        def step(self):
            raise AssertionError("ownership must be checked before mutation")

    class Batch:
        def to(self, _device):
            raise AssertionError("ownership must be checked before transfer")

    calls = [
        ("wrap_forward", lambda: wrappers.wrap_forward(nn.Linear(1, 1))),
        ("wrap_backward", lambda: wrappers.wrap_backward(Loss())),
        ("wrap_optimizer", lambda: wrappers.wrap_optimizer(Optimizer())),
        ("wrap_h2d", lambda: wrappers.wrap_h2d(Batch())),
    ]
    for wrapper_name, call in calls:
        with pytest.raises(RuntimeError, match=wrapper_name):
            call()


def test_wrap_dataloader_fetch_allows_custom_iterator_in_auto_mode(
    monkeypatch,
):
    wrappers = _reload_wrappers_module()
    _set_wrapper_config(
        monkeypatch,
        "auto",
        patch_dataloader=True,
        patch_forward=True,
        patch_backward=True,
        patch_h2d=True,
    )
    calls = []

    @contextmanager
    def fake_timed_region(name, scope, record_gpu_events):
        calls.append((name, scope, record_gpu_events))
        yield

    monkeypatch.setattr(wrappers, "timed_region", fake_timed_region)

    wrapped = wrappers.wrap_dataloader_fetch(iter([1, 2, 3]))

    assert list(wrapped) == [1, 2, 3]
    assert calls == [
        ("_traceml_internal:dataloader_next", "step", True),
        ("_traceml_internal:dataloader_next", "step", True),
        ("_traceml_internal:dataloader_next", "step", True),
        ("_traceml_internal:dataloader_next", "step", True),
    ]


@pytest.mark.parametrize("use_iterator", [False, True])
def test_wrap_dataloader_fetch_rejects_pytorch_target_in_auto_mode(
    monkeypatch,
    use_iterator,
):
    wrappers = _reload_wrappers_module()
    _set_wrapper_config(
        monkeypatch,
        "auto",
        patch_dataloader=True,
        patch_forward=True,
        patch_backward=True,
        patch_h2d=True,
    )

    from torch.utils.data import DataLoader

    loader = DataLoader([1, 2, 3], batch_size=1)
    target = iter(loader) if use_iterator else loader

    with pytest.raises(RuntimeError, match="already owns"):
        wrappers.wrap_dataloader_fetch(target)


def test_auto_dataloader_patch_records_gpu_events(monkeypatch):
    import traceml_ai.instrumentation.patches.dataloader_patch as dataloader_patch

    calls = []

    @contextmanager
    def fake_timed_region(name, scope, record_gpu_events):
        calls.append((name, scope, record_gpu_events))
        yield

    monkeypatch.setattr(
        dataloader_patch,
        "timed_region",
        fake_timed_region,
    )
    monkeypatch.setattr(
        dataloader_patch,
        "is_tracing_armed",
        lambda: True,
    )

    from torch.utils.data import DataLoader

    loader = DataLoader([1, 2, 3], batch_size=1)

    assert len(list(dataloader_patch._traceml_dataloader_iter(loader))) == 3
    assert calls == [
        ("_traceml_internal:dataloader_next", "step", True),
        ("_traceml_internal:dataloader_next", "step", True),
        ("_traceml_internal:dataloader_next", "step", True),
        ("_traceml_internal:dataloader_next", "step", True),
    ]


def test_dataloader_patch_recognizes_only_its_own_generator():
    from torch.utils.data import DataLoader

    import traceml_ai.instrumentation.patches.dataloader_patch as dataloader_patch

    loader = DataLoader([1, 2, 3], batch_size=1)
    patched_iterator = dataloader_patch._traceml_dataloader_iter(loader)
    custom_iterator = (item for item in [1, 2, 3])

    assert dataloader_patch.is_traceml_dataloader_iterator(patched_iterator)
    assert not dataloader_patch.is_traceml_dataloader_iterator(custom_iterator)


def test_auto_dataloader_patch_passes_through_when_unarmed(monkeypatch):
    import traceml_ai.instrumentation.patches.dataloader_patch as dataloader_patch

    calls = []

    @contextmanager
    def fake_timed_region(name, scope, record_gpu_events):
        calls.append((name, scope, record_gpu_events))
        yield

    monkeypatch.setattr(
        dataloader_patch,
        "timed_region",
        fake_timed_region,
    )
    monkeypatch.setattr(
        dataloader_patch,
        "is_tracing_armed",
        lambda: False,
    )

    from torch.utils.data import DataLoader

    loader = DataLoader([1, 2, 3], batch_size=1)

    assert len(list(dataloader_patch._traceml_dataloader_iter(loader))) == 3
    assert calls == []


def test_wrap_dataloader_fetch_records_gpu_events(monkeypatch):
    wrappers = _reload_wrappers_module()
    _set_wrapper_config(monkeypatch)

    calls = []

    @contextmanager
    def fake_timed_region(name, scope, record_gpu_events):
        calls.append((name, scope, record_gpu_events))
        yield

    monkeypatch.setattr(wrappers, "timed_region", fake_timed_region)

    from torch.utils.data import DataLoader

    monkeypatch.setattr(
        DataLoader,
        "_traceml_patched",
        False,
        raising=False,
    )

    wrapped = wrappers.wrap_dataloader_fetch(iter([1, 2]))

    assert list(wrapped) == [1, 2]
    assert calls == [
        ("_traceml_internal:dataloader_next", "step", True),
        ("_traceml_internal:dataloader_next", "step", True),
        ("_traceml_internal:dataloader_next", "step", True),
    ]


def test_wrap_dataloader_fetch_skips_timing_in_inference_and_no_grad(
    monkeypatch,
):
    wrappers = _reload_wrappers_module()
    _set_wrapper_config(monkeypatch)

    calls = []

    @contextmanager
    def fake_timed_region(name, scope, record_gpu_events):
        calls.append((name, scope, record_gpu_events))
        yield

    monkeypatch.setattr(wrappers, "timed_region", fake_timed_region)

    with torch.inference_mode():
        wrapped_inf = wrappers.wrap_dataloader_fetch(iter([1, 2, 3]))
        assert list(wrapped_inf) == [1, 2, 3]
    assert calls == []

    with torch.no_grad():
        wrapped_ng = wrappers.wrap_dataloader_fetch(iter([4, 5]))
        assert list(wrapped_ng) == [4, 5]
    assert calls == []

    # Resuming training outside inference records fetches normally again.
    wrapped_train = wrappers.wrap_dataloader_fetch(iter([6]))
    assert list(wrapped_train) == [6]
    assert calls == [
        ("_traceml_internal:dataloader_next", "step", True),
        ("_traceml_internal:dataloader_next", "step", True),
    ]


def test_wrap_dataloader_fetch_respects_timing_controls(monkeypatch):
    from traceml_ai.instrumentation.patches.dataloader_patch import (
        dataloader_timing_scope,
        suppress_dataloader_timing,
    )

    wrappers = _reload_wrappers_module()
    _set_wrapper_config(monkeypatch)

    calls = []

    @contextmanager
    def fake_timed_region(name, scope, record_gpu_events):
        calls.append((name, scope, record_gpu_events))
        yield

    monkeypatch.setattr(wrappers, "timed_region", fake_timed_region)

    with suppress_dataloader_timing():
        wrapped = wrappers.wrap_dataloader_fetch(iter([1, 2]))
        assert list(wrapped) == [1, 2]
    assert calls == []

    with dataloader_timing_scope(lambda: False):
        wrapped = wrappers.wrap_dataloader_fetch(iter([3, 4]))
        assert list(wrapped) == [3, 4]
    assert calls == []

    with dataloader_timing_scope(lambda: True):
        wrapped = wrappers.wrap_dataloader_fetch(iter([5]))
        assert list(wrapped) == [5]
    assert calls == [
        ("_traceml_internal:dataloader_next", "step", True),
        ("_traceml_internal:dataloader_next", "step", True),
    ]


def test_wrap_dataloader_fetch_propagates_exceptions_during_inference(
    monkeypatch,
):
    wrappers = _reload_wrappers_module()
    _set_wrapper_config(monkeypatch)

    def failing_iter():
        yield 1
        raise RuntimeError("boom")

    with torch.inference_mode():
        wrapped = wrappers.wrap_dataloader_fetch(failing_iter())
        assert next(wrapped) == 1
        with pytest.raises(RuntimeError, match="boom"):
            next(wrapped)


def test_wrap_forward_times_model_instance(monkeypatch):
    wrappers = _reload_wrappers_module()
    _set_wrapper_config(monkeypatch)

    calls = []

    @contextmanager
    def fake_timed_region(name, scope, record_gpu_events):
        calls.append((name, scope, record_gpu_events))
        yield

    monkeypatch.setattr(wrappers, "timed_region", fake_timed_region)
    monkeypatch.setattr(
        nn.Module,
        "_traceml_forward_patched",
        False,
        raising=False,
    )

    model = nn.Linear(4, 2)
    wrapped = wrappers.wrap_forward(model)

    x = torch.randn(3, 4)
    with forward_auto_timer(model):
        _ = wrapped(x)

    assert wrapped is model
    assert calls == [("_traceml_internal:forward_time", "step", True)]


def _wrap_linear_with_recorded_timing(monkeypatch):
    wrappers = _reload_wrappers_module()
    _set_wrapper_config(monkeypatch)

    calls = []

    @contextmanager
    def fake_timed_region(name, scope, record_gpu_events):
        calls.append(name)
        yield

    monkeypatch.setattr(wrappers, "timed_region", fake_timed_region)
    monkeypatch.setattr(
        nn.Module,
        "_traceml_forward_patched",
        False,
        raising=False,
    )

    model = nn.Linear(1, 1, bias=False)
    nn.init.constant_(model.weight, 2.0)
    return wrappers.wrap_forward(model), calls


def test_wrap_forward_deepcopy_uses_copied_weights(monkeypatch):
    model, calls = _wrap_linear_with_recorded_timing(monkeypatch)

    clone = copy.deepcopy(model)
    nn.init.constant_(clone.weight, 10.0)
    x = torch.ones(1, 1)

    with forward_auto_timer(model):
        assert clone(x).item() == 10.0
        assert model(x).item() == 2.0
    assert calls == ["_traceml_internal:forward_time"] * 2


def test_wrap_forward_model_survives_pickle(monkeypatch):
    model, calls = _wrap_linear_with_recorded_timing(monkeypatch)

    restored = pickle.loads(pickle.dumps(model))
    nn.init.constant_(restored.weight, 10.0)
    x = torch.ones(1, 1)

    with forward_auto_timer(model):
        assert restored(x).item() == 10.0
        assert model(x).item() == 2.0
    assert calls == ["_traceml_internal:forward_time"] * 2


def test_restored_model_is_not_timed_without_init(monkeypatch):
    model, calls = _wrap_linear_with_recorded_timing(monkeypatch)
    restored = pickle.loads(pickle.dumps(model))

    import traceml_ai.sdk.initial as initialization

    monkeypatch.setattr(initialization, "get_init_config", lambda: None)
    with forward_auto_timer(restored):
        assert restored(torch.ones(1, 1)).item() == 2.0

    assert calls == []


def test_restored_model_is_timed_once_in_auto_mode(monkeypatch):
    model, manual_calls = _wrap_linear_with_recorded_timing(monkeypatch)
    restored = pickle.loads(pickle.dumps(model))

    auto_calls = []

    @contextmanager
    def fake_timed_region(name, scope, record_gpu_events):
        auto_calls.append(name)
        yield

    _set_wrapper_config(monkeypatch, "auto", patch_forward=True)
    monkeypatch.setattr(forward_patch, "timed_region", fake_timed_region)
    monkeypatch.setattr(forward_patch, "is_tracing_armed", lambda: True)
    monkeypatch.setattr(
        nn.Module, "__call__", forward_patch._traceml_module_call
    )
    with forward_auto_timer(restored):
        assert restored(torch.ones(1, 1)).item() == 2.0

    assert auto_calls == ["_traceml_internal:forward_time"]
    assert manual_calls == []


def test_wrapped_model_is_not_timed_outside_traced_step(monkeypatch):
    model, calls = _wrap_linear_with_recorded_timing(monkeypatch)

    assert model(torch.ones(1, 1)).item() == 2.0

    assert calls == []


def test_wrap_forward_passes_original_forward_keyword(monkeypatch):
    wrappers = _reload_wrappers_module()
    _set_wrapper_config(monkeypatch)
    monkeypatch.setattr(
        nn.Module,
        "_traceml_forward_patched",
        False,
        raising=False,
    )

    class Model(nn.Module):
        def forward(self, original_forward):
            return original_forward

    model = wrappers.wrap_forward(Model())

    assert model(original_forward=3) == 3


def test_wrap_backward_times_backward(monkeypatch):
    wrappers = _reload_wrappers_module()
    _set_wrapper_config(monkeypatch)

    calls = []

    @contextmanager
    def fake_timed_region(name, scope, record_gpu_events):
        calls.append((name, scope, record_gpu_events))
        yield

    monkeypatch.setattr(wrappers, "timed_region", fake_timed_region)
    monkeypatch.setattr(
        torch,
        "_traceml_backward_patched",
        False,
        raising=False,
    )

    class DummyLoss:
        def __init__(self):
            self.called = False

        def backward(self):
            self.called = True

    loss = DummyLoss()
    wrapped = wrappers.wrap_backward(loss)
    with timed_region("_traceml_internal:step_time", scope=TimeScope.STEP):
        wrapped.backward()

    assert loss.called is True
    assert calls == [("_traceml_internal:backward_time", "step", True)]


def test_wrap_optimizer_preserves_identity_and_times_step(monkeypatch):
    wrappers = _reload_wrappers_module()
    _set_wrapper_config(monkeypatch)

    calls = []

    @contextmanager
    def fake_timed_region(name, scope, record_gpu_events):
        calls.append((name, scope, record_gpu_events))
        yield

    monkeypatch.setattr(wrappers, "timed_region", fake_timed_region)
    monkeypatch.setattr(
        torch.optim.Optimizer,
        "_traceml_opt_hooks_installed",
        False,
        raising=False,
    )

    class DummyOptimizer:
        def __init__(self):
            self.called = False

        def step(self):
            self.called = True
            return "ok"

    optimizer = DummyOptimizer()
    wrapped = wrappers.wrap_optimizer(optimizer)
    with timed_region("_traceml_internal:step_time", scope=TimeScope.STEP):
        result = optimizer.step()

    assert wrapped is optimizer
    assert result == "ok"
    assert optimizer.called is True
    assert calls == [("_traceml_internal:optimizer_step", "step", True)]


def _allow_wrap_optimizer_and_record_timing(monkeypatch):
    wrappers = _reload_wrappers_module()
    _set_wrapper_config(monkeypatch)

    calls = []

    @contextmanager
    def fake_timed_region(name, scope, record_gpu_events):
        calls.append(name)
        yield

    monkeypatch.setattr(wrappers, "timed_region", fake_timed_region)
    monkeypatch.setattr(
        torch.optim.Optimizer,
        "_traceml_opt_hooks_installed",
        False,
        raising=False,
    )
    return wrappers, calls


@pytest.mark.parametrize("wrap_first", [True, False])
def test_wrap_optimizer_works_with_lr_scheduler(monkeypatch, wrap_first):
    wrappers, calls = _allow_wrap_optimizer_and_record_timing(monkeypatch)

    parameter = nn.Parameter(torch.zeros(1))
    parameter.grad = torch.ones(1)
    optimizer = torch.optim.SGD([parameter], lr=1.0)

    if wrap_first:
        wrappers.wrap_optimizer(optimizer)
        assert isinstance(optimizer.step, types.MethodType)
        assert callable(optimizer.step.__func__)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=1, gamma=0.5
    )
    if not wrap_first:
        wrappers.wrap_optimizer(optimizer)
        assert isinstance(optimizer.step, types.MethodType)
        assert callable(optimizer.step.__func__)

    # Outside a traced step: updates parameter and scheduler without timing.
    optimizer.step()
    scheduler.step()
    assert parameter.item() == -1.0
    assert scheduler.get_last_lr() == [0.5]
    assert calls == []

    # Inside an active step region: updates parameter, advances scheduler, and times.
    with timed_region("_traceml_internal:step_time", scope=TimeScope.STEP):
        optimizer.step()
    scheduler.step()

    assert parameter.item() == -1.5
    assert scheduler.get_last_lr() == [0.25]
    assert calls == ["_traceml_internal:optimizer_step"]


def test_wrap_optimizer_deepcopy_steps_the_copy(monkeypatch):
    wrappers, calls = _allow_wrap_optimizer_and_record_timing(monkeypatch)

    # Like Accelerate's optimizer, this copies its instance attributes.
    # torch.optim.Optimizer drops them, so a plain one can't show the bug.
    class DummyOptimizer:
        def __init__(self):
            self.steps = 0

        def step(self):
            self.steps += 1

    optimizer = wrappers.wrap_optimizer(DummyOptimizer())
    clone = copy.deepcopy(optimizer)

    # Outside a traced step: still steps the copy (never the original) with zero timing.
    clone.step()
    assert (optimizer.steps, clone.steps) == (0, 1)
    assert calls == []

    # Inside an active step region: steps the copy and records optimizer timing.
    with timed_region("_traceml_internal:step_time", scope=TimeScope.STEP):
        clone.step()

    assert (optimizer.steps, clone.steps) == (0, 2)
    assert calls == ["_traceml_internal:optimizer_step"]


def test_public_api_page_documents_every_public_symbol():
    """The Public API page and ``__all__`` must not drift (issue #334).

    public-api.md renders the api-module docstrings through mkdocstrings
    directives. Every symbol in ``traceml_ai.__all__`` needs one (plus the
    ``__version__`` prose entry), and no directive may document a symbol
    that is not public.
    """
    import traceml_ai

    page = (ROOT / "docs" / "user_guide" / "public-api.md").read_text(
        encoding="utf-8"
    )
    directives = set(
        re.findall(r"^::: traceml_ai\.api\.(\w+)", page, flags=re.MULTILINE)
    )
    documented = set(directives)
    if "`traceml.__version__`" in page:
        documented.add("__version__")

    missing = sorted(set(traceml_ai.__all__) - documented)
    unexpected = sorted(directives - set(traceml_ai.__all__))

    assert not missing, (
        "symbols in traceml_ai.__all__ without a public-api.md entry: "
        f"{missing}"
    )
    assert not unexpected, (
        "public-api.md documents symbols missing from traceml_ai.__all__: "
        f"{unexpected}"
    )
