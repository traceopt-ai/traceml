"""
Tests for H2D (host-to-device) transfer timing instrumentation.

All tests run without a GPU. The auto-patch and wrap_h2d() paths both fall back
to CPU timing when CUDA is unavailable, so the event is still submitted to the
active step capture.

Coverage
--------
- Auto-patch: torch.Tensor.to() is patched and disabled outside trace_step.
- Auto-patch: event is recorded inside trace_step only.
- Auto-patch: non-CUDA targets are NOT timed.
- Auto-patch: tensor.cuda() is NOT timed.
- wrap_h2d(): wraps any object with a .to() method and records the event.
- wrap_h2d(): raises when automatic H2D patch is already active.
- wrap_h2d(): raises for objects without .to().
- init(mode="auto"): patch_h2d is True.
- init(mode="manual"): patch_h2d is False.
- init(mode="selective", patch_h2d=True): patch_h2d is True.
- init(mode="selective", patch_h2d=False but another enabled): h2d is False.
"""

from __future__ import annotations

import importlib
import sys
from contextlib import contextmanager
from pathlib import Path
from queue import Queue
from unittest.mock import patch

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import traceml_ai.instrumentation.patches.h2d_auto_timer_patch as h2d_patch  # noqa: E402
from traceml_ai.instrumentation.h2d import is_cuda_target  # noqa: E402
from traceml_ai.instrumentation import step_events  # noqa: E402
from traceml_ai.instrumentation.step_events import StepCapture  # noqa: E402
from traceml_ai.runtime.arming import (  # noqa: E402
    _set_tracing_armed,
    is_tracing_armed,
)
from traceml_ai.sdk.instrumentation import trace_step  # noqa: E402
from traceml_ai.sdk.wrappers import wrap_h2d  # noqa: E402

_H2D_TLS = h2d_patch._H2D_TLS
_traceml_tensor_to = h2d_patch._traceml_tensor_to
h2d_auto_timer = h2d_patch.h2d_auto_timer


# _reload_initialization and _reload_h2d_patch use local imports intentionally.
# importlib.reload() requires a live reference to the already-imported module
# object.  Moving these imports to module level would capture the original
# binding and make reload() operate on a stale reference.


def _reload_initialization():
    import traceml_ai.sdk.initial as m

    importlib.reload(m)
    # These tests exercise instrumentation patch policy, not runtime startup.
    # Stub the runtime bootstrap so init() does not try to reach an aggregator.
    m._start_runtime_for_init = lambda **kwargs: None
    return m


def _reload_h2d_patch():
    import traceml_ai.instrumentation.patches.h2d_auto_timer_patch as m

    return importlib.reload(m)


@contextmanager
def _fresh_step_capture():
    """Isolate the pending capture so tests can inspect recorded events."""
    original = step_events._ACTIVE_STEP_CAPTURE
    capture = StepCapture()
    step_events._ACTIVE_STEP_CAPTURE = capture
    try:
        yield capture.timing_events
    finally:
        step_events._ACTIVE_STEP_CAPTURE = original


def _recorded_h2d_events(events: list) -> list:
    return [e for e in events if e.name == "_traceml_internal:h2d_time"]


def _fake_tensor_to(tensor, *args, **kwargs):
    return tensor


def _set_wrapper_config(monkeypatch, mode="manual", *, patch_h2d=False):
    import traceml_ai.sdk.initial as initialization

    config = initialization.TraceMLInitConfig(
        mode=mode,
        patch_dataloader=mode == "auto",
        patch_forward=mode == "auto",
        patch_backward=mode == "auto",
        patch_h2d=patch_h2d,
    )
    monkeypatch.setattr(initialization, "get_init_config", lambda: config)
    return config


@pytest.fixture(autouse=True)
def _armed_tracing():
    # The patched .to() checks the process-wide flag that init() raises once
    # its patches install cleanly. These tests call the patch directly, so arm
    # the flag here and restore it. Without this the patch passes straight
    # through and the negative assertions below would hold vacuously.
    previous = is_tracing_armed()
    _set_tracing_armed(True)
    yield
    _set_tracing_armed(previous)


# Auto-patch: CUDA target detection


class TestIsCudaTarget:
    """Unit-test is_cuda_target without needing a real GPU."""

    def _fn(self, args, kwargs):
        return is_cuda_target(args, kwargs)

    def test_string_cuda_device(self):
        assert self._fn(("cuda:0",), {}) is True

    def test_string_plain_cuda(self):
        assert self._fn(("cuda",), {}) is True

    def test_torch_device_cpu_is_false(self):
        assert self._fn((torch.device("cpu"),), {}) is False

    def test_torch_device_cuda_is_true(self):
        assert self._fn((torch.device("cuda", 0),), {}) is True

    def test_keyword_device_string(self):
        assert self._fn((), {"device": "cuda:1"}) is True

    def test_keyword_device_torch_device(self):
        assert self._fn((), {"device": torch.device("cuda", 0)}) is True

    def test_device_ordinal_is_true(self, monkeypatch):
        # torch reads a bare int as an ordinal of the CUDA device.
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        assert self._fn((0,), {}) is True
        assert self._fn((), {"device": 1}) is True

    def test_cpu_string_is_false(self):
        assert self._fn(("cpu",), {}) is False

    def test_dtype_only_is_false(self):
        # tensor.to(torch.float16) — first arg is a dtype, not a device
        assert self._fn((torch.float16,), {}) is False

    def test_no_args_is_false(self):
        assert self._fn((), {}) is False

    def test_string_containing_cuda_but_not_device_is_false(self):
        # I2 regression: "/path/to/cudacheckpoint" contains "cuda" as substring
        # but is not a valid CUDA device — must not be classified as a CUDA target.
        assert self._fn(("/path/to/cudacheckpoint",), {}) is False

    def test_invalid_device_string_is_false(self):
        # I2 regression: arbitrary strings that aren't valid device specs must
        # return False, not raise.
        assert self._fn(("not_a_device",), {}) is False


# Auto-patch: TLS enable-flag gating


class TestH2DAutoTimerPatch:
    def setup_method(self):
        torch.Tensor.to = h2d_patch._ORIG_TENSOR_TO  # type: ignore[assignment]
        torch.Tensor._traceml_h2d_patched = False  # type: ignore[attr-defined]
        # Reload so each test starts with a clean TLS state.
        self._mod = _reload_h2d_patch()
        # Reset the TLS flag directly.
        self._mod._H2D_TLS._traceml_h2d_enabled = False
        self._mod._H2D_TLS._traceml_h2d_include_step_time = False

    def test_disabled_outside_context_manager(self):
        assert self._mod._enabled() is False

    def test_enabled_inside_context_manager(self):
        with self._mod.h2d_auto_timer():
            assert self._mod._enabled() is True
        assert self._mod._enabled() is False

    def test_patched_to_skips_timing_when_disabled(self):
        """
        When the TLS flag is False, the patched .to() must call the original
        without going through timed_region.
        """
        self._mod._H2D_TLS._traceml_h2d_enabled = False

        tensor = torch.ones(4)
        recorded = []

        def fake_timed_region(name, scope, record_gpu_events):
            # Should never be reached when disabled
            recorded.append(name)

            @contextmanager
            def _ctx():
                yield

            return _ctx()

        with patch(
            "traceml_ai.instrumentation.patches.h2d_auto_timer_patch.timed_region",
            side_effect=fake_timed_region,
        ):
            self._mod._traceml_tensor_to(tensor, "cpu")

        assert recorded == [], "timed_region must NOT be called when disabled"

    def test_patched_to_skips_timing_for_cpu_target_even_when_enabled(self):
        self._mod._H2D_TLS._traceml_h2d_enabled = True

        tensor = torch.ones(4)
        recorded = []

        def fake_timed_region(name, scope, record_gpu_events):
            recorded.append(name)

            @contextmanager
            def _ctx():
                yield

            return _ctx()

        with patch(
            "traceml_ai.instrumentation.patches.h2d_auto_timer_patch.timed_region",
            side_effect=fake_timed_region,
        ):
            # CPU target -> is_cuda_target returns False -> no timing
            self._mod._traceml_tensor_to(tensor, "cpu")

        assert recorded == [], "CPU target must NOT be timed"

    def test_patched_to_records_event_when_enabled_and_cuda_target(self):
        """
        Simulate an H2D transfer: enabled=True + cuda target → timed_region
        must be entered.  We mock the original .to() so no real GPU is needed.
        """
        self._mod._H2D_TLS._traceml_h2d_enabled = True

        tensor = torch.ones(4)
        recorded = []

        @contextmanager
        def fake_timed_region(name, scope, record_gpu_events):
            recorded.append(name)
            yield

        # Patch the captured original .to() so it doesn't try to move to a real GPU.
        with patch.object(self._mod, "_ORIG_TENSOR_TO", _fake_tensor_to):
            with patch(
                "traceml_ai.instrumentation.patches.h2d_auto_timer_patch.timed_region",
                side_effect=fake_timed_region,
            ):
                self._mod._traceml_tensor_to(tensor, "cuda:0")

        assert recorded == ["_traceml_internal:h2d_time"]

    def test_include_step_time_wraps_each_h2d_transfer(self):
        """An out-of-envelope H2D contributes one matching step segment."""
        tensor = torch.ones(4)
        calls = []

        @contextmanager
        def fake_timed_region(name, scope, record_gpu_events):
            calls.append(("enter", name))
            try:
                yield
            finally:
                calls.append(("exit", name))

        with patch.object(self._mod, "_ORIG_TENSOR_TO", _fake_tensor_to):
            with patch.object(
                self._mod,
                "timed_region",
                side_effect=fake_timed_region,
            ):
                with self._mod.h2d_auto_timer(include_step_time=True):
                    self._mod._traceml_tensor_to(tensor, "cuda:0")

        assert calls == [
            ("enter", "_traceml_internal:step_time"),
            ("enter", "_traceml_internal:h2d_time"),
            ("exit", "_traceml_internal:h2d_time"),
            ("exit", "_traceml_internal:step_time"),
        ]

    def test_nested_timers_restore_the_previous_state(self):
        assert self._mod._enabled() is False
        assert self._mod._include_step_time() is False

        with self._mod.h2d_auto_timer():
            assert self._mod._enabled() is True
            assert self._mod._include_step_time() is False
            with self._mod.h2d_auto_timer(include_step_time=True):
                assert self._mod._enabled() is True
                assert self._mod._include_step_time() is True
            assert self._mod._enabled() is True
            assert self._mod._include_step_time() is False

        assert self._mod._enabled() is False
        assert self._mod._include_step_time() is False

    def test_paired_regions_close_when_transfer_raises(self):
        tensor = torch.ones(4)
        calls = []

        @contextmanager
        def fake_timed_region(name, scope, record_gpu_events):
            calls.append(("enter", name))
            try:
                yield
            finally:
                calls.append(("exit", name))

        def failing_tensor_to(*args, **kwargs):
            raise RuntimeError("transfer failed")

        with patch.object(self._mod, "_ORIG_TENSOR_TO", failing_tensor_to):
            with patch.object(
                self._mod,
                "timed_region",
                side_effect=fake_timed_region,
            ):
                with pytest.raises(RuntimeError, match="transfer failed"):
                    with self._mod.h2d_auto_timer(include_step_time=True):
                        self._mod._traceml_tensor_to(tensor, "cuda:0")

        assert calls[-2:] == [
            ("exit", "_traceml_internal:h2d_time"),
            ("exit", "_traceml_internal:step_time"),
        ]

    def test_c1_d2d_skips_timing_when_source_is_cuda(self):
        """
        C1: cuda_tensor.to('cuda:1') is a D2D transfer and must NOT be
        recorded as h2d_time regardless of the destination.
        """
        self._mod._H2D_TLS._traceml_h2d_enabled = True

        # Simulate a tensor whose .is_cuda is True without a real GPU.
        cuda_tensor = torch.ones(4)
        recorded = []

        @contextmanager
        def fake_timed_region(name, scope, record_gpu_events):
            recorded.append(name)
            yield

        with patch.object(
            type(cuda_tensor),
            "is_cuda",
            new_callable=lambda: property(lambda self: True),
        ):
            with patch.object(self._mod, "_ORIG_TENSOR_TO", _fake_tensor_to):
                with patch(
                    "traceml_ai.instrumentation.patches.h2d_auto_timer_patch.timed_region",
                    side_effect=fake_timed_region,
                ):
                    # Even though destination is CUDA, source is already CUDA -> D2D.
                    self._mod._traceml_tensor_to(cuda_tensor, "cuda:0")

        assert recorded == [], "D2D transfers must NOT be timed as h2d_time"

    def test_c2_parameter_skips_timing_to_prevent_model_to_device_overcount(
        self,
    ):
        """
        C2: nn.Parameter.to(device) must NOT be recorded as h2d_time.
        model.to(device) calls .to() once per parameter, which would inflate
        n_calls by the parameter count rather than the batch transfer count.
        """
        self._mod._H2D_TLS._traceml_h2d_enabled = True

        param = torch.nn.Parameter(torch.ones(4))
        recorded = []

        @contextmanager
        def fake_timed_region(name, scope, record_gpu_events):
            recorded.append(name)
            yield

        with patch.object(self._mod, "_ORIG_TENSOR_TO", _fake_tensor_to):
            with patch(
                "traceml_ai.instrumentation.patches.h2d_auto_timer_patch.timed_region",
                side_effect=fake_timed_region,
            ):
                self._mod._traceml_tensor_to(param, "cuda:0")

        assert recorded == [], "Parameter.to() must NOT be timed (C2 gate)"

    def test_patch_h2d_is_idempotent(self):
        """patch_h2d() must be safe to call multiple times."""
        mod = self._mod
        # Reset patched flag so we can test the install path.
        torch.Tensor._traceml_h2d_patched = False  # type: ignore[attr-defined]
        try:
            mod.patch_h2d()
            mod.patch_h2d()  # second call must be a no-op
        finally:
            # Restore original to avoid contaminating other tests.
            torch.Tensor.to = mod._ORIG_TENSOR_TO  # type: ignore[assignment]
            torch.Tensor._traceml_h2d_patched = False  # type: ignore[attr-defined]

    def test_tensor_cuda_is_not_timed(self):
        """docs/user_guide/reading-output.md says only .to() is timed."""
        mod = self._mod
        tensor = torch.ones(4)
        try:
            # Fake the moves before patch_h2d(), so a wrapper that it puts on
            # .cuda() is still in place for the call below.
            with (
                patch.object(torch.Tensor, "cuda", _fake_tensor_to),
                patch.object(mod, "_ORIG_TENSOR_TO", _fake_tensor_to),
                _fresh_step_capture() as buf,
                mod.h2d_auto_timer(),
            ):
                mod.patch_h2d()
                tensor.cuda()
                assert _recorded_h2d_events(buf) == []
                tensor.to("cuda:0")
                assert len(_recorded_h2d_events(buf)) == 1
        finally:
            torch.Tensor.to = mod._ORIG_TENSOR_TO  # type: ignore[assignment]
            torch.Tensor._traceml_h2d_patched = False  # type: ignore[attr-defined]


# Step-buffer integration: event recorded inside trace_step only


class TestH2DStepScoping:
    """
    Verify that .to() timing appears in the step capture only when inside
    trace_step, using the h2d_auto_timer context manager directly (no full
    init/patch machinery required).
    """

    def test_event_buffered_inside_h2d_auto_timer(self):
        torch.Tensor.to = h2d_patch._ORIG_TENSOR_TO  # type: ignore[assignment]
        torch.Tensor._traceml_h2d_patched = False  # type: ignore[attr-defined]
        tensor = torch.ones(4)

        with _fresh_step_capture() as buf:
            with h2d_auto_timer():
                # Patch the captured original .to() so it returns
                # the same tensor without needing a GPU.
                with patch(
                    "traceml_ai.instrumentation.patches.h2d_auto_timer_patch._ORIG_TENSOR_TO",
                    _fake_tensor_to,
                ):
                    _traceml_tensor_to(tensor, "cuda:0")

            events = _recorded_h2d_events(buf)

        assert len(events) == 1
        assert events[0].name == "_traceml_internal:h2d_time"

    def test_no_event_buffered_outside_h2d_auto_timer(self):
        torch.Tensor.to = h2d_patch._ORIG_TENSOR_TO  # type: ignore[assignment]
        torch.Tensor._traceml_h2d_patched = False  # type: ignore[attr-defined]
        _H2D_TLS._traceml_h2d_enabled = False
        tensor = torch.ones(4)

        with _fresh_step_capture() as buf:
            with patch(
                "traceml_ai.instrumentation.patches.h2d_auto_timer_patch._ORIG_TENSOR_TO",
                _fake_tensor_to,
            ):
                _traceml_tensor_to(tensor, "cuda:0")

            events = _recorded_h2d_events(buf)

        assert events == []

    def test_paired_step_segment_uses_the_same_pending_capture(self):
        tensor = torch.ones(4)

        with _fresh_step_capture() as buf:
            with h2d_auto_timer(include_step_time=True):
                with patch(
                    "traceml_ai.instrumentation.patches.h2d_auto_timer_patch._ORIG_TENSOR_TO",
                    _fake_tensor_to,
                ):
                    _traceml_tensor_to(tensor, "cuda:0")

            assert [event.name for event in buf] == [
                "_traceml_internal:h2d_time",
                "_traceml_internal:step_time",
            ]


# wrap_h2d()


class TestWrapH2D:
    def setup_method(self):
        # Ensure no auto H2D patch is installed for manual-wrapper tests.
        torch.Tensor.to = h2d_patch._ORIG_TENSOR_TO  # type: ignore[assignment]
        torch.Tensor._traceml_h2d_patched = False  # type: ignore[attr-defined]

    def teardown_method(self):
        torch.Tensor.to = h2d_patch._ORIG_TENSOR_TO  # type: ignore[assignment]
        torch.Tensor._traceml_h2d_patched = False  # type: ignore[attr-defined]

    def test_wrap_h2d_returns_proxy(self, monkeypatch):
        _set_wrapper_config(monkeypatch)
        tensor = torch.ones(4)
        wrapped = wrap_h2d(tensor)
        assert hasattr(wrapped, "to")

    @pytest.mark.parametrize("mode", ["manual", "selective"])
    def test_wrap_h2d_times_only_transfers_in_scope(self, monkeypatch, mode):
        _set_wrapper_config(monkeypatch, mode=mode)
        tensor = torch.ones(4)
        wrapped = wrap_h2d(tensor)

        with _fresh_step_capture() as buf:
            with patch.object(torch.Tensor, "to", return_value=tensor) as move:
                for _ in range(10):
                    assert wrapped.to("cuda:0", non_blocking=True) is tensor
                move.assert_called_with("cuda:0", non_blocking=True)
                assert not buf

                with h2d_auto_timer():
                    wrapped.to("cuda:0")
                wrapped.to("cuda:0")

            assert len(_recorded_h2d_events(buf)) == 1

    def test_wrap_h2d_rechecks_ownership_at_transfer(self, monkeypatch):
        _set_wrapper_config(monkeypatch)
        tensor = torch.ones(4)
        wrapped = wrap_h2d(tensor)
        _set_wrapper_config(monkeypatch, mode="auto", patch_h2d=True)

        with _fresh_step_capture() as buf, h2d_auto_timer():
            with patch.object(torch.Tensor, "to", return_value=tensor):
                assert wrapped.to("cuda:0") is tensor
            assert not buf

    def test_wrap_h2d_between_steps_does_not_reach_next_step(
        self, monkeypatch
    ):
        # Goes through trace_step, which opens the scope the wrapper needs.
        _set_wrapper_config(monkeypatch)
        monkeypatch.setattr(step_events, "_STEP_TIME_QUEUE", Queue())
        monkeypatch.setattr(step_events, "_STEP_MEMORY_QUEUE", Queue())
        tensor = torch.ones(4)
        model = torch.nn.Linear(1, 1)

        with _fresh_step_capture():
            with patch.object(torch.Tensor, "to", return_value=tensor):
                for _ in range(3):
                    with trace_step(model):
                        wrap_h2d(tensor).to("cuda:0")
                    for _ in range(5):
                        wrap_h2d(tensor).to("cuda:0")

        batches = step_events.drain_step_time_batches()
        counts = [len(_recorded_h2d_events(b.events)) for b in batches]
        assert counts == [1, 1, 1]

    def test_wrap_h2d_forwards_attributes(self, monkeypatch):
        _set_wrapper_config(monkeypatch)
        tensor = torch.ones(4, 4)
        wrapped = wrap_h2d(tensor)
        assert wrapped.shape == tensor.shape
        assert wrapped.dtype == tensor.dtype

    def test_wrap_h2d_raises_for_object_without_to(self, monkeypatch):
        _set_wrapper_config(monkeypatch)
        with pytest.raises(TypeError, match="callable .to\\(\\) method"):
            wrap_h2d(object())

    def test_wrap_h2d_rejects_automatic_ownership(self, monkeypatch):
        _set_wrapper_config(monkeypatch, "auto", patch_h2d=True)
        tensor = torch.ones(4)

        with pytest.raises(RuntimeError, match="already owns"):
            wrap_h2d(tensor)

    def test_wrap_h2d_accepts_custom_batch_object(self, monkeypatch):
        """wrap_h2d() works on any object with a .to() method, not only tensors."""
        _set_wrapper_config(monkeypatch)

        class FakeBatch:
            def to(self, device):
                return self

        batch = FakeBatch()
        wrapped = wrap_h2d(batch)

        with _fresh_step_capture() as buf, h2d_auto_timer():
            wrapped.to("cuda:0")
            events = _recorded_h2d_events(buf)

        assert len(events) == 1

    def test_wrap_h2d_dict_batch_dunder_forwarding(self, monkeypatch):
        """I1: Python bypasses __getattr__ for special methods, so _WrappedH2D
        must define __getitem__, __len__, __iter__, __contains__ explicitly.
        A dict-like batch must be fully usable through the wrapper."""
        _set_wrapper_config(monkeypatch)

        class DictBatch:
            def __init__(self, data):
                self._data = data

            def to(self, device):
                return self

            def __getitem__(self, key):
                return self._data[key]

            def __len__(self):
                return len(self._data)

            def __iter__(self):
                return iter(self._data)

            def __contains__(self, item):
                return item in self._data

        batch = DictBatch({"x": 1, "y": 2})
        wrapped = wrap_h2d(batch)

        # All four special methods must work without TypeError.
        assert wrapped["x"] == 1
        assert len(wrapped) == 2
        assert "x" in wrapped
        assert set(wrapped) == {"x", "y"}


# init() config correctness


class TestInitConfigH2D:
    def test_auto_mode_enables_h2d(self, monkeypatch):
        initialization = _reload_initialization()
        monkeypatch.setattr(
            initialization, "_apply_requested_patches", lambda cfg: None
        )
        cfg = initialization.init(mode="auto")
        assert cfg.patch_h2d is True

    def test_manual_mode_disables_h2d(self, monkeypatch):
        initialization = _reload_initialization()
        monkeypatch.setattr(
            initialization, "_apply_requested_patches", lambda cfg: None
        )
        cfg = initialization.init(mode="manual")
        assert cfg.patch_h2d is False

    def test_selective_mode_with_h2d_true(self, monkeypatch):
        initialization = _reload_initialization()
        monkeypatch.setattr(
            initialization, "_apply_requested_patches", lambda cfg: None
        )

        cfg = initialization.init(mode="selective", patch_h2d=True)
        assert cfg.patch_h2d is True

    def test_selective_mode_with_h2d_false_other_patch_enabled(
        self, monkeypatch
    ):
        initialization = _reload_initialization()
        monkeypatch.setattr(
            initialization, "_apply_requested_patches", lambda cfg: None
        )

        cfg = initialization.init(
            mode="selective", patch_forward=True, patch_h2d=False
        )
        assert cfg.patch_h2d is False
        assert cfg.patch_forward is True

    def test_selective_mode_h2d_only(self, monkeypatch):
        initialization = _reload_initialization()
        monkeypatch.setattr(
            initialization, "_apply_requested_patches", lambda cfg: None
        )

        cfg = initialization.init(mode="selective", patch_h2d=True)
        assert cfg.mode == "selective"
        assert cfg.patch_h2d is True
        assert cfg.patch_forward is False
        assert cfg.patch_backward is False
        assert cfg.patch_dataloader is False

    def test_auto_mode_rejects_patch_h2d_override(self):
        initialization = _reload_initialization()

        with pytest.raises(ValueError, match="may only be provided"):
            initialization.init(mode="auto", patch_h2d=True)

    def test_manual_mode_rejects_patch_h2d_override(self):
        initialization = _reload_initialization()

        with pytest.raises(ValueError, match="may only be provided"):
            initialization.init(mode="manual", patch_h2d=False)
