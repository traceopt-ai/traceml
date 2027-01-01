"""Tests for runtime startup driven by `traceml.init(...)` (issue #84)."""

import importlib
import os
import sys
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


class _FakeHandle:
    """Minimal RuntimeHandle stand-in that records stop() calls."""

    def __init__(self) -> None:
        self.stops = 0

    def stop(self) -> None:
        self.stops += 1


@pytest.fixture
def initialization():
    """Reload sdk.initial and reset process-global runtime state per test.

    ``init(disabled=...)`` writes ``TRACEML_DISABLED`` straight to os.environ,
    so this fixture snapshots and restores it to avoid leaking into other
    tests (monkeypatch.delenv does not register a restore for an absent var).
    """
    import traceml_ai.runtime.lifecycle as lifecycle

    original_disabled = os.environ.get("TRACEML_DISABLED")
    os.environ.pop("TRACEML_DISABLED", None)
    lifecycle._ACTIVE_RUNTIME_HANDLE = None
    module = importlib.reload(
        importlib.import_module("traceml_ai.sdk.initial")
    )
    try:
        yield module
    finally:
        lifecycle._ACTIVE_RUNTIME_HANDLE = None
        if original_disabled is None:
            os.environ.pop("TRACEML_DISABLED", None)
        else:
            os.environ["TRACEML_DISABLED"] = original_disabled


def test_init_disabled_is_noop(initialization, monkeypatch):
    monkeypatch.delenv("TRACEML_DISABLED", raising=False)

    started = []
    patched = []
    monkeypatch.setattr(
        initialization,
        "_start_runtime_for_init",
        lambda **kwargs: started.append(kwargs),
    )
    monkeypatch.setattr(
        initialization,
        "_apply_requested_patches",
        lambda cfg: patched.append(cfg),
    )

    cfg = initialization.init(disabled=True)

    assert cfg.disabled is True
    assert started == []  # runtime never started
    assert patched == []  # no instrumentation patches installed
    assert os.environ["TRACEML_DISABLED"] == "1"


def test_init_disabled_via_env(initialization, monkeypatch):
    import traceml_ai.runtime.lifecycle as lifecycle

    monkeypatch.setenv("TRACEML_DISABLED", "1")
    started = []
    monkeypatch.setattr(lifecycle, "get_active_runtime_handle", lambda: None)
    monkeypatch.setattr(
        lifecycle, "start_runtime", lambda *a, **k: started.append(1)
    )

    cfg = initialization.init()  # mode defaults to 'auto'; disabled env wins

    assert cfg.disabled is True
    assert started == []


def test_init_disabled_via_env_true(initialization, monkeypatch):
    import traceml_ai.runtime.lifecycle as lifecycle

    monkeypatch.setenv("TRACEML_DISABLED", "true")
    started = []
    monkeypatch.setattr(lifecycle, "get_active_runtime_handle", lambda: None)
    monkeypatch.setattr(
        lifecycle, "start_runtime", lambda *a, **k: started.append(1)
    )

    cfg = initialization.init()

    assert cfg.disabled is True
    assert started == []


def test_direct_runtime_settings_default_to_summary(
    initialization, monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TRACEML_UI_MODE", raising=False)
    monkeypatch.delenv("TRACEML_MODE", raising=False)

    settings = initialization._resolve_runtime_settings(
        ui_mode=None,
        interval=None,
        logs_dir=None,
        enable_logging=None,
        session_id="direct-default",
        aggregator_host=None,
        aggregator_port=None,
    )

    assert settings.mode == "summary"


@pytest.mark.parametrize("interval", [0.0, -1.0, float("nan"), float("inf")])
def test_direct_runtime_settings_reject_invalid_interval(
    initialization, monkeypatch, tmp_path, interval
):
    # init(interval=...) must reject what TRACEML_INTERVAL and traceml.yaml
    # already reject; a zero interval spins the sampler and inf overflows.
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TRACEML_INTERVAL", raising=False)

    with pytest.raises(ValueError, match="interval"):
        initialization._resolve_runtime_settings(
            ui_mode=None,
            interval=interval,
            logs_dir=None,
            enable_logging=None,
            session_id="direct-interval",
            aggregator_host=None,
            aggregator_port=None,
        )


def test_direct_runtime_settings_keep_a_valid_interval(
    initialization, monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TRACEML_INTERVAL", raising=False)

    settings = initialization._resolve_runtime_settings(
        ui_mode=None,
        interval=0.5,
        logs_dir=None,
        enable_logging=None,
        session_id="direct-interval",
        aggregator_host=None,
        aggregator_port=None,
    )

    assert settings.sampler_interval_sec == 0.5


def test_direct_runtime_settings_ignore_guard_semantics(
    initialization, monkeypatch, tmp_path
):
    for name in ("TRACEML_UI_MODE", "TRACEML_MODE", "TRACEML_LOGS_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "traceml.yaml").write_text(
        "mode: cli\n"
        "logs_dir: ./my_logs\n"
        "guard:\n"
        "  workload:\n"
        "    name: first\n"
        "    name: second\n",
        encoding="utf-8",
    )

    settings = _resolve_direct_settings(initialization)

    assert settings.mode == "cli"
    assert settings.logs_dir == "./my_logs"


def test_disabled_env_dynamically_silences_low_level_utilities(monkeypatch):
    import torch.nn as nn

    from traceml_ai.instrumentation.step_events import (
        TimeEvent,
        TimeScope,
        abort_step_capture,
        begin_step_capture,
        complete_step_capture,
        drain_step_memory_events,
        drain_step_time_batches,
    )
    from traceml_ai.utils.step_memory import StepMemoryTracker
    from traceml_ai.utils.timing import record_event, timed_region

    drain_step_time_batches()
    drain_step_memory_events()
    abort_step_capture(begin_step_capture())
    capture = begin_step_capture()

    # Measurements collected before a dynamic shutdown must not be published.
    record_event(
        TimeEvent(
            name="pending_before_disable",
            device="cpu",
            cpu_start=0.0,
            cpu_end=1.0,
            scope=TimeScope.STEP,
        )
    )
    model = nn.Linear(1, 1)
    tracker = StepMemoryTracker(model)
    tracker.reset()
    tracker.record()

    monkeypatch.setenv("TRACEML_DISABLED", "1")

    record_event(
        TimeEvent(
            name="disabled_step",
            device="cpu",
            cpu_start=0.0,
            cpu_end=1.0,
            scope=TimeScope.STEP,
        )
    )

    tracker.reset()
    tracker.record()

    with timed_region("disabled_region"):
        pass
    assert complete_step_capture(capture, 1)

    assert drain_step_time_batches() == []
    assert drain_step_memory_events() == []


def _probe(status, ack=None):
    """Stand in for ``lifecycle.probe_aggregator`` with a fixed answer."""

    def probe(*args, **kwargs):
        from traceml_ai.runtime import lifecycle

        return lifecycle.AggregatorProbe(status, ack)

    return probe


_admitted = _probe("admitted")
_unreachable = _probe("unreachable")


def test_init_starts_runtime_when_aggregator_reachable(
    initialization, monkeypatch
):
    import traceml_ai.runtime.lifecycle as lifecycle

    monkeypatch.delenv("TRACEML_DISABLED", raising=False)
    monkeypatch.delenv("TRACEML_AGGREGATOR_HOST", raising=False)
    monkeypatch.delenv("TRACEML_AGGREGATOR_PORT", raising=False)

    waited = {}

    def fake_probe(host, port, hello, **kwargs):
        waited["host"] = host
        waited["port"] = port
        return lifecycle.AggregatorProbe(lifecycle.PROBE_ADMITTED)

    captured = {}
    fake_handle = _FakeHandle()

    def fake_start(settings, **kwargs):
        captured["settings"] = settings
        return fake_handle

    monkeypatch.setattr(lifecycle, "get_active_runtime_handle", lambda: None)
    monkeypatch.setattr(lifecycle, "probe_aggregator", fake_probe)
    monkeypatch.setattr(lifecycle, "start_runtime", fake_start)

    cfg = initialization.init(
        mode="manual",
        aggregator_host="10.0.0.5",
        aggregator_port=40000,
    )

    assert cfg.disabled is False
    assert waited == {"host": "10.0.0.5", "port": 40000}
    assert captured["settings"].aggregator.connect_host == "10.0.0.5"
    assert captured["settings"].aggregator.port == 40000
    assert initialization._RUNTIME_HANDLE is fake_handle


def test_patch_install_failure_warns_noops_and_stops_runtime(
    initialization, monkeypatch, capsys
):
    import traceml_ai.instrumentation.patches.forward_auto_timer_patch as forward_patch
    import traceml_ai.runtime.lifecycle as lifecycle

    monkeypatch.delenv("TRACEML_DISABLED", raising=False)
    monkeypatch.delenv("TRACEML_ON_MISSING_AGGREGATOR", raising=False)
    fake_handle = _FakeHandle()

    monkeypatch.setattr(lifecycle, "get_active_runtime_handle", lambda: None)
    monkeypatch.setattr(lifecycle, "probe_aggregator", _admitted)
    monkeypatch.setattr(
        lifecycle, "start_runtime", lambda *a, **k: fake_handle
    )
    monkeypatch.setattr(
        forward_patch,
        "patch_forward",
        lambda: (_ for _ in ()).throw(RuntimeError("patch boom")),
    )

    cfg = initialization.init(
        mode="selective",
        patch_forward=True,
        aggregator_host="127.0.0.1",
        aggregator_port=40000,
    )

    assert cfg.disabled is True
    assert cfg.patch_forward is False
    assert fake_handle.stops == 1
    assert initialization.get_init_config() is cfg
    assert initialization.is_tracing_armed() is False
    assert os.environ["TRACEML_DISABLED"] == "1"
    captured = capsys.readouterr()
    assert "[TraceML]" in captured.err
    assert "patch boom" in captured.err


def test_patch_install_failure_strict_raises_and_cleans_up(
    initialization, monkeypatch
):
    import traceml_ai.instrumentation.patches.forward_auto_timer_patch as forward_patch
    import traceml_ai.runtime.lifecycle as lifecycle

    monkeypatch.delenv("TRACEML_DISABLED", raising=False)
    fake_handle = _FakeHandle()

    monkeypatch.setattr(lifecycle, "get_active_runtime_handle", lambda: None)
    monkeypatch.setattr(lifecycle, "probe_aggregator", _admitted)
    monkeypatch.setattr(
        lifecycle, "start_runtime", lambda *a, **k: fake_handle
    )
    monkeypatch.setattr(
        forward_patch,
        "patch_forward",
        lambda: (_ for _ in ()).throw(RuntimeError("patch boom")),
    )

    with pytest.raises(RuntimeError, match="patch boom"):
        initialization.init(
            mode="selective",
            patch_forward=True,
            aggregator_host="127.0.0.1",
            aggregator_port=40000,
            on_missing_aggregator="raise",
        )

    assert fake_handle.stops == 1
    assert initialization.get_init_config() is None
    assert initialization.is_tracing_armed() is False


def test_init_warns_and_noops_when_aggregator_unreachable(
    initialization, monkeypatch, capsys
):
    import traceml_ai.runtime.lifecycle as lifecycle

    monkeypatch.delenv("TRACEML_DISABLED", raising=False)
    monkeypatch.delenv("TRACEML_ON_MISSING_AGGREGATOR", raising=False)
    started = []
    monkeypatch.setattr(lifecycle, "get_active_runtime_handle", lambda: None)
    monkeypatch.setattr(lifecycle, "probe_aggregator", _unreachable)
    monkeypatch.setattr(
        lifecycle, "start_runtime", lambda *a, **k: started.append(1)
    )

    # Default is fail-open: a library call inside user code must never crash
    # the training process for a transport reason. Detach to a no-op + warn.
    cfg = initialization.init(mode="manual", connect_timeout_sec=1.0)

    assert cfg.disabled is True
    assert started == []  # never started after a failed preflight
    warning = capsys.readouterr().err
    assert "[TraceML]" in warning  # detached loudly
    assert "traceml run <script>" in warning
    assert initialization.get_init_config() is cfg  # no-op config stored

    from traceml_ai.sdk.wrappers import wrap_h2d

    invalid_target = object()
    assert wrap_h2d(invalid_target) is invalid_target
    assert capsys.readouterr().err == ""  # wrapper remains a silent no-op


def test_init_raises_when_aggregator_unreachable_and_strict(
    initialization, monkeypatch
):
    import traceml_ai.runtime.lifecycle as lifecycle

    monkeypatch.delenv("TRACEML_DISABLED", raising=False)
    monkeypatch.delenv("TRACEML_ON_MISSING_AGGREGATOR", raising=False)
    started = []
    monkeypatch.setattr(lifecycle, "get_active_runtime_handle", lambda: None)
    monkeypatch.setattr(lifecycle, "probe_aggregator", _unreachable)
    monkeypatch.setattr(
        lifecycle, "start_runtime", lambda *a, **k: started.append(1)
    )

    with pytest.raises(
        RuntimeError, match="could not reach the aggregator"
    ) as exc_info:
        initialization.init(
            mode="manual",
            connect_timeout_sec=1.0,
            on_missing_aggregator="raise",
        )

    assert "traceml run <script>" in str(exc_info.value)
    assert started == []  # never started after a failed preflight
    assert initialization.get_init_config() is None  # config not stored


@pytest.mark.parametrize(
    ("env_value", "explicit_value", "expected"),
    [
        (None, None, "warn"),
        ("raise", None, "raise"),
        ("raise", "warn", "warn"),
        ("warn", "raise", "raise"),
    ],
)
def test_missing_aggregator_policy_precedence(
    monkeypatch, env_value, explicit_value, expected
):
    from traceml_ai.runtime.settings import resolve_on_missing_aggregator

    monkeypatch.delenv("TRACEML_ON_MISSING_AGGREGATOR", raising=False)
    if env_value is not None:
        monkeypatch.setenv("TRACEML_ON_MISSING_AGGREGATOR", env_value)

    assert (
        resolve_on_missing_aggregator(explicit_value, default="warn")
        == expected
    )


def test_init_skips_runtime_when_already_active(initialization, monkeypatch):
    import traceml_ai.runtime.lifecycle as lifecycle

    monkeypatch.delenv("TRACEML_DISABLED", raising=False)
    monkeypatch.setattr(
        lifecycle, "get_active_runtime_handle", lambda: object()
    )

    waited = []
    started = []
    monkeypatch.setattr(
        lifecycle,
        "probe_aggregator",
        lambda *a, **k: waited.append(1) or _admitted(),
    )
    monkeypatch.setattr(
        lifecycle, "start_runtime", lambda *a, **k: started.append(1)
    )

    cfg = initialization.init(mode="manual")

    assert cfg.disabled is False
    assert waited == []  # no preflight when a runtime already runs here
    assert started == []  # no second runtime started
    assert initialization._RUNTIME_HANDLE is None


def test_stop_runtime_for_init_is_idempotent(initialization):
    handle = _FakeHandle()
    initialization._RUNTIME_HANDLE = handle

    initialization._stop_runtime_for_init()
    initialization._stop_runtime_for_init()

    assert handle.stops == 1
    assert initialization._RUNTIME_HANDLE is None


def _resolve_direct_settings(initialization, session_id=None):
    return initialization._resolve_runtime_settings(
        ui_mode=None,
        interval=None,
        logs_dir=None,
        enable_logging=None,
        session_id=session_id,
        aggregator_host=None,
        aggregator_port=None,
    )


_RUN_STAMP_ENV = (
    "TRACEML_SESSION_ID",
    "TRACEML_SESSION_SOURCE",
    "TRACEML_RUN_NONCE",
)


@pytest.mark.parametrize(
    ("arg", "env", "env_source", "source"),
    [
        (None, None, None, "generated"),
        ("mine", None, None, "explicit"),
        # A launcher or a user export sets the id without a source.
        (None, "e", None, "explicit"),
        (None, "e", "explicit", "explicit"),
        (None, "e", "generated", "generated"),
        ("mine", "e", "generated", "explicit"),
    ],
)
def test_direct_runtime_settings_record_session_source(
    initialization, monkeypatch, tmp_path, arg, env, env_source, source
):
    monkeypatch.chdir(tmp_path)
    for var, value in (
        ("TRACEML_SESSION_ID", env),
        ("TRACEML_SESSION_SOURCE", env_source),
    ):
        if value is None:
            monkeypatch.delenv(var, raising=False)
        else:
            monkeypatch.setenv(var, value)

    settings = _resolve_direct_settings(initialization, session_id=arg)

    assert settings.session_source == source
    assert settings.session_id


def test_generated_session_id_stays_generated_in_a_child_process(
    initialization, monkeypatch, tmp_path
):
    """start_runtime mirrors the id into env; a child must not call it
    explicit, or `traceml serve --run-name X` would drop the child."""
    import traceml_ai.runtime.lifecycle as lifecycle

    class _Runtime:
        def __init__(self, settings=None):
            pass

        def start(self):
            return None

        def stop(self):
            return None

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(lifecycle, "TraceMLRuntime", _Runtime)
    with mock.patch.dict(os.environ):
        for var in _RUN_STAMP_ENV:
            os.environ.pop(var, None)
        parent = _resolve_direct_settings(initialization)
        lifecycle.start_runtime(parent, fail_open=False)
        child = _resolve_direct_settings(initialization)

    assert parent.session_source == "generated"
    assert child.session_id == parent.session_id
    assert child.session_source == "generated"


@pytest.mark.parametrize(("env", "nonce"), [(None, ""), ("n1", "n1")])
def test_direct_runtime_settings_read_the_run_nonce(
    initialization, monkeypatch, tmp_path, env, nonce
):
    """A rank started under `traceml run` stamps the launcher's nonce."""
    monkeypatch.chdir(tmp_path)
    if env is None:
        monkeypatch.delenv("TRACEML_RUN_NONCE", raising=False)
    else:
        monkeypatch.setenv("TRACEML_RUN_NONCE", env)

    settings = _resolve_direct_settings(initialization)

    assert settings.run_nonce == nonce


# The preflight hello (#211): what init() does with each answer.


def test_init_raises_when_the_listener_is_not_traceml_and_strict(
    initialization, monkeypatch
):
    import traceml_ai.runtime.lifecycle as lifecycle

    monkeypatch.delenv("TRACEML_DISABLED", raising=False)
    started = []
    monkeypatch.setattr(lifecycle, "get_active_runtime_handle", lambda: None)
    monkeypatch.setattr(
        lifecycle, "probe_aggregator", _probe(lifecycle.PROBE_NOT_TRACEML)
    )
    monkeypatch.setattr(
        lifecycle, "start_runtime", lambda *a, **k: started.append(1)
    )

    with pytest.raises(RuntimeError, match="did not answer as a TraceML"):
        initialization.init(
            mode="manual", session_id="run-b", on_missing_aggregator="raise"
        )

    assert started == []
    assert initialization.get_init_config() is None


@pytest.mark.parametrize("policy", ["warn", "raise"])
def test_init_warns_and_traces_when_the_listener_never_answers(
    initialization, monkeypatch, capsys, policy
):
    """An older aggregator does not answer, and mixed versions stay usable.

    So no answer is never fatal, even under on_missing_aggregator='raise'.
    """
    import traceml_ai.runtime.lifecycle as lifecycle

    monkeypatch.delenv("TRACEML_DISABLED", raising=False)
    fake_handle = _FakeHandle()
    monkeypatch.setattr(lifecycle, "get_active_runtime_handle", lambda: None)
    monkeypatch.setattr(
        lifecycle, "probe_aggregator", _probe(lifecycle.PROBE_NO_REPLY)
    )
    monkeypatch.setattr(
        lifecycle, "start_runtime", lambda *a, **k: fake_handle
    )

    cfg = initialization.init(mode="manual", on_missing_aggregator=policy)

    assert cfg.disabled is False
    assert initialization._RUNTIME_HANDLE is fake_handle
    err = capsys.readouterr().err
    assert err.count("[TraceML]") == 1
    assert "older TraceML" in err


@pytest.mark.parametrize(
    ("served", "message"),
    [
        ({"session_id": "run-a"}, "serves session 'run-a'"),
        (
            {"session_id": "run-b", "run_nonce": "theirs"},
            "another launch of run 'run-b'",
        ),
    ],
    ids=["session", "nonce"],
)
def test_init_detaches_from_a_real_aggregator_for_another_run(
    initialization, monkeypatch, capsys, tmp_path, served, message
):
    import threading

    import traceml_ai.runtime.lifecycle as lifecycle
    from traceml_ai.aggregator.trace_aggregator import TraceMLAggregator
    from traceml_ai.runtime.settings import (
        AggregatorTransportSettings,
        TraceMLSettings,
    )

    monkeypatch.delenv("TRACEML_DISABLED", raising=False)
    monkeypatch.delenv("TRACEML_ON_MISSING_AGGREGATOR", raising=False)
    monkeypatch.delenv("TRACEML_SESSION_ID", raising=False)
    monkeypatch.setenv("TRACEML_RUN_NONCE", "mine")
    started = []
    monkeypatch.setattr(lifecycle, "get_active_runtime_handle", lambda: None)
    monkeypatch.setattr(
        lifecycle, "start_runtime", lambda *a, **k: started.append(1)
    )
    aggregator = TraceMLAggregator(
        logger=mock.Mock(),
        stop_event=threading.Event(),
        settings=TraceMLSettings(
            mode="summary",
            logs_dir=str(tmp_path),
            db_path=str(tmp_path / "telemetry"),
            enforce_session_id=True,
            admit_generated_session_id=True,
            aggregator=AggregatorTransportSettings(port=0),
            **served,
        ),
    )
    aggregator._tcp_server.start()
    try:
        cfg = initialization.init(
            mode="manual",
            session_id="run-b",
            aggregator_port=aggregator._tcp_server.port,
            connect_timeout_sec=2.0,
        )
    finally:
        aggregator._tcp_server.stop()

    assert cfg.disabled is True
    assert started == []
    assert message in capsys.readouterr().err
