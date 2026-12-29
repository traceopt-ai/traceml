"""A fast rank must not lose steps to the bounded step queues (#642).

The runtime used to empty the 2,048-record step queues only on its interval
tick, so a rank finishing more steps than that in one interval dropped the
rest of that interval.
"""

import time
from queue import Queue
from unittest.mock import Mock

import pytest

from traceml_ai.instrumentation import step_events
from traceml_ai.instrumentation.collectives import StepCommunicationBatch
from traceml_ai.instrumentation.step_events import (
    StepCapture,
    StepMemoryEvent,
    StepTimeBatch,
    TimeEvent,
)
from traceml_ai.runtime import runtime as runtime_module
from traceml_ai.runtime import state as runtime_state
from traceml_ai.runtime.runtime import TraceMLRuntime
from traceml_ai.runtime.settings import TraceMLSettings
from traceml_ai.runtime.state import configure_trace_recording
from traceml_ai.samplers.base_sampler import BaseSampler
from traceml_ai.samplers.step_communication_sampler import (
    StepCommunicationSampler,
)
from traceml_ai.samplers.step_memory_sampler import StepMemorySampler
from traceml_ai.samplers.step_time_sampler import StepTimeSampler

_STEPS = 2048 + 252


class _PeriodicSampler(BaseSampler):
    """Stands in for the system and process samplers."""

    def __init__(self) -> None:
        super().__init__(sampler_name="PeriodicSampler", table_name="rows")
        self.sample_idx = 0

    def sample(self) -> None:
        self.sample_idx += 1


def _steps(exporter: Mock, table: str) -> list[int]:
    """Step numbers of the ``table`` rows the publisher sent."""
    return [
        int(row["step"])
        for call in exporter.send_batch.call_args_list
        for payload in call.args[0]
        for row in payload["body"]["tables"].get(table, [])
    ]


@pytest.fixture
def step_queues(monkeypatch):
    """Fresh production-size step queues and an idle step capture."""
    monkeypatch.delenv("TRACEML_DISABLED", raising=False)
    for name in (
        "_STEP_TIME_QUEUE",
        "_STEP_MEMORY_QUEUE",
        "_STEP_COMMUNICATION_QUEUE",
    ):
        monkeypatch.setattr(step_events, name, Queue(maxsize=2048))
    monkeypatch.setattr(step_events, "_ACTIVE_STEP_CAPTURE", StepCapture())
    configure_trace_recording()
    yield
    configure_trace_recording()


def _runtime(monkeypatch, tmp_path, interval_sec: float = 60.0):
    """Build a real runtime with the real step samplers and publisher."""
    periodic = _PeriodicSampler()

    def _samplers(**kwargs):
        step_samplers = [
            StepTimeSampler(),
            StepMemorySampler(),
            StepCommunicationSampler(),
        ]
        for sampler in step_samplers:
            sampler.drain_on_recording_stop = True
        return [periodic, *step_samplers]

    exporter = Mock()
    monkeypatch.setattr(runtime_module, "build_samplers", _samplers)
    monkeypatch.setattr(runtime_module, "TCPClient", lambda config: None)
    monkeypatch.setattr(
        runtime_module, "TelemetryExporter", lambda **kwargs: exporter
    )
    settings = TraceMLSettings(
        sampler_interval_sec=interval_sec, logs_dir=str(tmp_path)
    )
    return TraceMLRuntime(settings), exporter, periodic


def test_fast_rank_delivers_every_step_past_the_queue_bound(
    step_queues, monkeypatch, tmp_path, capsys
) -> None:
    runtime, exporter, periodic = _runtime(monkeypatch, tmp_path)
    runtime.start()
    try:
        for step in range(1, _STEPS + 1):
            capture = step_events.begin_step_capture()
            now = time.time()
            step_events.record_step_time_event(
                TimeEvent("_traceml_internal:step_time", "cpu", now, now)
            )
            step_events.record_step_memory_event(
                StepMemoryEvent(-1, "cpu", time.time_ns(), None, None)
            )
            assert step_events.complete_step_capture(capture, step)
            # Releases the GIL like a real step. This pace fills the old
            # queue well inside the 60 s interval and leaves the sampler
            # thread a wide margin to answer a high-water wake.
            time.sleep(2.5e-4)
        # A flush still gets a full tick, not the queue-only drain.
        assert runtime.flush_pending_telemetry(5.0)
    finally:
        runtime.stop()

    expected = list(range(1, _STEPS + 1))
    assert _steps(exporter, "StepTimeTable") == expected
    assert _steps(exporter, "step_memory") == expected
    assert "dropping" not in capsys.readouterr().err
    # Start, flush and stop ticks only: no high-water wake ticked it.
    assert periodic.sample_idx == 3


@pytest.mark.parametrize(
    "publish",
    [
        lambda step: step_events.publish_step_time_batch(StepTimeBatch(step)),
        lambda step: step_events.publish_step_memory_event(
            StepMemoryEvent(step, "cpu", 0, None, None)
        ),
    ],
    ids=["time", "memory"],
)
def test_step_queue_requests_a_drain_at_its_high_water_mark(
    step_queues, monkeypatch, publish
) -> None:
    wakes: list[int] = []

    def _wake() -> None:
        wakes.append(1)
        raise RuntimeError("wake failed")  # must never fail the step

    monkeypatch.setattr(runtime_state, "_STEP_QUEUE_DRAIN_WAKE", _wake)
    high_water = step_events._STEP_QUEUE_HIGH_WATER
    for step in range(high_water - 1):
        publish(step)
    assert wakes == []

    publish(high_water - 1)
    assert wakes == [1]


def test_a_wake_without_a_reason_keeps_the_interval(monkeypatch, tmp_path):
    # A drain request can land while a full tick clears its flags, which
    # leaves the wake set with no reason. The next wait must not end early,
    # or the periodic samplers would tick at once with no time elapsed.
    runtime = _runtime(monkeypatch, tmp_path, interval_sec=0.5)[0]
    runtime._wake_event.set()

    started = time.monotonic()
    runtime._wait_for_next_tick()

    assert time.monotonic() - started >= 0.4


def test_collective_poll_keeps_publication_on_regular_tick(
    step_queues, monkeypatch, tmp_path
):
    import threading

    runtime, exporter, periodic = _runtime(monkeypatch, tmp_path)
    polled = threading.Event()
    runtime.start()
    try:
        assert runtime.flush_pending_telemetry(5.0)
        ticks = periodic.sample_idx
        now = time.time()
        evt = TimeEvent("_traceml_internal:step_time", "cpu", now, now)
        step_events.publish_step_time_batch(StepTimeBatch(1, [evt]))
        runtime_state.request_step_queue_drain(polled.set)
        assert polled.wait(5.0)
        assert periodic.sample_idx == ticks
        assert not _steps(exporter, "StepTimeTable")
        assert step_events._STEP_TIME_QUEUE.qsize() == 1
        assert runtime.flush_pending_telemetry(5.0)
        assert _steps(exporter, "StepTimeTable") == [1]
    finally:
        runtime.stop()


def test_failed_communication_batch_does_not_block_step_samplers(
    step_queues, monkeypatch, tmp_path
):
    runtime, exporter, _ = _runtime(monkeypatch, tmp_path)
    runtime.start()
    try:
        for step in (1, 2):
            capture = step_events.begin_step_capture()
            now = time.time()
            capture.record_timing(
                TimeEvent("_traceml_internal:step_time", "cpu", now, now)
            )
            capture.record_memory(
                StepMemoryEvent(-1, "cpu", time.time_ns(), None, None)
            )
            capture.communication = StepCommunicationBatch(step)
            if step == 1:
                monkeypatch.setattr(
                    capture.communication,
                    "try_resolve",
                    Mock(side_effect=RuntimeError("failed poll")),
                )
            assert step_events.complete_step_capture(capture, step)
        assert runtime.flush_pending_telemetry(5.0)
    finally:
        runtime.stop()
    assert _steps(exporter, "StepTimeTable") == [1, 2]
    assert _steps(exporter, "step_memory") == [1, 2]
    assert _steps(exporter, "StepCommunicationTable") == [2]
