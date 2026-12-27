"""The DataLoader fetch patch can be suppressed for non-training loaders."""

import pytest

torch = pytest.importorskip("torch")

from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from traceml_ai.instrumentation.patches.dataloader_patch import (  # noqa: E402
    _DL_TLS,
    dataloader_timing_scope,
    patch_dataloader,
    require_dataloader_timing_scope,
    suppress_dataloader_timing,
)
from traceml_ai.instrumentation.step_events import (  # noqa: E402
    abort_step_capture,
    begin_step_capture,
    drain_step_time_batches,
)
from traceml_ai.runtime.arming import (  # noqa: E402
    _set_tracing_armed,
    is_tracing_armed,
)
from traceml_ai.runtime.state import (  # noqa: E402
    configure_trace_recording,
    reset_trace_session_state,
)
from traceml_ai.sdk.instrumentation import trace_step  # noqa: E402

_FETCH = "_traceml_internal:dataloader_next"


@pytest.fixture(autouse=True)
def _armed_and_clean(monkeypatch):
    monkeypatch.delenv("TRACEML_DISABLED", raising=False)
    monkeypatch.setattr(
        _DL_TLS, "_traceml_dl_require_scope", False, raising=False
    )
    previous = is_tracing_armed()
    patch_dataloader()
    _set_tracing_armed(True)
    configure_trace_recording(max_steps=None)
    abort_step_capture(begin_step_capture())
    yield
    abort_step_capture(begin_step_capture())
    _set_tracing_armed(previous)


def _loader(n: int = 6) -> DataLoader:
    return DataLoader(TensorDataset(torch.arange(n)), batch_size=1)


def _feature_loader(n: int = 6) -> DataLoader:
    return DataLoader(
        TensorDataset(
            torch.randn(n, 4),
            torch.randint(0, 2, (n,)),
        ),
        batch_size=1,
    )


def _fetch_events() -> int:
    events = begin_step_capture().timing_events
    return sum(1 for evt in events if evt.name == _FETCH)


def _reset_step_state() -> None:
    reset_trace_session_state()
    drain_step_time_batches()
    abort_step_capture(begin_step_capture())


def _fetch_count(batch) -> int:
    return sum(1 for evt in batch.events if evt.name == _FETCH)


def _train_steps(model, iterator, steps: int) -> list[int]:
    counts = []
    for _ in range(steps):
        x, _ = next(iterator)
        with trace_step(model):
            model(x)
        batches = drain_step_time_batches()
        assert len(batches) == 1
        counts.append(_fetch_count(batches[0]))
    return counts


def test_fetches_are_timed_when_not_suppressed():
    it = iter(_loader(3))
    for _ in range(3):
        next(it)

    assert _fetch_events() == 3


def test_required_scope_preserves_active_capture_and_stops_idle_fetches():
    it = iter(_loader(8))
    with dataloader_timing_scope(lambda: True):
        next(it)
        capture = begin_step_capture()
        require_dataloader_timing_scope()
        next(it)
        assert begin_step_capture() is capture
        assert _fetch_events() == 2

    next(it)
    assert _fetch_events() == 2
    abort_step_capture(capture)
    with dataloader_timing_scope(lambda: True):
        next(it)
        assert _fetch_events() == 1
    abort_step_capture(begin_step_capture())
    next(it)
    assert _fetch_events() == 0
    assert is_tracing_armed()


def test_suppressed_fetches_record_nothing():
    it = iter(_loader(6))
    next(it)
    assert _fetch_events() == 1

    with suppress_dataloader_timing():
        next(it)
        next(it)
    assert _fetch_events() == 1, "fetches inside suppression must not record"

    next(it)
    assert _fetch_events() == 2, "timing resumes after the context exits"


def test_suppression_applies_per_next_not_per_iterator():
    # The iterator is created while suppressed; the gate must still be
    # re-evaluated on every fetch, so fetches after exit are timed.
    with suppress_dataloader_timing():
        it = iter(_loader(4))
        next(it)
    next(it)

    assert _fetch_events() == 1


def test_nested_suppression_restores_outer_state():
    it = iter(_loader(6))
    with suppress_dataloader_timing():
        with suppress_dataloader_timing():
            next(it)
        next(it)  # still inside the outer context
    next(it)

    assert _fetch_events() == 1


def test_interleaved_contexts_hold_until_the_last_exit():
    # Lightning calls every callback's start hooks in registration order and
    # the end hooks in the same order, so two holders exit first-in
    # first-out rather than nesting.
    it = iter(_loader(6))
    first = suppress_dataloader_timing()
    second = suppress_dataloader_timing()
    first.__enter__()
    second.__enter__()

    first.__exit__(None, None, None)
    next(it)
    assert _fetch_events() == 0, "the second holder is still open"

    second.__exit__(None, None, None)
    next(it)
    assert _fetch_events() == 1, "timing resumes after the last exit"


def test_exiting_a_context_twice_does_not_unbalance_the_count():
    it = iter(_loader(6))
    outer = suppress_dataloader_timing()
    inner = suppress_dataloader_timing()
    outer.__enter__()
    inner.__enter__()
    inner.__exit__(None, None, None)
    inner.__exit__(None, None, None)
    next(it)
    assert _fetch_events() == 0, "the outer holder is still open"

    outer.__exit__(None, None, None)
    next(it)
    assert _fetch_events() == 1


def test_suppression_survives_an_exception_inside():
    it = iter(_loader(4))
    with pytest.raises(RuntimeError):
        with suppress_dataloader_timing():
            next(it)
            raise RuntimeError("user error")
    next(it)

    assert _fetch_events() == 1


def test_timing_scope_rechecks_framework_state_for_every_fetch():
    state = {"training": True}
    it = iter(_loader(4))

    with dataloader_timing_scope(lambda: state["training"]):
        next(it)
        state["training"] = False
        next(it)
        state["training"] = True
        next(it)

    assert _fetch_events() == 2


def test_timing_scope_predicate_failure_never_breaks_the_loader():
    def broken_policy():
        raise RuntimeError("policy failure")

    it = iter(_loader(2))
    with dataloader_timing_scope(broken_policy):
        next(it)

    assert _fetch_events() == 0


def test_suppression_is_a_no_op_when_disarmed():
    _set_tracing_armed(False)
    with suppress_dataloader_timing():
        for _ in _loader(2):
            pass
    for _ in _loader(2):
        pass

    assert _fetch_events() == 0


@pytest.mark.parametrize("context", [torch.inference_mode, torch.no_grad])
def test_inference_mode_fetches_record_nothing(context):
    _reset_step_state()
    model = torch.nn.Linear(4, 2)
    model.eval()

    with context():
        for x, _ in _feature_loader(1000):
            model(x)

    assert _fetch_events() == 0
    assert begin_step_capture().timing_events == []


def test_eval_fetches_do_not_accumulate_pending_events():
    _reset_step_state()
    model = torch.nn.Linear(4, 2)
    model.eval()

    for x, _ in _feature_loader(1000):
        model(x)

    assert _fetch_events() == 0
    assert begin_step_capture().timing_events == []


def test_partial_inference_fetches_are_dropped_by_next_training_step():
    _reset_step_state()
    model = torch.nn.Linear(4, 2)
    model.eval()
    inference = iter(_feature_loader(1000))
    for _ in range(100):
        x, _ = next(inference)
        model(x)

    model.train()
    counts = _train_steps(model, iter(_feature_loader(4)), 1)

    assert counts == [1]
    assert begin_step_capture().timing_events == []


def test_training_fetches_before_trace_step_are_recorded():
    _reset_step_state()
    model = torch.nn.Linear(4, 2)

    counts = _train_steps(model, iter(_feature_loader(3)), 3)

    assert counts == [1, 1, 1]
    assert begin_step_capture().timing_events == []


def test_training_inference_training_matches_uninterrupted_training():
    model = torch.nn.Linear(4, 2)

    _reset_step_state()
    uninterrupted = _train_steps(model, iter(_feature_loader(4)), 4)

    _reset_step_state()
    train_iterator = iter(_feature_loader(4))
    before = _train_steps(model, train_iterator, 2)

    model.eval()
    with torch.inference_mode():
        for x, _ in _feature_loader(1000):
            model(x)
    assert drain_step_time_batches() == []

    model.train()
    after = _train_steps(model, train_iterator, 2)

    assert before + after == uninterrupted
    assert begin_step_capture().timing_events == []


def test_exhausted_fetch_is_adopted_by_next_trace_step():
    from traceml_ai.instrumentation import step_events

    _reset_step_state()
    model = torch.nn.Linear(4, 2)
    iterator = iter(_feature_loader(1))
    next(iterator)
    with pytest.raises(StopIteration):
        next(iterator)

    assert step_events._ACTIVE_STEP_CAPTURE.timing_events == []

    with trace_step(model):
        pass

    batches = drain_step_time_batches()
    assert len(batches) == 1
    assert _fetch_count(batches[0]) == 1
    assert begin_step_capture().timing_events == []
