"""The DataLoader fetch patch can be suppressed for non-training loaders."""

import pytest

torch = pytest.importorskip("torch")

from torch.utils.data import (  # noqa: E402
    DataLoader,
    Dataset,
    TensorDataset,
)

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
)
from traceml_ai.runtime.arming import (  # noqa: E402
    _set_tracing_armed,
    is_tracing_armed,
)
from traceml_ai.runtime.state import configure_trace_recording  # noqa: E402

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


def _fetch_events() -> int:
    events = begin_step_capture().timing_events
    return sum(1 for evt in events if evt.name == _FETCH)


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


@pytest.mark.parametrize("no_autograd", [torch.inference_mode, torch.no_grad])
def test_inference_loops_leave_no_pending_fetches(no_autograd):
    with no_autograd():
        for _ in range(50):
            for _ in _loader(20):
                pass

    assert _fetch_events() == 0


def test_an_inference_iterator_is_untimed_wherever_it_was_created():
    # Accelerate and user code may create an iterator before the loop that
    # consumes it, so grad mode is read on every fetch.
    it = iter(_loader(4))
    with torch.inference_mode():
        next(it)
    assert _fetch_events() == 0
    next(it)
    assert _fetch_events() == 1


def test_an_explicit_scope_still_decides_with_grad_disabled():
    it = iter(_loader(4))
    with dataloader_timing_scope(lambda: True), torch.no_grad():
        next(it)
    assert _fetch_events() == 1


def test_training_after_inference_measures_like_uninterrupted_training():
    def train() -> list[int]:
        fetches = []
        # The fetch comes before the step opens, as in a plain PyTorch loop.
        for _ in _loader(5):
            capture = begin_step_capture()
            fetches.append(_fetch_events())
            abort_step_capture(capture)
        return fetches

    uninterrupted = train() + train()
    abort_step_capture(begin_step_capture())

    first = train()
    with torch.inference_mode():
        for _ in _loader(1000):
            pass
    assert first + train() == uninterrupted


class _OneBadItem(Dataset):
    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int) -> int:
        if index == 1:
            raise ValueError("bad item")
        return index


@pytest.mark.parametrize("num_workers", [0, 1])
@pytest.mark.parametrize("armed", [True, False])
def test_loop_can_go_on_after_a_batch_that_raised(num_workers, armed):
    # PyTorch's own iterator hands out the next batch after an error, which
    # loops that skip corrupt samples rely on.
    _set_tracing_armed(armed)
    it = iter(DataLoader(_OneBadItem(), num_workers=num_workers))
    seen = []
    while True:
        try:
            seen.append(next(it).item())
        except ValueError:
            seen.append("bad")
        except StopIteration:
            break

    assert seen == [0, "bad", 2, 3]
    # The four items, the bad one included, and the next() that ends the loop.
    assert _fetch_events() == (5 if armed else 0)


def test_iterator_keeps_its_length():
    assert len(iter(_loader(3))) == 3
