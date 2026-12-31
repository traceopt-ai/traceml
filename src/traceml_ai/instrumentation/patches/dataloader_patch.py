import threading
from collections.abc import Callable

from torch.utils.data import DataLoader

from traceml_ai.runtime.arming import is_tracing_armed
from traceml_ai.utils.timing import timed_region

_ORIG_DATALOADER_ITER = DataLoader.__iter__

# Thread-local suppression so an integration can keep the fetches of a
# non-training loader (validation, sanity check, test, predict) out of the
# training step's Input Wait. Checked on every fetch, not once per iterator,
# because a loader created before suppression keeps being consumed after it.
_DL_TLS = threading.local()


def _depth() -> int:
    return getattr(_DL_TLS, "_traceml_dl_depth", 0)


def _suppressed() -> bool:
    return _depth() > 0


def _timing_allowed() -> bool:
    """Return whether the current thread should record this fetch."""
    if _suppressed():
        return False

    enabled = getattr(_DL_TLS, "_traceml_dl_enabled", None)
    if enabled is None:
        return not getattr(_DL_TLS, "_traceml_dl_require_scope", False)
    try:
        return bool(enabled())
    except Exception:
        # Instrumentation policy must never interrupt the DataLoader.
        return False


def require_dataloader_timing_scope() -> None:
    """Record fetches only within a callback's timing scope on this thread.

    Persists for this thread's lifetime, including subsequent manual
    ``trace_step`` loops, whose fetches remain untimed without a timing scope.
    """
    _DL_TLS._traceml_dl_require_scope = True


class suppress_dataloader_timing:
    """
    Context manager that pauses DataLoader fetch timing on this thread.

    Refcounted per thread, so contexts may nest or interleave: fetches are
    untimed while any context is open and timing resumes when the last one
    exits, whatever the exit order. Lightning runs every callback's start
    hooks in registration order and the end hooks in the same order, so two
    holders interleave rather than nest. Exiting a context twice is a no-op.
    The once-per-iterator armed gate is unchanged.

    The count is thread-local, like the H2D timer's flag: it covers fetches
    made on the thread that entered the context, which is the thread
    Lightning runs its loops and hooks on. Enter and exit on the same thread.
    """

    def __init__(self):
        self._active = False

    def __enter__(self):
        if not self._active:
            self._active = True
            _DL_TLS._traceml_dl_depth = _depth() + 1
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._active:
            self._active = False
            _DL_TLS._traceml_dl_depth = max(0, _depth() - 1)
        return False


class dataloader_timing_scope:
    """Limit fetch timing to calls for which ``enabled`` returns true.

    Unlike :class:`suppress_dataloader_timing`, this is intended to remain
    active across a framework run. The predicate is evaluated for every
    ``next`` call, which lets integrations distinguish training fetches from
    evaluation prefetches even when the framework creates both kinds of
    iterator internally. Scopes are thread-local, support normal nesting, and
    must be entered and exited on the thread that consumes the DataLoader.

    A predicate failure disables timing for that fetch rather than affecting
    user code.
    """

    def __init__(self, enabled: Callable[[], bool]):
        if not callable(enabled):
            raise TypeError("enabled must be callable")
        self.enabled = enabled
        self._active = False
        self._previous = None

    def __enter__(self):
        if not self._active:
            self._active = True
            self._previous = getattr(_DL_TLS, "_traceml_dl_enabled", None)
            _DL_TLS._traceml_dl_enabled = self.enabled
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._active:
            self._active = False
            _DL_TLS._traceml_dl_enabled = self._previous
            self._previous = None
        return False


def _capture_dataloader_config(loader) -> None:
    """Capture resolved DataLoader settings once per distinct config."""
    try:
        from traceml_ai.runtime.dataloader_config import (
            extract_dataloader_config,
        )
        from traceml_ai.runtime.dataloader_config_state import (
            publish_dataloader_config,
        )

        info = extract_dataloader_config(loader)
        publish_dataloader_config(info)
    except Exception:
        # Fail-open: config capture must never affect the DataLoader.
        pass


def _traceml_dataloader_iter(self):
    it = _ORIG_DATALOADER_ITER(self)

    if not is_tracing_armed():
        yield from it
        return

    config_captured = False
    while True:
        try:
            if not _timing_allowed():
                batch = next(it)
            else:
                if not config_captured:
                    config_captured = True
                    _capture_dataloader_config(self)
                with timed_region(
                    name="_traceml_internal:dataloader_next",
                    scope="step",
                    record_gpu_events=True,
                ):
                    batch = next(it)
        except StopIteration:
            break

        yield batch


def is_traceml_dataloader_iterator(obj) -> bool:
    """Return whether ``obj`` was created by TraceML's DataLoader patch.

    The patched ``DataLoader.__iter__`` is a generator function, so its return
    value does not retain PyTorch's native DataLoader iterator type. Keep the
    generator-specific identification beside the function that creates it.
    """
    return getattr(obj, "gi_code", None) is _traceml_dataloader_iter.__code__


def patch_dataloader():
    """
    Patch torch.utils.data.DataLoader.__iter__ once.
    Safe to call multiple times.
    """
    if getattr(DataLoader, "_traceml_patched", False):
        return

    DataLoader.__iter__ = _traceml_dataloader_iter
    DataLoader._traceml_patched = True
