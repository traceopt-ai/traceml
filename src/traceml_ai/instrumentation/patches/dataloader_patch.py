import threading
from collections.abc import Callable

import torch
from torch.utils.data import DataLoader

from traceml_ai.instrumentation.step_events import begin_step_capture
from traceml_ai.runtime.arming import is_tracing_armed
from traceml_ai.runtime.dataloader_config_state import read_dataloader_config
from traceml_ai.runtime.state import should_record_trace_events
from traceml_ai.utils.timing import in_active_step_region, timed_region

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
        if getattr(_DL_TLS, "_traceml_dl_require_scope", False):
            return False
        # A plain loop fetches before trace_step() opens, so an inference
        # fetch can't be told apart by the missing step. Disabled grad can:
        # it is off in both torch.inference_mode() and torch.no_grad().
        return torch.is_grad_enabled()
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


class _TimedDataLoaderIterator:
    """Time each fetch of the iterator PyTorch built for a DataLoader.

    A class rather than a generator: a generator is finished once an error
    passes through it, so a loop that skips a bad batch and calls ``next()``
    again would see the end of the epoch instead of the next batch.
    """

    def __init__(self, iterator, loader):
        self._iterator = iterator
        self._loader = loader
        self._config = None
        self._armed = is_tracing_armed()

    def __iter__(self):
        return self

    def __len__(self):
        return len(self._iterator)

    def __next__(self):
        if not self._armed or not _timing_allowed():
            return next(self._iterator)

        with timed_region(
            name="_traceml_internal:dataloader_next",
            scope="step",
            record_gpu_events=True,
        ):
            try:
                batch = next(self._iterator)
            except StopIteration:
                self._forget_config()
                raise
        self._record_config()
        return batch

    def _record_config(self):
        """Attach the loader's settings to the step that gets this batch."""
        try:
            if not should_record_trace_events():
                return
            if self._config is None:
                self._config = read_dataloader_config(self._loader)
            begin_step_capture().dataloader_configs[id(self)] = self._config
        except Exception:
            # Telemetry must never cost the user a fetched batch.
            pass

    def _forget_config(self):
        """Drop a loader that ran out before any step used its batches.

        In a plain loop that is a validation pass between training steps. A
        framework's timing scope already says which fetches are training, and
        a loader consumed inside a step belongs to that step.
        """
        if (
            getattr(_DL_TLS, "_traceml_dl_enabled", None) is None
            and not in_active_step_region()
        ):
            begin_step_capture().dataloader_configs.pop(id(self), None)


def _traceml_dataloader_iter(self):
    return _TimedDataLoaderIterator(_ORIG_DATALOADER_ITER(self), self)


def is_traceml_dataloader_iterator(obj) -> bool:
    """Return whether ``obj`` was created by TraceML's DataLoader patch."""
    return isinstance(obj, _TimedDataLoaderIterator)


def patch_dataloader():
    """
    Patch torch.utils.data.DataLoader.__iter__ once.
    Safe to call multiple times.
    """
    if getattr(DataLoader, "_traceml_patched", False):
        return

    DataLoader.__iter__ = _traceml_dataloader_iter
    DataLoader._traceml_patched = True
