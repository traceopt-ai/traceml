# Copyright 2026 OptAI UG (haftungsbeschraenkt)
# SPDX-License-Identifier: Apache-2.0

"""Opt-in c10d launch observation. Only the sampler polls NCCL Work."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from weakref import WeakSet

import torch
import torch.distributed as dist

from traceml_ai.instrumentation.step_events import begin_step_capture
from traceml_ai.runtime.state import get_trace_session_state
from traceml_ai.utils.cuda_event_pool import get_cuda_event, return_cuda_event


@dataclass(eq=False)
class Collective:
    operation: str
    phase: str
    work: dist.Work | None = None
    boxed_work: object | None = None
    events: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
    duration_ms: float | None = None

    def try_resolve(self) -> bool:
        """Query without waiting, releasing outputs as soon as possible."""
        try:
            if self.boxed_work is not None:
                self.work = dist.Work.unbox(self.boxed_work)
                self.boxed_work = None
            if self.work is not None:
                if not self.work.is_completed():
                    return False
                self.duration_ms = self.work._get_duration()
            elif self.events is not None:
                start, end = self.events
                if not end.query():
                    return False
                self.duration_ms = start.elapsed_time(end)
                return_cuda_event(start)
                return_cuda_event(end)
        except Exception:
            # Missing/invalid timing isn't a measured zero.
            pass
        self.boxed_work = self.work = self.events = None
        _pending.discard(self)
        return True


@dataclass
class StepCommunicationBatch:
    step: int
    timestamp_unix_ns: int = 0
    launches: list[Collective] = field(default_factory=list)
    dropped: int = 0
    phase: str | None = None

    def try_resolve(self) -> bool:
        # Poll all launches, even those following an unfinished Work.
        ready = True
        for event in self.launches:
            ready &= event.try_resolve()
        return ready

    @staticmethod
    def poll_pending() -> None:
        # Snapshot before releasing Work, which removes it from the set.
        for event in list(_pending):
            event.try_resolve()


# Work can retain output tensors. Bound references across the producer,
# queue and sampler, including if the runtime isn't running.
_MAX_PENDING = 256
_pending: WeakSet[Collective] = WeakSet()
_timed_groups: WeakSet = WeakSet()

_PHASES = {
    "_traceml_internal:forward_time": "forward",
    "_traceml_internal:backward_time": "backward",
    "_traceml_internal:optimizer_step": "optimizer",
}
_OPERATIONS = {
    "allreduce_": "all_reduce",
    "allreduce_coalesced_": "all_reduce",
    "allgather_": "all_gather",
    "_allgather_base_": "all_gather",
    "allgather_coalesced_": "all_gather",
    "allgather_into_tensor_coalesced_": "all_gather",
    "reduce_scatter_": "reduce_scatter",
    "_reduce_scatter_base_": "reduce_scatter",
    "reduce_scatter_tensor_coalesced_": "reduce_scatter",
    "alltoall_": "all_to_all",
    "alltoall_base_": "all_to_all",
    "broadcast_": "broadcast",
    "reduce_": "reduce",
    "gather_": "gather",
    "scatter_": "scatter",
    "barrier": "barrier",
}


def enter_region(name: str) -> str | None:
    """Share the capture with autograd workers that launch DDP collectives."""
    capture = begin_step_capture()
    batch = capture.communication
    if name == "_traceml_internal:step_time":
        if batch is None:
            if os.environ.get("TRACEML_COLLECTIVE_TIMING") != "1":
                return None
            if _install() is None:
                return None
            batch = capture.communication = StepCommunicationBatch(
                get_trace_session_state().step + 1
            )
        previous, batch.phase = batch.phase, "unknown"
        return previous
    if batch is None or batch.phase is None:
        return None
    previous = batch.phase
    if not isinstance(name, str):
        return previous
    if name in _PHASES:
        batch.phase = _PHASES[name]
    elif not name.startswith("_traceml_internal:"):
        batch.phase = name
    return previous


def restore_region(previous: str | None) -> None:
    batch = begin_step_capture().communication
    if batch is not None:
        batch.phase = previous


def _argument_indices(op) -> tuple[int, int]:
    """Older PyTorch schemas lack the async_op argument."""
    indices = {arg.name: i for i, arg in enumerate(op._schema.arguments)}
    return indices["process_group"], indices.get("async_op", -1)


def _observer(op, operation: str):
    group_index, async_index = _argument_indices(op)
    key = torch._C.DispatchKey.BackendSelect
    cuda = torch._C.DispatchKey.CUDA
    device = torch.device("cuda")

    redispatch = op.redispatch
    unbox_group = dist.ProcessGroup.unbox

    def prepare(batch, args):
        if torch.cuda.is_current_stream_capturing():
            return None
        if len(_pending) >= _MAX_PENDING:
            batch.dropped += 1
            return None
        group = unbox_group(args[group_index])
        if group not in _timed_groups:
            if not isinstance(
                group._get_backend(device), dist.ProcessGroupNCCL
            ):
                return None
            group._enable_collectives_timing()
            _timed_groups.add(group)
        event = Collective(operation, batch.phase)
        # Since torch 2.8 synchronous NCCL runs on the caller stream and
        # can return a null Work. Keep async_op and stream ordering intact.
        if 0 <= async_index < len(args) and not args[async_index]:
            event.events = (get_cuda_event(), get_cuda_event())
            event.events[0].record()
        return event

    def observe(keys, *args, **kwargs):
        batch = begin_step_capture().communication
        event = None
        if batch is not None and batch.phase is not None and keys.has(cuda):
            try:
                event = prepare(batch, args)
            except Exception:
                # Preserve the count even when timing cannot be enabled.
                batch.dropped += 1

        # Never swallow a user error or retry a collective.
        result = redispatch(keys.remove(key), *args, **kwargs)
        if event is not None:
            try:
                boxed = result[-1] if isinstance(result, tuple) else result
                # Only the synchronous fallback needs to inspect Work on
                # the launch thread to record its end on the caller stream.
                if event.events is None:
                    event.boxed_work = boxed
                else:
                    event.work = dist.Work.unbox(boxed)
                    if event.work is None:
                        event.events[1].record()
                _pending.add(event)
                batch.launches.append(event)
            except Exception:
                batch.dropped += 1
        return result

    return observe


@lru_cache(maxsize=1)
def _install():
    """Keep the library alive for the process. Never replace an existing kernel."""
    try:
        if not (
            dist.is_nccl_available()
            and hasattr(dist.Work, "_get_duration")
            and hasattr(dist.Work, "unbox")
            and hasattr(dist.ProcessGroup, "unbox")
            and hasattr(dist.ProcessGroup, "_enable_collectives_timing")
        ):
            return None
        library = torch.library.Library("c10d", "IMPL", "BackendSelect")
        has_kernel = torch._C._dispatch_has_kernel_for_dispatch_key
        registered = False
        for name, operation in _OPERATIONS.items():
            op = getattr(torch.ops.c10d, name, None)
            if op is None or has_kernel(f"c10d::{name}", "BackendSelect"):
                continue
            library.impl(
                name, _observer(op.default, operation), with_keyset=True
            )
            registered = True
        return library if registered else None
    except Exception:
        # Registration is optional. The scoped library owns all its kernels.
        return None
