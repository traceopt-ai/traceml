# Copyright 2026 OptAI UG (haftungsbeschraenkt)
# SPDX-License-Identifier: Apache-2.0

"""Resolve collective work independently of step timing and memory."""

from __future__ import annotations

import math
from collections import deque

from traceml_ai.instrumentation.collectives import StepCommunicationBatch
from traceml_ai.instrumentation.step_events import (
    drain_step_communication_batches,
)
from traceml_ai.samplers.base_sampler import BaseSampler


class StepCommunicationSampler(BaseSampler):
    def __init__(self) -> None:
        super().__init__("StepCommunicationSampler", "StepCommunicationTable")
        self._pending: deque[StepCommunicationBatch] = deque()

    def sample(self) -> None:
        self._pending.extend(drain_step_communication_batches())
        # Visit each batch once. A late or failing step cannot hold up later ones.
        for _ in range(len(self._pending)):
            batch = self._pending.popleft()
            try:
                if batch.try_resolve():
                    self._save_step(batch)
                else:
                    self._pending.append(batch)
            except Exception as exc:
                self.logger.error(
                    "Communication sampling failed for step %s: %s",
                    batch.step,
                    exc,
                )

    def _save_step(self, batch: StepCommunicationBatch) -> None:
        total = 0.0
        missing = batch.dropped
        for launch in batch.launches:
            ms = launch.duration_ms
            if ms is None or not 0 <= ms < math.inf:
                missing += 1
            else:
                total += ms
        self._add_record(
            {
                "timestamp_unix_ns": batch.timestamp_unix_ns,
                "step": batch.step,
                "communication_work_ms": None if missing else total,
                "collective_count": len(batch.launches) + batch.dropped,
                "untimed_count": missing,
            }
        )

    def has_pending_recording_data(self) -> bool:
        return bool(self._pending)
