# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""StepBatchSizeSampler

Step-level input batch byte-size sampler for TraceML.

Reads StepBatchSizeBatch objects from the STEP batch-size queue, sums batch
bytes across micro-batches within each completed step (handling gradient
accumulation), and persists one record per completed step.
"""

from __future__ import annotations

from traceml_ai.instrumentation.step_events import (
    StepBatchSizeBatch,
    drain_step_batch_size_batches,
)
from traceml_ai.samplers.base_sampler import BaseSampler
from traceml_ai.samplers.schema.step_batch_size import StepBatchSizeSample


class StepBatchSizeSampler(BaseSampler):
    """Sampler for step-scoped input batch byte sizes."""

    def __init__(self) -> None:
        super().__init__(
            sampler_name="StepBatchSizeSampler",
            table_name="StepBatchSizeTable",
        )
        self.sample_idx = 0

    def _build_step_sample(
        self, batch: StepBatchSizeBatch
    ) -> StepBatchSizeSample | None:
        """Aggregate micro-batch events within one completed step using sum."""
        if not batch.events:
            return None

        total_bytes = sum(int(evt.batch_bytes) for evt in batch.events)
        ts_max = max(int(evt.timestamp_unix_ns) for evt in batch.events)
        return StepBatchSizeSample(
            seq=self.sample_idx,
            timestamp_unix_ns=ts_max,
            step=int(batch.step),
            batch_bytes=int(total_bytes),
            n_batches=len(batch.events),
        )

    def sample(self) -> None:
        """Drain -> aggregate per step -> persist."""
        self.sample_idx += 1
        try:
            for batch in drain_step_batch_size_batches():
                sample = self._build_step_sample(batch)
                if sample is not None:
                    self._add_record(sample.to_wire())
        except Exception as exc:
            self.logger.error(f"[TraceML] StepBatchSizeSampler error: {exc}")
