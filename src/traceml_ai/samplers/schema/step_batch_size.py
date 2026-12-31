# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Step-level input batch size schema."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional


@dataclass(frozen=True)
class StepBatchSizeSample:
    """Aggregated per-step input batch byte size for one rank.

    Units
    -----
    timestamp_unix_ns : measurement time in Unix nanoseconds
    batch_bytes       : summed input tensor payload bytes for the step
    n_batches         : number of micro-batches aggregated into the step
    """

    seq: int
    timestamp_unix_ns: int
    step: Optional[int]
    batch_bytes: int
    n_batches: int

    def to_wire(self) -> Dict[str, Any]:
        """Convert this sample into a wire-friendly dictionary."""
        return {
            "seq": int(self.seq),
            "timestamp_unix_ns": int(self.timestamp_unix_ns),
            "step": int(self.step) if self.step is not None else None,
            "batch_bytes": int(self.batch_bytes),
            "n_batches": int(self.n_batches),
        }

    @staticmethod
    def from_wire(data: Mapping[str, Any]) -> "StepBatchSizeSample":
        """Reconstruct StepBatchSizeSample from wire format."""
        step_raw = data.get("step")
        return StepBatchSizeSample(
            seq=int(data["seq"]),
            timestamp_unix_ns=int(data["timestamp_unix_ns"]),
            step=int(step_raw) if step_raw is not None else None,
            batch_bytes=int(data["batch_bytes"]),
            n_batches=int(data.get("n_batches", 1)),
        )
