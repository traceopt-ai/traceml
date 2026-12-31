# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Sampler bridge for resolved DataLoader configuration rows."""

from __future__ import annotations

from traceml_ai.runtime.dataloader_config_state import (
    pop_dataloader_config_record,
)
from traceml_ai.samplers.base_sampler import BaseSampler


class DataLoaderConfigSampler(BaseSampler):
    """Emit rank-scoped DataLoader configuration rows captured at runtime."""

    def __init__(self) -> None:
        super().__init__(
            sampler_name="DataLoaderConfigSampler",
            table_name="DataLoaderConfigTable",
        )

    def sample(self) -> None:
        """Drain pending DataLoader configuration rows into the sampler DB."""
        try:
            while True:
                row = pop_dataloader_config_record()
                if row is None:
                    break
                self._add_record(row)
        except Exception as exc:
            self.logger.error(
                f"[TraceML] DataLoaderConfigSampler error: {exc}"
            )
