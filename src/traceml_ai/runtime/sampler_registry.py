"""Runtime sampler registry."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Iterable, Optional

from traceml_ai.core import Registry
from traceml_ai.loggers.error_log import get_error_logger
from traceml_ai.samplers.base_sampler import BaseSampler
from traceml_ai.samplers.dataloader_config_sampler import (
    DataLoaderConfigSampler,
)
from traceml_ai.samplers.process_sampler import ProcessSampler
from traceml_ai.samplers.runtime_environment_sampler import (
    RuntimeEnvironmentSampler,
)
from traceml_ai.samplers.system_sampler import SystemSampler

SamplerFactory = Callable[[], BaseSampler]


# The step samplers reach torch through the timing and step-memory utilities.
# They are run-profile only, so importing them lazily keeps `watch` free of
# the torch import chain entirely instead of guarding each module it reaches.
def _step_time_sampler() -> BaseSampler:
    """Build the step-time sampler, importing torch-backed timing on use."""
    from traceml_ai.samplers.step_time_sampler import StepTimeSampler

    return StepTimeSampler()


def _step_memory_sampler() -> BaseSampler:
    """Build the step-memory sampler, importing torch-backed state on use."""
    from traceml_ai.samplers.step_memory_sampler import StepMemorySampler

    return StepMemorySampler()


def _step_communication_sampler() -> BaseSampler:
    from traceml_ai.samplers.step_communication_sampler import (
        StepCommunicationSampler,
    )

    return StepCommunicationSampler()


@dataclass(frozen=True)
class SamplerSpec:
    """Declarative sampler registration."""

    key: str
    factory: SamplerFactory
    profiles: Optional[tuple[str, ...]] = None
    modes: Optional[tuple[str, ...]] = None
    node_leader_only: bool = False
    drain_on_recording_stop: bool = False

    def enabled_for(
        self,
        *,
        profile: str,
        mode: str,
        local_rank: int,
        world_size: int = 1,
    ) -> bool:
        """Return True when this sampler should run for the rank context."""
        if self.profiles is not None and profile not in self.profiles:
            return False
        if self.modes is not None and mode not in self.modes:
            return False
        if (
            self.node_leader_only
            and int(world_size) > 1
            and int(local_rank) != 0
        ):
            return False
        return True


def _spec(
    key: str,
    factory: SamplerFactory,
    *,
    profiles: Optional[Iterable[str]] = None,
    modes: Optional[Iterable[str]] = None,
    node_leader_only: bool = False,
    drain_on_recording_stop: bool = False,
) -> tuple[str, SamplerSpec]:
    """Build one registry item with the key stored inside the spec."""
    spec = SamplerSpec(
        key=key,
        factory=factory,
        profiles=tuple(profiles) if profiles is not None else None,
        modes=tuple(modes) if modes is not None else None,
        node_leader_only=node_leader_only,
        drain_on_recording_stop=bool(drain_on_recording_stop),
    )
    return key, spec


DEFAULT_SAMPLER_REGISTRY: Registry[SamplerSpec] = Registry(
    [
        _spec("system", SystemSampler, node_leader_only=True),
        _spec(
            "runtime_environment",
            RuntimeEnvironmentSampler,
            drain_on_recording_stop=True,
        ),
        _spec(
            "dataloader_config",
            DataLoaderConfigSampler,
            profiles=("run",),
            drain_on_recording_stop=True,
        ),
        _spec("process", ProcessSampler),
        _spec(
            "step_time",
            _step_time_sampler,
            profiles=("run",),
            drain_on_recording_stop=True,
        ),
        _spec(
            "step_memory",
            _step_memory_sampler,
            profiles=("run",),
            drain_on_recording_stop=True,
        ),
        _spec(
            "step_communication",
            _step_communication_sampler,
            profiles=("run",),
            drain_on_recording_stop=True,
        ),
    ]
)


def select_sampler_specs(
    *,
    profile: str,
    mode: str,
    local_rank: int,
    world_size: int = 1,
    registry: Registry[SamplerSpec] = DEFAULT_SAMPLER_REGISTRY,
) -> tuple[SamplerSpec, ...]:
    """Select sampler specs without instantiating sampler classes."""
    normalized_profile = str(profile or "run")
    normalized_mode = str(mode or "cli")
    return tuple(
        spec
        for spec in registry.all()
        if (
            spec.key != "step_communication"
            or os.environ.get("TRACEML_COLLECTIVE_TIMING") == "1"
        )
        and spec.enabled_for(
            profile=normalized_profile,
            mode=normalized_mode,
            local_rank=int(local_rank),
            world_size=int(world_size),
        )
    )


def build_samplers(
    *,
    profile: str,
    mode: str,
    local_rank: int,
    world_size: int = 1,
    registry: Registry[SamplerSpec] = DEFAULT_SAMPLER_REGISTRY,
    logger=None,
) -> list[BaseSampler]:
    """Instantiate samplers for the rank."""
    log = logger or get_error_logger("TraceMLSamplerRegistry")
    samplers: list[BaseSampler] = []
    for spec in select_sampler_specs(
        profile=profile,
        mode=mode,
        local_rank=local_rank,
        world_size=world_size,
        registry=registry,
    ):
        try:
            sampler = spec.factory()
        except Exception as exc:
            log.exception(
                "[TraceML] Failed to initialize sampler %s: %s",
                spec.key,
                exc,
            )
            continue
        sampler.drain_on_recording_stop = bool(spec.drain_on_recording_stop)
        samplers.append(sampler)
    return samplers


__all__ = [
    "DEFAULT_SAMPLER_REGISTRY",
    "SamplerFactory",
    "SamplerSpec",
    "build_samplers",
    "select_sampler_specs",
]
