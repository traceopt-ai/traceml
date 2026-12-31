"""
System-level telemetry sampler.

This module defines a lightweight sampler that periodically captures
host and GPU resource metrics during training or inference.

Collected metrics include:
- CPU utilization
- RAM usage
- Per-GPU utilization, memory, temperature, and power

The sampler is designed to be:
- Non-intrusive (never raises, never blocks training)
- Robust to partial failures (e.g. missing GPUs)
- Cheap enough to run continuously
"""

from __future__ import annotations

import time
from typing import Any, Callable, List, Optional

import psutil
from pynvml import (
    NVML_TEMPERATURE_GPU,
    NVMLError,
    nvmlDeviceGetCount,
    nvmlDeviceGetHandleByIndex,
    nvmlDeviceGetMemoryInfo,
    nvmlDeviceGetPowerManagementLimit,
    nvmlDeviceGetPowerUsage,
    nvmlDeviceGetTemperature,
    nvmlDeviceGetUtilizationRates,
    nvmlInit,
)

from traceml_ai.samplers.base_sampler import BaseSampler
from traceml_ai.samplers.schema.system import GPUMetrics, SystemSample
from traceml_ai.samplers.system_manifest import (
    write_system_manifest_if_missing,
)


def _query_nvml(
    name: str, errors: List[str], query: Callable[..., Any], *args: Any
) -> Any:
    """
    Run one NVML query. On failure, record the error and return ``None``.
    """
    try:
        return query(*args)
    except Exception as e:
        errors.append(f"{name}: {e}")
        return None


class SystemSampler(BaseSampler):
    """
    Periodic sampler for system resource metrics.

    This sampler captures a point-in-time snapshot of system state and
    stores it in the local TraceML database. It is intended to be invoked
    repeatedly by the runtime (e.g., once per step or on a timer).

    Guarantees
    ----------
    - Sampling failures are logged and never propagated
    - Partial data is acceptable (e.g., some GPUs failing)
    - Ordering of GPU metrics is stable (index == GPU id)
    """

    def __init__(self) -> None:
        super().__init__(
            sampler_name="SystemSampler",
            table_name="SystemTable",
            max_rows_per_flush=1,
        )
        self.sample_idx = 0

        self._init_cpu()
        self._init_ram()
        self._init_gpu()
        write_system_manifest_if_missing(
            cpu_logical_core_count=self.cpu_logical_core_count,
            ram_total_memory=self.ram_total_memory,
            gpu_available=self.gpu_available,
            gpu_count=self.gpu_count,
            logger=self.logger,
        )

    def _init_cpu(self) -> None:
        """
        Prepare CPU sampling via psutil.

        psutil.cpu_percent() requires an initial warm-up call to avoid
        blocking on the first real measurement.
        """
        self.cpu_logical_core_count = 0
        # psutil keeps cpu_percent state per thread, so the warm-up below does
        # not prepare the thread that later takes the samples. The first
        # sample in that thread is therefore skipped once.
        self._cpu_sample_seen = False
        try:
            psutil.cpu_percent(interval=None)
            self.cpu_logical_core_count = psutil.cpu_count(logical=True)
        except Exception as e:
            self.logger.error(
                f"[TraceML] CPU sampler initialization failed: {e}"
            )

    def _init_ram(self) -> None:
        """
        Prepare RAM sampling.

        Stores total system memory for reuse across samples.
        """
        self.ram_total_memory: Optional[float] = None
        try:
            self.ram_total_memory = float(psutil.virtual_memory().total)
        except Exception as e:
            self.logger.error(
                f"[TraceML] RAM sampler initialization failed: {e}"
            )

    def _init_gpu(self) -> None:
        """
        Prepare GPU sampling via NVML.

        GPU sampling is optional. If NVML initialization fails, the sampler
        continues operating with CPU and RAM metrics only.
        """
        self.gpu_available = False
        self.gpu_count = 0

        try:
            nvmlInit()
            self.gpu_count = nvmlDeviceGetCount()
            self.gpu_available = self.gpu_count > 0
        except NVMLError as e:
            self.logger.error(
                f"[TraceML] NVML initialization failed (GPU unavailable): {e}"
            )

    def _sample_cpu(self) -> Optional[float]:
        """
        Sample current CPU utilization.

        The first cpu_percent call in a thread has no previous reading to
        compare against and reports 0.0 whatever the CPU is doing. Skip that
        value once instead of storing a made-up zero. A measured 0.0 in a
        later call is kept as is.
        """
        try:
            value = float(psutil.cpu_percent(interval=None))
        except Exception as e:
            self.logger.error(f"[TraceML] CPU sampling failed: {e}")
            return None

        if not getattr(self, "_cpu_sample_seen", False):
            self._cpu_sample_seen = True
            return None

        return value

    def _sample_ram(self) -> Optional[float]:
        """
        Sample current RAM usage.
        """
        try:
            return float(psutil.virtual_memory().used)
        except Exception as e:
            self.logger.error(f"[TraceML] RAM sampling failed: {e}")
            return None

    def _sample_gpus(self) -> List[GPUMetrics]:
        """
        Sample all available GPUs.

        Failure to sample one GPU does not affect others. An unavailable
        placeholder preserves index alignment without fabricating zeros.
        A failed NVML query leaves only its own fields unavailable.
        """
        if not self.gpu_available:
            return []

        gpus: List[GPUMetrics] = []

        for gpu_id in range(self.gpu_count):
            try:
                handle = nvmlDeviceGetHandleByIndex(gpu_id)
            except Exception as e:
                self.logger.error(
                    f"[TraceML] GPU {gpu_id} sampling failed: {e}"
                )
                # Preserve GPU index alignment while marking every failed
                # measurement unavailable. Zeros would look like valid idle
                # hardware and are therefore incorrect telemetry.
                gpus.append(
                    GPUMetrics(
                        util=None,
                        mem_used=None,
                        mem_total=None,
                        temperature=None,
                        power_usage=None,
                        power_limit=None,
                    )
                )
                continue

            # A device may not support every query, so each one can fail
            # on its own.
            errors: List[str] = []
            util = _query_nvml(
                "utilization", errors, nvmlDeviceGetUtilizationRates, handle
            )
            mem = _query_nvml(
                "memory", errors, nvmlDeviceGetMemoryInfo, handle
            )
            temp = _query_nvml(
                "temperature",
                errors,
                nvmlDeviceGetTemperature,
                handle,
                NVML_TEMPERATURE_GPU,
            )
            power = _query_nvml(
                "power usage", errors, nvmlDeviceGetPowerUsage, handle
            )
            power_limit = _query_nvml(
                "power limit",
                errors,
                nvmlDeviceGetPowerManagementLimit,
                handle,
            )
            if errors:
                self.logger.error(
                    f"[TraceML] GPU {gpu_id} sampling failed: "
                    + "; ".join(errors)
                )

            gpus.append(
                GPUMetrics(
                    util=None if util is None else float(util.gpu),
                    mem_used=None if mem is None else float(mem.used),
                    mem_total=None if mem is None else float(mem.total),
                    temperature=None if temp is None else float(temp),
                    power_usage=None if power is None else power / 1000.0,
                    power_limit=(
                        None if power_limit is None else power_limit / 1000.0
                    ),
                )
            )

        return gpus

    def sample(self) -> None:
        """
        Collect a single system snapshot and store it in the database.

        This method is safe to call frequently. All exceptions are caught
        and logged to ensure sampling never interferes with training.
        """
        self.sample_idx += 1
        try:
            sample = SystemSample(
                sample_idx=self.sample_idx,
                timestamp_unix_ns=time.time_ns(),
                cpu_percent=self._sample_cpu(),
                ram_used=self._sample_ram(),
                ram_total=self.ram_total_memory,
                gpu_available=self.gpu_available,
                gpu_count=self.gpu_count,
                gpus=self._sample_gpus(),
            )
            self._add_record(sample.to_wire())

        except Exception as e:
            self.logger.error(
                f"[TraceML] SystemSampler failed to collect sample: {e}"
            )
