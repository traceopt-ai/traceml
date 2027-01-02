# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Typed launch configuration for TraceML CLI runs.

The launcher has two jobs that are easy to mix up:
- start torchrun with the right distributed arguments
- decide where the TraceML aggregator lives

Keeping those decisions in small value objects keeps the command handler
focused on orchestration and makes multi-node behavior easier to test.
"""

from __future__ import annotations

import re
import socket
import sys
from dataclasses import dataclass
from typing import Any, Optional

from traceml_ai.utils.torch_support import torch_available

_RUN_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")

TORCH_LAUNCHER_REQUIRED = (
    "Multi-process launches require torch (torch.distributed.run). "
    "Install it with: pip install 'traceml-ai[torch]', or run a single "
    "process with --nnodes 1 --nproc-per-node 1."
)


def _positive_int(value: Any, name: str) -> int:
    """Return a positive integer or raise a user-facing ValueError."""
    try:
        parsed = int(value)
    except Exception as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if parsed < 1:
        raise ValueError(f"{name} must be >= 1")
    return parsed


def _non_negative_int(value: Any, name: str) -> int:
    """Return a non-negative integer or raise a user-facing ValueError."""
    try:
        parsed = int(value)
    except Exception as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if parsed < 0:
        raise ValueError(f"{name} must be >= 0")
    return parsed


def _port(value: Any, name: str) -> int:
    parsed = _positive_int(value, name)
    if parsed > 65535:
        raise ValueError(f"{name} must be <= 65535")
    return parsed


def _free_tcp_port() -> int:
    """Return a TCP port that is free right now on this machine.

    Used as the single-node torchrun rendezvous port when the user did not
    pass ``--master-port``: a fixed 29500 makes a second ``traceml run`` on
    the same machine fail with EADDRINUSE inside torch, which the user
    cannot fix from the TraceML error message.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return int(sock.getsockname()[1])


@dataclass(frozen=True)
class TorchrunLaunchConfig:
    """Distributed launch arguments passed to ``torchrun``."""

    nnodes: int = 1
    nproc_per_node: int = 1
    node_rank: int = 0
    master_addr: str = "127.0.0.1"
    master_port: int = 29500

    @classmethod
    def from_args(cls, args: Any) -> "TorchrunLaunchConfig":
        """Build and validate torchrun launch settings from argparse args."""
        nnodes = _positive_int(getattr(args, "nnodes", 1), "--nnodes")
        nproc_per_node = _positive_int(
            getattr(args, "nproc_per_node", 1),
            "--nproc-per-node",
        )
        node_rank = _non_negative_int(
            getattr(args, "node_rank", 0),
            "--node-rank",
        )
        if node_rank >= nnodes:
            raise ValueError("--node-rank must be less than --nnodes")

        master_addr = str(getattr(args, "master_addr", "127.0.0.1") or "")
        if not master_addr:
            raise ValueError("--master-addr cannot be empty")

        raw_master_port = getattr(args, "master_port", None)
        if raw_master_port is None:
            # Single-node runs pick a free rendezvous port so a second run on
            # the same machine does not collide on EADDRINUSE inside torch;
            # multi-node runs must agree on one port, so they keep 29500.
            master_port = 29500 if nnodes > 1 else _free_tcp_port()
        else:
            master_port = _port(raw_master_port, "--master-port")

        return cls(
            nnodes=nnodes,
            nproc_per_node=nproc_per_node,
            node_rank=node_rank,
            master_addr=master_addr,
            master_port=master_port,
        )

    def requires_torch_launcher(self) -> bool:
        """Return whether this topology needs ``torch.distributed.run``."""
        return self.nnodes > 1 or self.nproc_per_node > 1

    def to_command(self) -> list[str]:
        """Return the launch command for the training runner.

        Without torch, ``torch.distributed.run`` does not exist. Torch-free
        single-process callers such as ``watch`` do not need it and start the
        target directly. Multi-process topologies are rejected during argument
        validation, before any process is started; the raise here is the
        backstop for a caller that skipped validation.
        """
        if not torch_available():
            if not self.requires_torch_launcher():
                return [sys.executable]
            raise ValueError(TORCH_LAUNCHER_REQUIRED)
        return [
            sys.executable,
            "-m",
            "torch.distributed.run",
            f"--nnodes={self.nnodes}",
            f"--nproc_per_node={self.nproc_per_node}",
            f"--node_rank={self.node_rank}",
            f"--master_addr={self.master_addr}",
            f"--master_port={self.master_port}",
        ]


@dataclass(frozen=True)
class AggregatorLaunchConfig:
    """TraceML aggregator address and ownership policy for a launch."""

    connect_host: str
    bind_host: str
    port: int
    owner_node_rank: int = 0

    @classmethod
    def from_args(
        cls,
        args: Any,
        *,
        torchrun: TorchrunLaunchConfig,
    ) -> "AggregatorLaunchConfig":
        """Build aggregator settings from CLI args and torchrun defaults."""
        connect_host = str(
            getattr(args, "aggregator_host", None) or torchrun.master_addr
        )
        default_bind_host = "0.0.0.0" if torchrun.nnodes > 1 else "127.0.0.1"
        bind_host = str(
            getattr(args, "aggregator_bind_host", None) or default_bind_host
        )
        if not connect_host:
            raise ValueError("--aggregator-host cannot be empty")
        if not bind_host:
            raise ValueError("--aggregator-bind-host cannot be empty")

        return cls(
            connect_host=connect_host,
            bind_host=bind_host,
            port=_port(
                getattr(args, "aggregator_port", 29765),
                "--aggregator-port",
            ),
        )

    def is_owner(self, *, node_rank: int) -> bool:
        """Return True when this launcher should start the aggregator."""
        return int(node_rank) == int(self.owner_node_rank)


@dataclass(frozen=True)
class RunIdentity:
    """Resolved public run identity for one TraceML launch.

    Users should think in terms of ``run_name``. Internally, TraceML still uses
    ``session_id`` as the stable runtime/session key for environment variables,
    log paths, and aggregator coordination.
    """

    run_name: str
    session_id: str
    source: str

    @classmethod
    def from_args(
        cls,
        args: Any,
        *,
        generated_session_id: Optional[str] = None,
        require_explicit: bool = False,
    ) -> "RunIdentity":
        """Resolve and validate run identity from CLI arguments."""
        run_name = str(getattr(args, "run_name", "") or "").strip()
        session_id = str(getattr(args, "session_id", "") or "").strip()

        if run_name and session_id and run_name != session_id:
            raise ValueError(
                "--run-name and --session-id identify the same TraceML run "
                "and must match when both are provided."
            )

        resolved = run_name or session_id
        source = (
            "run_name"
            if run_name
            else "session_id" if session_id else "generated"
        )

        if require_explicit and not resolved:
            raise ValueError(
                "--run-name is required when --nnodes > 1 so every node "
                "writes into the same TraceML run. --session-id is still "
                "accepted for backward compatibility."
            )

        if not resolved:
            resolved = str(generated_session_id or "").strip()

        if not resolved:
            raise ValueError("TraceML run identity could not be resolved.")

        if "/" in resolved or "\\" in resolved:
            raise ValueError(
                "--run-name must be a single path segment, not a path."
            )

        if resolved in {".", ".."}:
            raise ValueError("--run-name cannot be '.' or '..'.")

        if not _RUN_NAME_RE.match(resolved):
            raise ValueError(
                "--run-name may contain only letters, numbers, '.', '_', "
                "and '-'."
            )

        return cls(
            run_name=resolved,
            session_id=resolved,
            source=source,
        )

    def to_manifest(self) -> dict[str, str]:
        """Return stable manifest fields for the public run identity."""
        return {
            "run_name": self.run_name,
            "session_id": self.session_id,
            "identity_source": self.source,
        }


@dataclass(frozen=True)
class DistributedLaunchConfig:
    """Complete distributed launch configuration used by the CLI handler."""

    torchrun: TorchrunLaunchConfig
    aggregator: AggregatorLaunchConfig

    @classmethod
    def from_args(cls, args: Any) -> "DistributedLaunchConfig":
        """Build a complete launch config from argparse args."""
        torchrun = TorchrunLaunchConfig.from_args(args)
        aggregator = AggregatorLaunchConfig.from_args(
            args,
            torchrun=torchrun,
        )
        return cls(torchrun=torchrun, aggregator=aggregator)


__all__ = [
    "AggregatorLaunchConfig",
    "DistributedLaunchConfig",
    "RunIdentity",
    "TorchrunLaunchConfig",
]
