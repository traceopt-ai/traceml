# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Shared environment-variable helpers for TraceML entry points."""

from __future__ import annotations

import os
from typing import Mapping, Optional

_BOOL_ENV_TRUE = frozenset({"1", "true", "yes"})


def traceml_disabled(environ: Optional[Mapping[str, str]] = None) -> bool:
    """Return whether ``TRACEML_DISABLED`` requests disabling TraceML.

    ``1``, ``true``, and ``yes`` disable TraceML in any letter case. An empty,
    unset, or other value leaves TraceML enabled.
    """
    env = os.environ if environ is None else environ
    return env.get("TRACEML_DISABLED", "").strip().lower() in _BOOL_ENV_TRUE
