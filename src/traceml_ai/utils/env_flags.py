# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""The booleans TraceML reads from its environment variables.

Nothing here imports PyTorch: the launcher and the per-step checks need these
values on installs without it.
"""

import os
from typing import Optional

# Values that mean True for a boolean environment variable, in any letter case.
BOOL_ENV_TRUE = frozenset({"1", "true", "yes"})


def is_true(value: Optional[str]) -> bool:
    """True when an environment value means yes."""
    return value is not None and value.strip().lower() in BOOL_ENV_TRUE


def traceml_disabled() -> bool:
    """True when TRACEML_DISABLED turns TraceML off.

    Read per call rather than captured at import, so toggling the variable
    after import (notebooks, tests) is honored.
    """
    return is_true(os.environ.get("TRACEML_DISABLED"))
