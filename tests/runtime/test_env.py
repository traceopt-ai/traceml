# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Tests for shared TraceML environment helpers."""

import ast
from pathlib import Path

import pytest

import traceml_ai
from traceml_ai.config.yaml_loader import _coerce_env
from traceml_ai.utils.env import traceml_disabled


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("1", True),
        ("true", True),
        ("TRUE", True),
        ("yes", True),
        (" true ", True),
        ("0", False),
        ("false", False),
        ("no", False),
        ("unknown", False),
        ("", False),
        (None, False),
    ],
)
def test_traceml_disabled_reads_env(monkeypatch, value, expected) -> None:
    if value is None:
        monkeypatch.delenv("TRACEML_DISABLED", raising=False)
    else:
        monkeypatch.setenv("TRACEML_DISABLED", value)

    assert traceml_disabled() is expected


def test_traceml_disabled_accepts_environ_mapping() -> None:
    assert traceml_disabled({"TRACEML_DISABLED": "true"}) is True
    assert traceml_disabled({"TRACEML_DISABLED": "false"}) is False


@pytest.mark.parametrize(
    "value", ["1", "TRUE", "yes", " true ", "0", "no", ""]
)
def test_traceml_disabled_follows_the_other_bool_variables(value) -> None:
    expected = _coerce_env("enable_logging", value)

    assert traceml_disabled({"TRACEML_DISABLED": value}) is expected


def test_only_the_helper_compares_traceml_disabled() -> None:
    """A module with its own check could honor ``1`` and ignore ``true``."""
    package = Path(traceml_ai.__file__).parent
    own_checks = []
    for path in sorted(package.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Compare) and any(
                isinstance(part, ast.Constant)
                and part.value == "TRACEML_DISABLED"
                for part in ast.walk(node)
            ):
                own_checks.append(f"{path.relative_to(package)}:{node.lineno}")

    assert own_checks == []
