# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""TRACEML_DISABLED means the same thing wherever TraceML reads it."""

import pytest

from traceml_ai.utils.env_flags import traceml_disabled


@pytest.mark.parametrize(
    "value, expected",
    [
        ("1", True),
        ("true", True),
        ("TRUE", True),
        ("yes", True),
        ("0", False),
        ("false", False),
        ("", False),
    ],
)
def test_traceml_disabled_reads_every_spelling(monkeypatch, value, expected):
    monkeypatch.setenv("TRACEML_DISABLED", value)

    assert traceml_disabled() is expected


def test_traceml_disabled_is_off_when_the_variable_is_unset(monkeypatch):
    monkeypatch.delenv("TRACEML_DISABLED", raising=False)

    assert traceml_disabled() is False
