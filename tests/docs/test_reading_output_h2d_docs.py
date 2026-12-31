# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""The reading-output guide must say which transfers H2D timing covers."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
READING_OUTPUT = ROOT / "docs" / "user_guide" / "reading-output.md"


def test_reading_output_explains_cuda_is_not_timed_as_h2d() -> None:
    content = READING_OUTPUT.read_text(encoding="utf-8")
    assert "`tensor.to(device)`" in content
    assert "`tensor.cuda()` is not timed" in content
    assert "unobserved transfer paths (for example `tensor.cuda()`)" in content
    residual = content.split("### `RESIDUAL-HEAVY`")[1].split("\n---\n")[0]
    assert "`tensor.cuda()`" in residual
