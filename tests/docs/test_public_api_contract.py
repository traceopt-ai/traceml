"""Contract tests for the documented ``traceml_ai`` public surface."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import traceml_ai

ROOT = Path(__file__).resolve().parents[2]
PUBLIC_API_DOC = ROOT / "docs" / "user_guide" / "public-api.md"


def test_public_api_page_documents_every_export():
    """Keep public exports and their mkdocstrings reference in sync."""
    page = PUBLIC_API_DOC.read_text(encoding="utf-8")
    documented_callables = set(
        re.findall(r"^:::\s+traceml_ai\.api\.([A-Za-z_]\w*)\s*$", page, re.M)
    )
    expected_callables = set(traceml_ai.__all__) - {"__version__"}

    assert documented_callables == expected_callables
    assert "### `traceml.__version__`" in page


def test_dir_lists_every_public_export():
    """Lazy exports must still show up in dir() for tab completion."""
    assert set(traceml_ai.__all__) <= set(dir(traceml_ai))


def test_dir_does_not_import_the_api_module():
    """A fresh process can call dir() without loading traceml_ai.api."""
    code = (
        "import sys\n"
        "import traceml_ai\n"
        "missing = sorted(set(traceml_ai.__all__) - set(dir(traceml_ai)))\n"
        "assert not missing, missing\n"
        "assert 'traceml_ai.api' not in sys.modules\n"
    )
    env = os.environ.copy()
    src = str(ROOT / "src")
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stderr
