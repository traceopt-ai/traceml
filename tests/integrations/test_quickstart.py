"""Exercise the documented quickstart command on CPU."""

import json
import os
import subprocess
import sys

import pytest

pytest.importorskip("torch")

from tests.integrations.launcher_utils import ROOT, SRC, _run

pytestmark = pytest.mark.skipif(
    sys.platform == "win32",
    reason="The Windows launcher can terminate the aggregator before finalization.",
)


@pytest.fixture(scope="module")
def quickstart_run(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("quickstart")
    result = _run(
        tmp_path,
        ROOT / "examples" / "quickstart.py",
        run_name="quickstart",
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    report = tmp_path / "logs" / "quickstart" / "final_summary.json"
    return output, report


def test_quickstart_prints_one_summary(quickstart_run):
    output, _ = quickstart_run
    assert output.count("TraceML Run Summary") == 1, output


def test_quickstart_logs_the_loss_about_once_a_second(quickstart_run):
    output, _ = quickstart_run
    loss_lines = [
        line for line in output.splitlines() if line.startswith("step ")
    ]
    assert 1 <= len(loss_lines) <= 10, output


def test_steps_option_sets_the_exact_run_length():
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "examples" / "quickstart.py"),
            "--steps",
            "20",
        ],
        env={**os.environ, "PYTHONPATH": str(SRC), "TRACEML_DISABLED": "1"},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.splitlines()[-1] == "Done. Trained 20 steps."


@pytest.mark.parametrize("section", ["system", "process"])
def test_quickstart_collects_cpu_samples(quickstart_run, section):
    _, report = quickstart_run
    summary = json.loads(report.read_text(encoding="utf-8"))
    assert summary[section]["metadata"]["samples"] > 0
