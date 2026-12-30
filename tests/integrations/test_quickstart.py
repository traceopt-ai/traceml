"""Exercise the documented quickstart command on CPU."""

import json
import sys

import pytest

pytest.importorskip("torch")

from tests.integrations.launcher_utils import ROOT, _run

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


@pytest.mark.parametrize("section", ["system", "process"])
def test_quickstart_collects_cpu_samples(quickstart_run, section):
    _, report = quickstart_run
    summary = json.loads(report.read_text(encoding="utf-8"))
    assert summary[section]["metadata"]["samples"] > 0
