"""Tests for the Markdown compare renderer and its command wiring."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from traceml_ai.reporting.compare.command import compare_summaries
from traceml_ai.reporting.compare.markdown import build_compare_markdown


def _numeric_metric(
    key: str,
    label: str,
    unit: str,
    lhs: Any,
    rhs: Any,
    *,
    direction: str | None = "higher_is_worse",
    delta_unit: str | None = None,
) -> dict[str, Any]:
    return {
        "key": key,
        "label": label,
        "unit": unit,
        "lhs": lhs,
        "rhs": rhs,
        "direction": direction,
        "delta_unit": delta_unit,
    }


def _payload() -> dict[str, Any]:
    return {
        "schema_version": 2,
        "generated_at": "2026-01-01T00:00:00+00:00",
        "lhs": {"label": "baseline", "file_name": "baseline_summary.json"},
        "rhs": {"label": "candidate", "file_name": "candidate_summary.json"},
        "warnings": [],
        "sections": {
            "step_time": {
                "available": True,
                "metrics": {
                    "step_time_ms": _numeric_metric(
                        "step_time_ms", "GPU Step Time", "ms", 100.0, 120.0
                    ),
                    "forward_ms": _numeric_metric(
                        "forward_ms", "Forward", "ms", 50.0, 40.0
                    ),
                },
                "notes": [],
                "comparison_clock": "gpu",
            },
            "step_memory": {
                "available": True,
                "metrics": {
                    "peak_reserved_bytes": _numeric_metric(
                        "peak_reserved_bytes",
                        "Peak reserved",
                        "bytes",
                        10.0 * 1024**3,
                        12.0 * 1024**3,
                    ),
                    "memory_skew_pct": _numeric_metric(
                        "memory_skew_pct",
                        "Memory skew",
                        "percent",
                        10.0,
                        11.2,
                        delta_unit="percentage_point",
                    ),
                },
            },
        },
        "verdict": {
            "status": "no regression",
            "summary": "Candidate is within tolerance.",
        },
        "text": "",
    }


def test_header_includes_run_labels() -> None:
    markdown = build_compare_markdown(_payload())
    assert "# TraceML Compare" in markdown
    assert "- **Run A**: baseline" in markdown
    assert "- **Run B**: candidate" in markdown
    assert r"- **Generated at**: 2026-01-01T00\:00\:00+00\:00" in markdown


def test_renders_one_table_per_available_section() -> None:
    markdown = build_compare_markdown(_payload())
    assert "## Step Time" in markdown
    assert "## Step Memory" in markdown
    assert markdown.count("| Metric | Run A | Run B | Delta (A → B) |") == 2
    assert (
        "| GPU Step Time | 100.0 ms | 120.0 ms | +20.0 ms ⚠ regression |"
        in markdown
    )
    assert "| Forward | 50.0 ms | 40.0 ms | -10.0 ms |" in markdown
    assert (
        "| Peak reserved | 10.00 GiB | 12.00 GiB | +2.00 GiB ⚠ regression |"
        in markdown
    )
    assert "| Memory skew | 10.0% | 11.2% | +1.2 pp ⚠ regression |" in markdown
    assert "_Compared on the GPU clock._" in markdown


def test_marks_regressions_only_for_higher_is_worse_and_worse_run_b() -> None:
    improving = _payload()
    improving["sections"] = {
        "step_time": {
            "available": True,
            "metrics": {
                "step_time_ms": _numeric_metric(
                    "step_time_ms", "GPU Step Time", "ms", 100.0, 90.0
                ),
            },
        }
    }
    markdown = build_compare_markdown(improving)
    assert "⚠ regression" not in markdown
    assert "| GPU Step Time | 100.0 ms | 90.0 ms | -10.0 ms |" in markdown

    context_only = _payload()
    context_only["sections"] = {
        "step_time": {
            "available": True,
            "metrics": {
                "dataloader_fetch_cpu_ms": _numeric_metric(
                    "dataloader_fetch_cpu_ms",
                    "DataLoader Fetch (CPU)",
                    "ms",
                    10.0,
                    20.0,
                    direction="context",
                ),
            },
        }
    }
    markdown = build_compare_markdown(context_only)
    assert "⚠ regression" not in markdown
    assert (
        "| DataLoader Fetch (CPU) | 10.0 ms | 20.0 ms | +10.0 ms |" in markdown
    )


def test_text_metrics_render_values_without_numeric_delta() -> None:
    payload = _payload()
    payload["sections"]["step_time"]["metrics"]["dominant_phase"] = {
        "key": "dominant_phase",
        "label": "Dominant phase",
        "lhs": "input",
        "rhs": "forward",
    }
    markdown = build_compare_markdown(payload)
    assert "| Dominant phase | input | forward | — |" in markdown


def test_unavailable_section_renders_not_available_line() -> None:
    payload = _payload()
    payload["sections"] = {
        "step_memory": {"available": False, "metrics": {}},
    }
    markdown = build_compare_markdown(payload)
    assert "## Step Memory" in markdown
    assert "_Not available for this comparison._" in markdown
    assert "| Metric | Run A | Run B | Delta (A → B) |" not in markdown


def test_warnings_and_verdict_are_rendered() -> None:
    payload = _payload()
    payload["warnings"] = [
        "Summary schema versions differ: A uses 1.6, B uses 1.7."
    ]
    payload["verdict"] = {
        "status": "regression",
        "summary": "Step time regressed.",
    }
    markdown = build_compare_markdown(payload)
    assert "## Warnings" in markdown
    assert (
        r"- Summary schema versions differ\: A uses 1.6, B uses 1.7."
        in markdown
    )
    assert "## Verdict" in markdown
    assert "- **Status**: regression" in markdown
    assert "- **Summary**: Step time regressed." in markdown


def test_verdict_block_is_always_included() -> None:
    payload = _payload()
    payload["verdict"] = {}
    markdown = build_compare_markdown(payload)
    assert "## Verdict" in markdown


def test_ci_policy_renders_only_when_present() -> None:
    markdown = build_compare_markdown(_payload())
    assert "## CI Policy" not in markdown

    payload = _payload()
    payload["ci_policy"] = {
        "threshold_pct": 5.0,
        "regression_pct": 20.0,
        "status": "fail",
    }
    markdown = build_compare_markdown(payload)
    assert "## CI Policy" in markdown
    assert "- **Threshold Pct**: 5.0" in markdown
    assert "- **Regression Pct**: 20.0" in markdown
    assert "- **Status**: fail" in markdown


def test_compare_summaries_writes_markdown_artifact(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    from traceml_ai.reporting.compare import command as compare_command

    payload = _payload()

    monkeypatch.setattr(
        compare_command,
        "load_summary_json",
        lambda path: {},
    )
    monkeypatch.setattr(
        compare_command,
        "build_compare_payload",
        lambda **kwargs: copy.deepcopy(payload),
    )
    monkeypatch.setattr(
        compare_command,
        "build_compare_text",
        lambda compare_payload: "compare text",
    )

    result = compare_summaries(
        tmp_path / "lhs.json",
        tmp_path / "rhs.json",
        output=tmp_path / "compare_result",
        print_to_stdout=True,
    )

    markdown_path = Path(result["artifacts"]["markdown"])
    assert markdown_path.name == "compare_result.md"
    assert markdown_path.exists()
    markdown = markdown_path.read_text(encoding="utf-8")
    assert markdown.startswith("# TraceML Compare")
    assert "## Step Time" in markdown
    assert "## Verdict" in markdown

    assert Path(result["artifacts"]["json"]).exists()
    assert Path(result["artifacts"]["txt"]).exists()

    stdout = capsys.readouterr().out
    assert "[TraceML] Compare JSON:" in stdout
    assert "[TraceML] Compare TXT:" in stdout
    assert "[TraceML] Compare MD:" in stdout


def test_missing_run_still_formats_units():
    payload = _payload()
    metric = payload["sections"]["step_memory"]["metrics"][
        "peak_reserved_bytes"
    ]
    metric.update(unit="gb", lhs=10.0, rhs=None)
    markdown = build_compare_markdown(payload)
    assert "| Peak reserved | 10.00 GiB | n/a | — |" in markdown


def test_warning_renders_summary_text_literally():
    payload = _payload()
    payload["warnings"] = ["Version [click](example) <b>markup</b>"]
    markdown = build_compare_markdown(payload)
    assert r"\[click\](example) \<b\>markup\</b\>" in markdown


def test_compare_preserves_unrelated_markdown(tmp_path, monkeypatch, capsys):
    from traceml_ai.reporting.compare import command as compare_command

    monkeypatch.setattr(compare_command, "load_summary_json", lambda path: {})
    monkeypatch.setattr(
        compare_command, "build_compare_payload", lambda **kwargs: _payload()
    )
    monkeypatch.setattr(
        compare_command, "build_compare_text", lambda payload: "compare text"
    )
    output = tmp_path / "compare_result"
    other = output.with_suffix(".md")
    other.write_text("A different document", encoding="utf8")

    result = compare_summaries("a.json", "b.json", output=output)

    assert Path(result["artifacts"]["json"]).exists()
    assert Path(result["artifacts"]["txt"]).exists()
    assert "markdown" not in result["artifacts"]
    assert result["verdict"]["status"] == "no regression"
    assert other.read_text(encoding="utf8") == "A different document"
    assert "Compare Markdown unavailable" in capsys.readouterr().err
