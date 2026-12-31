"""Tests for the Markdown compare renderer and its command wiring."""

from __future__ import annotations

import copy
import json
import os
import re
import threading
from pathlib import Path
from typing import Any

import pytest

from tests.reporting.compare.test_compare import _build_compare, _ci_payload
from traceml_ai.reporting.compare import command as compare_command
from traceml_ai.reporting.compare import markdown as compare_markdown
from traceml_ai.reporting.compare.command import compare_summaries
from traceml_ai.reporting.compare.markdown import build_compare_markdown
from traceml_ai.reporting.compare.policy import build_step_time_ci_policy
from traceml_ai.reporting.compare.render import build_compare_text
from traceml_ai.reporting.compare.sections.base import numeric_metric


def _numeric_metric(
    key: str,
    label: str,
    unit: str,
    lhs: Any,
    rhs: Any,
    *,
    delta_unit: str | None = None,
) -> dict[str, Any]:
    return numeric_metric(
        key=key,
        label=label,
        unit=unit,
        lhs=lhs,
        rhs=rhs,
        direction="higher_is_worse",
        delta_unit=delta_unit,
    ).to_dict()


def _plain(markdown: str) -> str:
    """Drop the escapes, as a Markdown viewer does."""
    return re.sub(r"\\(.)", r"\1", markdown)


def _markdown_table_rows(markdown: str) -> list[str]:
    return [
        " ".join(line.replace("|", " ").split())
        for line in _plain(markdown).splitlines()
        if line.startswith("| ")
        and not line.startswith(("| Metric |", "| --- |"))
    ]


def _text_table_rows(text: str) -> list[str]:
    rows = []
    in_table = False
    for line in text.splitlines():
        cells = line.strip("|").split()
        if cells == ["Metric", "A", "B", "Delta"]:
            in_table = True
        elif not cells or line.startswith("+"):
            in_table = False
        elif in_table:
            rows.append(" ".join(cells))
    return rows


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
                    "compute_ms": _numeric_metric(
                        "compute_ms", "Compute", "ms", 50.0, 40.0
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
            "status": "EQUIVALENT",
            "why": "Primary training signals stayed stable.",
            "action": "No immediate action is required.",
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
        "| GPU Step Time | 100.0 ms | 120.0 ms | +20.0 ms (+20.0%) |"
        in markdown
    )
    assert "| Compute | 50.0 ms | 40.0 ms | -10.0 ms (-20.0%) |" in markdown
    assert (
        "| Peak reserved | 10.0 GiB | 12.0 GiB | +2.00 GiB (+20.0%) |"
        in markdown
    )
    assert "| Memory skew | 10.0% | 11.2% | +1.2 pp |" in markdown
    assert "## Step Time (GPU comparison clock)" in markdown


def test_tables_hold_the_rows_of_the_text_report() -> None:
    lhs = _ci_payload()
    rhs = _ci_payload()
    rhs["step_time"]["diagnosis"]["status"] = "INPUT-BOUND"
    rhs["step_time"]["global"]["average"]["total_step_ms"] = 330.0
    for summary, peak in ((lhs, 2.0 * 1024**2), (rhs, 6.0 * 1024**2)):
        memory = summary["step_memory"]["global"]
        memory["worst"]["peak_reserved_bytes"]["value"] = peak
        memory["median"]["peak_reserved_bytes"]["value"] = peak
    payload = _build_compare(lhs, rhs)

    rows = _markdown_table_rows(build_compare_markdown(payload))

    assert rows == _text_table_rows(build_compare_text(payload))
    assert "CPU Step Time 300.0 ms 330.0 ms +30.0 ms (+10.0%)" in rows
    assert "Peak reserved 2.00 MiB 6.00 MiB +4.00 MiB (+200.0%)" in rows


def test_rows_do_not_call_an_equivalent_pair_a_regression() -> None:
    lhs = _ci_payload()
    rhs = _ci_payload()
    lhs["step_time"]["global"]["average"]["total_step_ms"] = 100.0
    rhs["step_time"]["global"]["average"]["total_step_ms"] = 101.0
    payload = _build_compare(lhs, rhs)

    markdown = build_compare_markdown(payload)

    assert payload["verdict"]["status"] == "EQUIVALENT"
    assert "| CPU Step Time | 100.0 ms | 101.0 ms | +1.0 ms" in markdown
    assert "regression" not in markdown.lower()


def test_section_diagnosis_change_is_shown() -> None:
    payload = _payload()
    payload["sections"]["step_time"]["diagnosis"] = {
        "lhs": "BALANCED",
        "rhs": "INPUT-BOUND",
        "changed": True,
    }
    markdown = _plain(build_compare_markdown(payload))
    assert (
        "## Step Time (GPU comparison clock)\n\n"
        "**Step time diagnosis**: BALANCED -> INPUT-BOUND (changed)\n\n"
        "| Metric | Run A | Run B | Delta (A → B) |\n"
    ) in markdown


def test_section_diagnoses_match_the_text_report() -> None:
    lhs = _ci_payload()
    rhs = _ci_payload()
    rhs["step_memory"]["diagnosis"]["status"] = "MEMORY CREEP"
    lhs["system"]["diagnosis"] = {"status": "NORMAL"}
    payload = _build_compare(lhs, rhs)

    markdown = _plain(build_compare_markdown(payload))
    lines = [
        line.replace("**", "")
        for line in markdown.splitlines()
        if " diagnosis**: " in line
    ]

    assert lines == [
        "Step time diagnosis: BALANCED -> BALANCED (same)",
        "Step memory diagnosis: BALANCED -> MEMORY CREEP (changed)",
        "Process diagnosis: n/a -> n/a (same)",
        "System diagnosis: NORMAL -> n/a (changed)",
    ]
    text = build_compare_text(payload)
    assert all(line in text for line in lines)


def test_section_without_rows_shows_its_diagnosis_and_no_table() -> None:
    lhs = _ci_payload()
    rhs = _ci_payload()
    for summary in (lhs, rhs):
        summary["step_memory"] = {"diagnosis": {"status": "NO GPU"}}
    payload = _build_compare(lhs, rhs)

    sections = _plain(build_compare_markdown(payload)).split("\n## ")

    step_memory = next(s for s in sections if s.startswith("Step Memory"))
    assert step_memory.splitlines() == [
        "Step Memory",
        "",
        "**Step memory diagnosis**: NO GPU -> NO GPU (same)",
    ]


def test_unavailable_section_renders_not_available_line() -> None:
    payload = _payload()
    payload["sections"] = {
        "step_memory": {"available": False, "metrics": {}},
    }
    markdown = build_compare_markdown(payload)
    assert "## Step Memory" in markdown
    assert "_Not available for this comparison._" in markdown
    assert "| Metric | Run A | Run B | Delta (A → B) |" not in markdown


def test_warnings_are_rendered() -> None:
    payload = _payload()
    payload["warnings"] = [
        "Summary schema versions differ: A uses 1.6, B uses 1.7."
    ]
    markdown = build_compare_markdown(payload)
    assert "## Warnings" in markdown
    assert (
        r"- Summary schema versions differ\: A uses 1.6, B uses 1.7."
        in markdown
    )


def test_verdict_comes_first_with_status_why_and_action() -> None:
    lhs = _ci_payload()
    rhs = _ci_payload()
    rhs["step_time"]["global"]["average"]["total_step_ms"] = 330.0
    payload = _build_compare(lhs, rhs)
    payload["warnings"] = ["Summary schema versions differ."]

    sections = _plain(build_compare_markdown(payload)).split("\n## ")

    assert sections[1].splitlines() == [
        "Verdict",
        "",
        "- **Status**: REGRESSION",
        "- **Why**: CPU Step Time increased by 10.0%.",
        "- **Action**: Inspect the changed section before drawing strong "
        "conclusions.",
    ]


def test_verdict_block_is_always_included() -> None:
    payload = _payload()
    payload["verdict"] = {}
    markdown = build_compare_markdown(payload)
    assert "## Verdict" in markdown
    assert "- **Status**: INCONCLUSIVE" in markdown


def test_ci_policy_renders_only_when_present() -> None:
    lhs = _ci_payload()
    rhs = _ci_payload()
    rhs["step_time"]["global"]["average"]["total_step_ms"] = 330.0
    payload = _build_compare(lhs, rhs)
    assert "## CI Policy" not in build_compare_markdown(payload)

    payload["ci_policy"] = build_step_time_ci_policy(
        lhs_payload=lhs,
        rhs_payload=rhs,
        compare_payload=payload,
        threshold="5",
    )
    markdown = _plain(build_compare_markdown(payload))
    assert "## CI Policy" in markdown
    assert "- Result: SLOWER_IN_THIS_PAIR" in markdown
    assert "- Threshold: 5.0% maximum Step Time regression" in markdown
    assert (
        "- Evidence: CPU Step Time 300.0 ms -> 330.0 ms (+10.0%)" in markdown
    )


def test_blocks_follow_the_order_of_the_text_report() -> None:
    lhs = _ci_payload()
    rhs = _ci_payload()
    payload = _build_compare(lhs, rhs)
    payload["warnings"] = ["Summary schema versions differ."]

    def headings() -> list[str]:
        markdown = build_compare_markdown(payload)
        return re.findall(r"^## (.+)$", markdown, flags=re.MULTILINE)

    sections = [
        "Step Time (CPU comparison clock)",
        "Step Memory",
        "Process",
        "System",
    ]
    assert headings() == ["Verdict", *sections, "Warnings"]

    payload["ci_policy"] = build_step_time_ci_policy(
        lhs_payload=lhs,
        rhs_payload=rhs,
        compare_payload=payload,
        threshold="5",
    )
    assert headings() == ["Verdict", "CI Policy", *sections, "Warnings"]

    # The text report prints the warnings under "Notes".
    text = build_compare_text(payload)
    blocks = ["Verdict:", "CI Policy", *sections, "Notes"]
    order = [text.index(block) for block in blocks]
    assert order == sorted(order)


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
    payload["sections"]["step_memory"]["metrics"]["peak_reserved_bytes"] = (
        _numeric_metric(
            "peak_reserved_bytes", "Peak reserved", "gb", 10.0, None
        )
    )
    markdown = build_compare_markdown(payload)
    assert "| Peak reserved | 10.0 GiB | n/a | n/a |" in markdown


def test_warning_renders_summary_text_literally():
    payload = _payload()
    payload["warnings"] = ["Version [click](example) <b>markup</b>"]
    markdown = build_compare_markdown(payload)
    assert r"\[click\](example) \<b\>markup\</b\>" in markdown


def test_table_cell_text_cannot_add_columns_or_lines() -> None:
    payload = _payload()
    metrics = payload["sections"]["step_time"]["metrics"]
    metrics["compute_ms"]["label"] = "Compute | GPU\n## Verdict"
    markdown = build_compare_markdown(payload)
    assert (
        r"| Compute \| GPU \#\# Verdict | 50.0 ms | 40.0 ms "
        "| -10.0 ms (-20.0%) |"
    ) in markdown.splitlines()


@pytest.mark.parametrize(
    ("status", "shown"),
    [
        ("BALANCED\n## Verdict", r"BALANCED \#\# Verdict"),
        ("BALANCED\n\n- item", "BALANCED  - item"),
        ("BALANCED\r\n| a | b |", r"BALANCED \| a \| b \|"),
        ("BALANCED\u2028<!-- note", r"BALANCED \<\!-- note"),
    ],
)
def test_diagnosis_text_stays_on_its_own_line(status, shown) -> None:
    payload = _payload()
    payload["sections"]["step_time"]["diagnosis"] = {
        "lhs": "INPUT | BOUND",
        "rhs": status,
        "changed": True,
    }
    markdown = build_compare_markdown(payload)
    assert (
        rf"**Step time diagnosis**: INPUT \| BOUND -\> {shown} (changed)"
    ) in markdown.splitlines()


def test_section_notes_are_rendered_below_their_table() -> None:
    lhs = _ci_payload()
    rhs = _ci_payload()
    rhs["step_time"]["global"]["window"]["diagnosis_clock"] = "gpu"
    payload = _build_compare(lhs, rhs)

    sections = _plain(build_compare_markdown(payload)).split("\n## ")

    step_time = next(s for s in sections if s.startswith("Step Time"))
    assert step_time.rstrip().endswith(
        "|\n\n- Selected-clock phase metrics are unavailable because their "
        "clocks differ or are missing (A: cpu, B: gpu)."
    )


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
    assert result["verdict"]["status"] == "EQUIVALENT"
    assert other.read_text(encoding="utf8") == "A different document"
    assert "Compare Markdown unavailable" in capsys.readouterr().err


def _write_summaries(tmp_path: Path) -> tuple[Path, Path]:
    paths = (tmp_path / "reference.json", tmp_path / "candidate.json")
    for path in paths:
        path.write_text(json.dumps(_ci_payload()), encoding="utf-8")
    return paths


def _earlier_report(output: Path) -> Path:
    path = output.with_suffix(".md")
    path.write_text(
        build_compare_markdown(_payload()) + "earlier\n", encoding="utf-8"
    )
    return path


def test_rerun_replaces_the_earlier_report(tmp_path) -> None:
    output = tmp_path / "result"
    report = _earlier_report(output)

    result = compare_summaries(*_write_summaries(tmp_path), output=output)

    assert result["artifacts"]["markdown"] == str(report)
    markdown = report.read_text(encoding="utf-8")
    assert "earlier" not in markdown
    assert "- **Run A**: reference" in markdown


def test_failed_text_write_keeps_the_earlier_report(tmp_path) -> None:
    output = tmp_path / "result"
    before = _earlier_report(output).read_text(encoding="utf-8")
    output.with_suffix(".txt").mkdir()

    with pytest.raises(OSError):
        compare_summaries(*_write_summaries(tmp_path), output=output)

    after = output.with_suffix(".md").read_text(encoding="utf-8")
    assert after == before


def test_failed_markdown_write_keeps_the_earlier_report(
    tmp_path, monkeypatch, capsys
) -> None:
    output = tmp_path / "result"
    before = _earlier_report(output).read_text(encoding="utf-8")

    def fail(path, text):
        raise OSError("disk full")

    monkeypatch.setattr(compare_markdown, "write_text_atomic", fail)

    result = compare_summaries(*_write_summaries(tmp_path), output=output)

    after = output.with_suffix(".md").read_text(encoding="utf-8")
    assert after == before
    assert "markdown" not in result["artifacts"]
    assert output.with_suffix(".json").is_file()
    assert output.with_suffix(".txt").is_file()
    assert (
        "[TraceML] Compare Markdown unavailable: disk full"
        in capsys.readouterr().err
    )


def test_markdown_formatting_error_keeps_json_and_text(
    tmp_path, monkeypatch, capsys
) -> None:
    def fail(payload):
        raise ValueError("bad payload")

    monkeypatch.setattr(compare_command, "build_compare_markdown", fail)
    output = tmp_path / "result"

    result = compare_summaries(*_write_summaries(tmp_path), output=output)

    assert "markdown" not in result["artifacts"]
    assert output.with_suffix(".json").is_file()
    assert output.with_suffix(".txt").is_file()
    assert (
        "[TraceML] Compare Markdown unavailable: bad payload"
        in capsys.readouterr().err
    )


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_named_pipe_does_not_block_compare(tmp_path, capsys) -> None:
    output = tmp_path / "result"
    os.mkfifo(output.with_suffix(".md"))
    results = []
    # Opening a pipe with no writer waits forever, so a daemon thread turns
    # that hang into a failed assertion.
    worker = threading.Thread(
        target=lambda paths: results.append(
            compare_summaries(*paths, output=output)
        ),
        args=(_write_summaries(tmp_path),),
        daemon=True,
    )
    worker.start()
    worker.join(timeout=10)

    assert results, "compare is still waiting on the named pipe"
    assert "markdown" not in results[0]["artifacts"]
    assert output.with_suffix(".json").is_file()
    assert output.with_suffix(".txt").is_file()
    assert "not a regular file" in capsys.readouterr().err


@pytest.mark.parametrize("suffix", ["json", "txt", "md", "MD"])
def test_output_with_an_artifact_suffix_names_the_same_files(
    tmp_path, suffix
) -> None:
    summaries = _write_summaries(tmp_path)
    folder = tmp_path / "reports"

    compare_summaries(*summaries, output=folder / f"report.{suffix}")

    assert sorted(path.name for path in folder.iterdir()) == [
        "report.json",
        "report.md",
        "report.txt",
    ]
