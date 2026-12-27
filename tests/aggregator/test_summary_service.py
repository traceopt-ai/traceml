import json
import threading

import pytest

from tests.sqlite_fixtures import summary_database
from traceml_ai.aggregator import summary_service
from traceml_ai.aggregator.summary_service import FinalSummaryService
from traceml_ai.aggregator.trace_aggregator import TraceMLAggregator
from traceml_ai.runtime.settings import TraceMLSettings
from traceml_ai.sdk.protocol import (
    get_final_summary_json_path,
    get_final_summary_request_path,
    get_final_summary_response_path,
    get_step_summary_json_path,
    load_json_or_none,
)
from traceml_ai.utils.atomic_io import write_json_atomic


class _Logger:
    def exception(self, *args, **kwargs):
        return None


def test_existing_final_summary_skips_generation(monkeypatch, tmp_path):
    calls = []
    get_final_summary_json_path(tmp_path).write_text(
        json.dumps({"schema_version": "1"}),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        summary_service,
        "generate_summary",
        lambda *args, **kwargs: calls.append("generate"),
    )

    service = FinalSummaryService(
        logger=_Logger(),
        session_root=tmp_path,
        db_path="db",
        flush_history=lambda timeout: calls.append("flush") or True,
    )

    service._handle_request(request_id="request-1")

    response = load_json_or_none(get_final_summary_response_path(tmp_path))
    assert response["status"] == "ok"
    assert calls == []


def test_first_summary_generation_settles_before_generate(
    monkeypatch,
    tmp_path,
):
    calls = []

    def fake_generate(*args, **kwargs):
        calls.append("generate")
        get_final_summary_json_path(tmp_path).write_text(
            json.dumps({"schema_version": "1"}),
            encoding="utf-8",
        )

    monkeypatch.setattr(summary_service, "generate_summary", fake_generate)

    service = FinalSummaryService(
        logger=_Logger(),
        session_root=tmp_path,
        db_path="db",
        flush_history=lambda timeout: calls.append("flush") or True,
        settle_telemetry=lambda timeout: calls.append("settle") or True,
    )

    service._handle_request(request_id="request-1")

    response = load_json_or_none(get_final_summary_response_path(tmp_path))
    assert response["status"] == "ok"
    assert calls == ["settle", "generate"]


def test_failed_settle_returns_error(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(
        summary_service,
        "generate_summary",
        lambda *args, **kwargs: calls.append("generate"),
    )

    service = FinalSummaryService(
        logger=_Logger(),
        session_root=tmp_path,
        db_path="db",
        flush_history=lambda timeout: True,
        settle_telemetry=lambda timeout: False,
    )

    service._handle_request(request_id="request-1")

    response = load_json_or_none(get_final_summary_response_path(tmp_path))
    assert response["status"] == "error"
    assert "settle" in response["error"]
    assert calls == []


def _counting_service(monkeypatch, tmp_path, *, summary_finalized):
    calls = []

    def fake_generate(*args, **kwargs):
        calls.append("generate")
        get_final_summary_json_path(tmp_path).write_text(
            json.dumps({"schema_version": "1"}),
            encoding="utf-8",
        )

    monkeypatch.setattr(summary_service, "generate_summary", fake_generate)
    service = FinalSummaryService(
        logger=_Logger(),
        session_root=tmp_path,
        db_path="db",
        flush_history=lambda timeout: True,
        settle_telemetry=lambda timeout: calls.append("settle") or True,
        summary_finalized=summary_finalized,
    )
    return service, calls


def test_existing_summary_regenerates_until_the_final_one_is_written(
    monkeypatch,
    tmp_path,
):
    finalized = [False]
    service, calls = _counting_service(
        monkeypatch, tmp_path, summary_finalized=lambda: finalized[0]
    )

    service._handle_request(request_id="request-1")
    assert get_final_summary_json_path(tmp_path).is_file()
    # Every rank may have finished by now; only the end-of-run report
    # makes the artifact final.
    service._handle_request(request_id="request-2")
    assert calls == ["settle", "generate", "settle", "generate"]

    finalized[0] = True
    service._handle_request(request_id="request-3")

    response = load_json_or_none(get_final_summary_response_path(tmp_path))
    assert response["status"] == "ok"
    assert response["request_id"] == "request-3"
    assert calls == ["settle", "generate", "settle", "generate"]


def _raise_generation(*args, **kwargs):
    raise RuntimeError("generation boom")


@pytest.mark.parametrize(
    ("settle_ok", "generate", "reason"),
    [
        (False, None, "settle"),
        (True, _raise_generation, "generation boom"),
    ],
)
def test_failed_refresh_answers_with_existing_summary_and_warning(
    monkeypatch,
    tmp_path,
    settle_ok,
    generate,
    reason,
):
    get_final_summary_json_path(tmp_path).write_text(
        json.dumps({"schema_version": "1"}),
        encoding="utf-8",
    )
    calls = []
    monkeypatch.setattr(
        summary_service,
        "generate_summary",
        generate or (lambda *args, **kwargs: calls.append("generate")),
    )
    service = FinalSummaryService(
        logger=_Logger(),
        session_root=tmp_path,
        db_path="db",
        flush_history=lambda timeout: True,
        settle_telemetry=lambda timeout: settle_ok,
        summary_finalized=lambda: False,
    )

    service._handle_request(request_id="request-1")

    response = load_json_or_none(get_final_summary_response_path(tmp_path))
    assert response["status"] == "ok"
    assert response["request_id"] == "request-1"
    assert response["summary_json_path"] == str(
        get_final_summary_json_path(tmp_path)
    )
    assert reason in response["warning"]
    assert calls == []


def test_step_request_writes_its_own_artifact(monkeypatch, tmp_path):
    """A finished run keeps its report when one step is asked about."""
    seen = {}

    def fake_build(db_path, **kwargs):
        seen.update(kwargs)
        return {"step_coverage": {"requested_step": kwargs["through_step"]}}

    monkeypatch.setattr(summary_service, "build_summary_payload", fake_build)
    canonical = get_final_summary_json_path(tmp_path)
    canonical.write_text(json.dumps({"schema_version": "final"}))
    write_json_atomic(
        get_final_summary_request_path(tmp_path),
        {"request_id": "request-1", "through_step": 400},
    )
    service = FinalSummaryService(
        logger=_Logger(),
        session_root=tmp_path,
        db_path="db",
        flush_history=lambda timeout: True,
        summary_finalized=lambda: True,
        expected_world_size=4,
    )

    service.poll()

    response = load_json_or_none(get_final_summary_response_path(tmp_path))
    assert response["status"] == "ok"
    assert response["summary_json_path"].endswith(
        "final_summary_step_400.json"
    )
    assert load_json_or_none(response["summary_json_path"]) == {
        "step_coverage": {"requested_step": 400}
    }
    assert seen["expected_world_size"] == 4
    assert load_json_or_none(canonical) == {"schema_version": "final"}


def test_step_report_expects_every_launched_rank(tmp_path):
    """No rank has reported, so only the launch settings know the count."""
    db_path = tmp_path / "telemetry.db"
    with summary_database(db_path):
        pass
    aggregator = TraceMLAggregator(
        logger=_Logger(),
        stop_event=threading.Event(),
        settings=TraceMLSettings(
            mode="summary",
            logs_dir=str(tmp_path),
            session_id="run",
            db_path=str(db_path),
            expected_world_size=3,
        ),
    )
    session_root = tmp_path / "run"
    write_json_atomic(
        get_final_summary_request_path(session_root),
        {"request_id": "request-1", "through_step": 400},
    )

    aggregator._summary_service.poll()

    report = load_json_or_none(get_step_summary_json_path(session_root, 400))
    assert report["step_coverage"]["expected_ranks"] == 3


def test_failed_step_request_reports_the_error(monkeypatch, tmp_path):
    service = FinalSummaryService(
        logger=_Logger(),
        session_root=tmp_path,
        db_path="db",
        flush_history=lambda timeout: False,
    )

    service._handle_request(request_id="request-1", through_step=400)

    response = load_json_or_none(get_final_summary_response_path(tmp_path))
    assert response["status"] == "error"
    assert "settle" in response["error"]


def test_unwritten_step_response_is_retried_without_a_rebuild(
    monkeypatch, tmp_path
):
    builds = []

    def fake_build(db_path, **kwargs):
        builds.append(kwargs["through_step"])
        return {}

    monkeypatch.setattr(summary_service, "build_summary_payload", fake_build)
    response_path = get_final_summary_response_path(tmp_path)
    failures = [OSError("busy"), OSError("busy")]

    def flaky_write(path, payload):
        if path == response_path and failures:
            raise failures.pop()
        write_json_atomic(path, payload)

    monkeypatch.setattr(summary_service, "write_json_atomic", flaky_write)
    write_json_atomic(
        get_final_summary_request_path(tmp_path),
        {"request_id": "request-1", "through_step": 400},
    )
    service = FinalSummaryService(
        logger=_Logger(),
        session_root=tmp_path,
        db_path="db",
        flush_history=lambda timeout: True,
    )

    for _ in range(2):
        with pytest.raises(OSError):
            service.poll()
    service.poll()
    service.poll()

    assert load_json_or_none(response_path)["status"] == "ok"
    assert builds == [400]
