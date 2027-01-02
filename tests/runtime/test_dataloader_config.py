"""Resolved DataLoader settings, from the first fetch to the summary block."""

import sqlite3

import pytest

torch = pytest.importorskip("torch")

from torch.utils.data import (  # noqa: E402
    BatchSampler,
    DataLoader,
    IterableDataset,
    SequentialSampler,
    TensorDataset,
)

from traceml_ai.aggregator.sqlite_writers import (  # noqa: E402
    dataloader_config as projection,
)
from traceml_ai.instrumentation import step_events  # noqa: E402
from traceml_ai.instrumentation.patches import (  # noqa: E402
    dataloader_patch,
)
from traceml_ai.instrumentation.patches.dataloader_patch import (  # noqa: E402
    _DL_TLS,
    dataloader_timing_scope,
    patch_dataloader,
    suppress_dataloader_timing,
)
from traceml_ai.reporting.dataloader_config import (  # noqa: E402
    read_dataloader_config as read_summary_block,
)
from traceml_ai.runtime.arming import (  # noqa: E402
    _set_tracing_armed,
    is_tracing_armed,
)
from traceml_ai.runtime.dataloader_config_state import (  # noqa: E402
    MAX_CONFIGS,
    pop_dataloader_config_record,
    publish_dataloader_config,
    read_dataloader_config,
    reset_dataloader_config_state,
)
from traceml_ai.runtime.state import (  # noqa: E402
    configure_trace_recording,
    mark_trace_step_flushed,
    reset_trace_session_state,
)
from traceml_ai.samplers.dataloader_config_sampler import (  # noqa: E402
    DataLoaderConfigSampler,
)
from traceml_ai.sdk.instrumentation import trace_step  # noqa: E402
from traceml_ai.telemetry.envelope import (  # noqa: E402
    normalize_telemetry_envelope,
)


@pytest.fixture(autouse=True)
def _armed_and_clean(monkeypatch):
    monkeypatch.delenv("TRACEML_DISABLED", raising=False)
    monkeypatch.setattr(
        _DL_TLS, "_traceml_dl_require_scope", False, raising=False
    )
    monkeypatch.setattr(
        step_events, "_ACTIVE_STEP_CAPTURE", step_events.StepCapture()
    )
    previous = is_tracing_armed()
    patch_dataloader()
    _set_tracing_armed(True)
    configure_trace_recording(max_steps=None)
    reset_trace_session_state()
    reset_dataloader_config_state()
    yield
    step_events.drain_step_time_batches()
    step_events.drain_step_memory_events()
    reset_dataloader_config_state()
    configure_trace_recording(max_steps=None)
    reset_trace_session_state()
    _set_tracing_armed(previous)


def _loader(batch_size: int = 1, n: int = 4, **kwargs) -> DataLoader:
    dataset = TensorDataset(torch.arange(n))
    return DataLoader(dataset, batch_size=batch_size, **kwargs)


def _step() -> None:
    with trace_step(torch.nn.Linear(1, 1)):
        pass


def _train(loader) -> None:
    for _ in loader:
        _step()


def _captured() -> list[dict]:
    rows = []
    while (row := pop_dataloader_config_record()) is not None:
        rows.append(row)
    return rows


def _batch_sizes() -> list:
    return [row["batch_size"] for row in _captured()]


def test_reads_resolved_settings():
    loader = _loader(
        8,
        num_workers=2,
        persistent_workers=True,
        prefetch_factor=3,
        pin_memory=True,
        shuffle=True,
    )

    assert read_dataloader_config(loader) == {
        "batch_size": 8,
        "num_workers": 2,
        "pin_memory": True,
        "persistent_workers": True,
        "prefetch_factor": 3,
        "sampler_type": "RandomSampler",
        "batch_sampler_type": "BatchSampler",
    }


def test_batch_size_comes_from_a_custom_batch_sampler():
    dataset = TensorDataset(torch.arange(6))
    sampler = BatchSampler(SequentialSampler(dataset), 3, drop_last=False)

    config = read_dataloader_config(DataLoader(dataset, batch_sampler=sampler))
    opaque = read_dataloader_config(
        DataLoader(dataset, batch_sampler=[[0, 1], [2]])
    )

    assert config["batch_size"] == 3
    assert opaque["batch_size"] is None
    assert opaque["batch_sampler_type"] == "list"


def test_unreadable_settings_are_unknown():
    class Hostile:
        num_workers = 4
        pin_memory = "yes"

        @property
        def batch_size(self):
            raise RuntimeError("no batch size")

    config = read_dataloader_config(Hostile())

    assert config.pop("num_workers") == 4
    assert set(config.values()) == {None}


def test_epochs_of_one_loader_give_one_row():
    loader = _loader()
    for _ in range(3):
        _train(loader)

    (row,) = _captured()
    assert (row["seq"], row["step_at_capture"]) == (0, 1)


def test_distinct_training_loaders_each_give_a_row():
    _train(_loader(1))
    _train(_loader(2))

    assert _batch_sizes() == [1, 2]


def test_loaders_zipped_into_one_step_are_both_captured():
    for _ in zip(_loader(1), _loader(2, n=8)):
        _step()

    assert _batch_sizes() == [1, 2]


def test_iterable_dataset_is_captured():
    class Stream(IterableDataset):
        def __iter__(self):
            return iter(range(4))

    _train(DataLoader(Stream(), batch_size=2))

    assert _batch_sizes() == [2]


def test_validation_loaders_are_not_captured():
    for _ in _loader(2):
        pass
    _train(_loader(1))
    with torch.no_grad():
        next(iter(_loader(2)))
    with suppress_dataloader_timing():
        next(iter(_loader(2)))
    with dataloader_timing_scope(lambda: False):
        next(iter(_loader(2)))
    _step()

    assert _batch_sizes() == [1]


def test_loader_consumed_inside_one_step_is_captured():
    with trace_step(torch.nn.Linear(1, 1)):
        for _ in _loader(2):
            pass

    assert _batch_sizes() == [2]


def test_framework_scope_keeps_a_loader_that_ran_out_before_the_step():
    with dataloader_timing_scope(lambda: True):
        list(_loader(4))
        _step()

    assert _batch_sizes() == [4]


def test_failed_fetch_is_not_captured():
    class Broken(torch.utils.data.Dataset):
        def __len__(self):
            return 2

        def __getitem__(self, index):
            raise ValueError("bad sample")

    with pytest.raises(ValueError, match="bad sample"):
        next(iter(DataLoader(Broken())))
    _step()

    assert _captured() == []


def test_failed_step_is_captured_by_the_next_completed_one():
    batches = iter(_loader())
    next(batches)
    with pytest.raises(RuntimeError):
        with trace_step(torch.nn.Linear(1, 1)):
            raise RuntimeError("step failed")
    assert _captured() == []

    next(batches)
    _step()
    assert _batch_sizes() == [1]


def test_nothing_is_captured_once_recording_stops():
    configure_trace_recording(max_steps=1)
    mark_trace_step_flushed(1)
    _train(_loader())

    assert _captured() == []


def test_capture_failure_keeps_the_batch(monkeypatch):
    def boom(loader):
        raise RuntimeError("capture failed")

    monkeypatch.setattr(dataloader_patch, "read_dataloader_config", boom)

    assert len(list(_loader(1, n=4))) == 4


def test_number_of_configs_is_capped():
    for size in range(MAX_CONFIGS + 3):
        publish_dataloader_config({"batch_size": size}, step=1)

    assert _batch_sizes() == list(range(MAX_CONFIGS))


def _write(conn, rank: int, rows: list[dict]) -> None:
    envelope = normalize_telemetry_envelope(
        {
            "rank": rank,
            "sampler": projection.SAMPLER_NAME,
            "tables": {projection.TABLE_NAME: rows},
        }
    )
    projection.insert_rows(conn, projection.build_rows(envelope, 1))


def test_sampler_rows_reach_the_summary_grouped_by_rank():
    publish_dataloader_config(read_dataloader_config(_loader(4)), step=1)
    publish_dataloader_config(read_dataloader_config(_loader(8)), step=5)
    sampler = DataLoaderConfigSampler()
    sampler.sample()
    rows = list(sampler.db.get_table("DataLoaderConfigTable"))

    with sqlite3.connect(":memory:") as conn:
        projection.init_schema(conn)
        assert read_summary_block(conn) == {
            "status": "not_observed",
            "ranks": {},
        }
        _write(conn, 0, rows)
        _write(conn, 1, rows[:1])
        block = read_summary_block(conn)
        early = read_summary_block(conn, through_step=4)

    assert block["status"] == "captured"
    assert [c["batch_size"] for c in block["ranks"]["0"]] == [4, 8]
    assert block["ranks"]["1"] == block["ranks"]["0"][:1]
    assert block["ranks"]["0"][0]["pin_memory"] is False
    assert [c["batch_size"] for c in early["ranks"]["0"]] == [4]


def test_missing_table_is_unavailable():
    with sqlite3.connect(":memory:") as conn:
        assert read_summary_block(conn)["status"] == "unavailable"
