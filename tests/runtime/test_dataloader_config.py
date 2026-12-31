# Copyright 2026 OptAI UG (haftungsbeschraenkt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for runtime DataLoader configuration capture and projection."""

from __future__ import annotations

import sqlite3
import unittest
from types import SimpleNamespace

from traceml_ai.aggregator.sqlite_writers import dataloader_config as writer
from traceml_ai.runtime.dataloader_config import (
    extract_dataloader_config,
    fingerprint_dataloader_config,
)
from traceml_ai.runtime.dataloader_config_state import (
    MAX_DISTINCT_CONFIGS,
    OVERFLOW_FINGERPRINT,
    has_dataloader_config,
    pop_dataloader_config_record,
    publish_dataloader_config,
    reset_dataloader_config_state,
)
from traceml_ai.telemetry.envelope import normalize_telemetry_envelope


class _FakeDataset:
    def __init__(self, size: int) -> None:
        self._size = size

    def __len__(self) -> int:
        return self._size


class IterableDataset:
    """Stand-in matching torch's IterableDataset class name."""


class _FakeIterableDataset(IterableDataset):
    def __len__(self) -> int:
        raise TypeError("iterable dataset has no len")


class _FakeBatchSampler:
    def __init__(self, batch_size: int) -> None:
        self.batch_size = batch_size


class _FakeSampler:
    pass


class _RaisingLoader:
    batch_size = 16
    num_workers = 4

    @property
    def pin_memory(self) -> bool:
        raise RuntimeError("boom")

    @property
    def dataset(self):
        return _FakeDataset(10)


class TestDataLoaderConfigExtraction(unittest.TestCase):
    def test_map_style_loader_num_workers_zero(self) -> None:
        loader = SimpleNamespace(
            batch_size=64,
            num_workers=0,
            pin_memory=False,
            pin_memory_device="",
            persistent_workers=False,
            prefetch_factor=2,
            drop_last=False,
            timeout=0.0,
            multiprocessing_context=None,
            sampler=_FakeSampler(),
            batch_sampler=_FakeBatchSampler(64),
            dataset=_FakeDataset(1000),
            collate_fn=None,
            worker_init_fn=None,
        )
        info = extract_dataloader_config(loader)
        self.assertEqual(info.batch_size, 64)
        self.assertEqual(info.num_workers, 0)
        self.assertIsNone(info.prefetch_factor)
        self.assertEqual(info.sampler_type, "_FakeSampler")
        self.assertEqual(info.batch_sampler_type, "_FakeBatchSampler")
        self.assertEqual(info.dataset_type, "_FakeDataset")
        self.assertEqual(info.dataset_len, 1000)
        self.assertFalse(info.is_iterable_dataset)
        self.assertFalse(info.has_worker_init_fn)

    def test_custom_batch_sampler_and_workers(self) -> None:
        def my_collate(batch):
            return batch

        def my_worker_init(worker_id):
            return worker_id

        loader = SimpleNamespace(
            batch_size=None,
            num_workers=4,
            pin_memory=True,
            pin_memory_device="cuda",
            persistent_workers=True,
            prefetch_factor=3,
            drop_last=True,
            timeout=10.0,
            multiprocessing_context="spawn",
            sampler=_FakeSampler(),
            batch_sampler=_FakeBatchSampler(32),
            dataset=_FakeDataset(512),
            collate_fn=my_collate,
            worker_init_fn=my_worker_init,
        )
        info = extract_dataloader_config(loader)
        self.assertEqual(info.batch_size, 32)
        self.assertEqual(info.num_workers, 4)
        self.assertEqual(info.prefetch_factor, 3)
        self.assertTrue(info.pin_memory)
        self.assertEqual(info.pin_memory_device, "cuda")
        self.assertTrue(info.persistent_workers)
        self.assertEqual(info.multiprocessing_context, "spawn")
        self.assertTrue(info.custom_collate_fn)
        self.assertTrue(info.has_worker_init_fn)

    def test_iterable_dataset_has_null_len(self) -> None:
        loader = SimpleNamespace(
            batch_size=8,
            num_workers=0,
            dataset=_FakeIterableDataset(),
        )
        info = extract_dataloader_config(loader)
        self.assertTrue(info.is_iterable_dataset)
        self.assertIsNone(info.dataset_len)

    def test_raising_attribute_becomes_none(self) -> None:
        info = extract_dataloader_config(_RaisingLoader())
        self.assertEqual(info.batch_size, 16)
        self.assertEqual(info.num_workers, 4)
        self.assertIsNone(info.pin_memory)
        self.assertEqual(info.dataset_len, 10)

    def test_fingerprint_is_stable(self) -> None:
        loader = SimpleNamespace(batch_size=32, num_workers=2)
        info1 = extract_dataloader_config(loader)
        info2 = extract_dataloader_config(loader)
        self.assertEqual(
            fingerprint_dataloader_config(info1),
            fingerprint_dataloader_config(info2),
        )


class TestDataLoaderConfigState(unittest.TestCase):
    def setUp(self) -> None:
        reset_dataloader_config_state()

    def tearDown(self) -> None:
        reset_dataloader_config_state()

    def test_dedupes_identical_configs_and_increments_index(self) -> None:
        a = extract_dataloader_config(SimpleNamespace(batch_size=32, num_workers=0))
        b = extract_dataloader_config(SimpleNamespace(batch_size=64, num_workers=2))

        self.assertTrue(publish_dataloader_config(a, step_at_capture=0))
        self.assertFalse(publish_dataloader_config(a, step_at_capture=5))
        self.assertTrue(publish_dataloader_config(b, step_at_capture=10))
        self.assertTrue(has_dataloader_config())

        r0 = pop_dataloader_config_record()
        r1 = pop_dataloader_config_record()
        self.assertIsNotNone(r0)
        self.assertIsNotNone(r1)
        self.assertIsNone(pop_dataloader_config_record())

        assert r0 is not None and r1 is not None
        self.assertEqual(r0["loader_index"], 0)
        self.assertEqual(r0["batch_size"], 32)
        self.assertEqual(r1["loader_index"], 1)
        self.assertEqual(r1["batch_size"], 64)

    def test_cap_emits_single_overflow_row(self) -> None:
        for i in range(MAX_DISTINCT_CONFIGS):
            info = extract_dataloader_config(SimpleNamespace(batch_size=i + 1))
            self.assertTrue(publish_dataloader_config(info, step_at_capture=i))

        extra1 = extract_dataloader_config(SimpleNamespace(batch_size=999))
        extra2 = extract_dataloader_config(SimpleNamespace(batch_size=1000))
        self.assertTrue(publish_dataloader_config(extra1, step_at_capture=100))
        self.assertFalse(publish_dataloader_config(extra2, step_at_capture=101))

        rows = []
        while True:
            row = pop_dataloader_config_record()
            if row is None:
                break
            rows.append(row)

        self.assertEqual(len(rows), MAX_DISTINCT_CONFIGS + 1)
        self.assertEqual(rows[-1]["fingerprint"], OVERFLOW_FINGERPRINT)
        self.assertEqual(rows[-1]["overflow_count"], 1)


class TestDataLoaderConfigSqliteWriter(unittest.TestCase):
    def test_schema_and_round_trip(self) -> None:
        conn = sqlite3.connect(":memory:")
        try:
            writer.init_schema(conn)
            env = normalize_telemetry_envelope(
                {
                    "rank": 0,
                    "local_rank": 0,
                    "world_size": 1,
                    "local_world_size": 1,
                    "node_rank": 0,
                    "hostname": "host-0",
                    "pid": 1234,
                    "sampler": writer.SAMPLER_NAME,
                    "tables": {
                        writer.TABLE_NAME: [
                            {
                                "timestamp_unix_ns": 1_700_000_000_000_000_000,
                                "seq": 0,
                                "loader_index": 0,
                                "fingerprint": "abcdef0123456789",
                                "step_at_capture": 0,
                                "overflow_count": 0,
                                "batch_size": 64,
                                "num_workers": 4,
                                "pin_memory": True,
                                "pin_memory_device": "cuda",
                                "persistent_workers": True,
                                "prefetch_factor": 2,
                                "drop_last": False,
                                "timeout": 0.0,
                                "multiprocessing_context": "spawn",
                                "sampler_type": "RandomSampler",
                                "batch_sampler_type": "BatchSampler",
                                "dataset_type": "ImageFolder",
                                "dataset_len": 50000,
                                "is_iterable_dataset": False,
                                "custom_collate_fn": False,
                                "has_worker_init_fn": False,
                            }
                        ]
                    },
                }
            )
            assert env is not None
            rows_by_table = writer.build_rows(env, 1_700_000_000_000_000_001)
            writer.insert_rows(conn, rows_by_table)

            fetched = conn.execute(
                "SELECT rank, loader_index, fingerprint, batch_size, "
                "num_workers, pin_memory, sampler_type, dataset_type, dataset_len "
                "FROM dataloader_config"
            ).fetchall()
            self.assertEqual(
                fetched,
                [
                    (
                        0,
                        0,
                        "abcdef0123456789",
                        64,
                        4,
                        1,
                        "RandomSampler",
                        "ImageFolder",
                        50000,
                    )
                ],
            )
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
