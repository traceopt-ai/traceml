"""Real ``Trainer.fit`` tests for the PyTorch Lightning callback.

Every test runs a tiny LightningModule on CPU through a real Lightning
Trainer, in both the ``lightning`` and the legacy ``pytorch_lightning``
namespace, and asserts on the step batches the callback publishes.
"""

import copy
import functools
import gc
import importlib
import logging
import weakref

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lightning")

import torch.nn as nn  # noqa: E402
from torch.utils.data import (  # noqa: E402
    DataLoader,
    IterableDataset,
    TensorDataset,
)

from traceml_ai.instrumentation.hooks.optimizer_hooks import (  # noqa: E402
    reset_optimizer_timing,
)
from traceml_ai.instrumentation.step_events import (  # noqa: E402
    abort_step_capture,
    begin_step_capture,
    drain_step_memory_events,
    drain_step_time_batches,
)
from traceml_ai.integrations import (  # noqa: E402
    lightning as traceml_lightning,
)
from traceml_ai.runtime.environment_state import (  # noqa: E402
    pop_runtime_environment_record,
    reset_runtime_environment_state,
)
from traceml_ai.runtime.state import (  # noqa: E402
    configure_trace_recording,
    get_trace_session_state,
    reset_trace_session_state,
)

STEP = "_traceml_internal:step_time"
FETCH = "_traceml_internal:dataloader_next"
FORWARD = "_traceml_internal:forward_time"
BACKWARD = "_traceml_internal:backward_time"
OPTIMIZER = "_traceml_internal:optimizer_step"

BATCH = 4
ROWS = 16  # four training batches per epoch


@pytest.fixture(params=["lightning", "pytorch_lightning"])
def L(request):
    """The Lightning namespace under test (modern or legacy)."""
    return pytest.importorskip(request.param)


@pytest.fixture(autouse=True)
def _reset_traceml():
    # The callback times the optimizer itself. Global optimizer hooks left
    # installed by an earlier mode="auto" test would double-count it.
    reset_optimizer_timing()
    reset_trace_session_state()
    reset_runtime_environment_state()
    configure_trace_recording(max_steps=None)
    drain_step_time_batches()
    drain_step_memory_events()
    abort_step_capture(begin_step_capture())
    yield
    drain_step_time_batches()
    drain_step_memory_events()
    abort_step_capture(begin_step_capture())
    reset_runtime_environment_state()
    reset_optimizer_timing()


def _module_class(L):
    class Tiny(L.LightningModule):
        def __init__(
            self, *, fail_at_batch=None, manual_steps=0, direct=False
        ):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 4)
            )
            self.direct = direct
            self.fail_at_batch = fail_at_batch
            self.manual_steps = int(manual_steps)
            if self.manual_steps:
                self.automatic_optimization = False
            self.losses = []

        def forward(self, x):
            return self.net(x)

        def _loss(self, batch):
            x, y = batch
            return nn.functional.cross_entropy(
                self.net(x) if self.direct else self(x), y
            )

        def training_step(self, batch, batch_idx):
            if (
                self.fail_at_batch is not None
                and batch_idx == self.fail_at_batch
            ):
                raise RuntimeError("injected failure")
            if self.manual_steps:
                opt = self.optimizers()
                for _ in range(self.manual_steps):
                    opt.zero_grad()
                    loss = self._loss(batch)
                    self.manual_backward(loss)
                    opt.step()
                self.losses.append(float(loss.detach()))
                return loss
            loss = self._loss(batch)
            self.losses.append(float(loss.detach()))
            return loss

        def validation_step(self, batch, batch_idx):
            return self._loss(batch)

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.1)

    return Tiny


def _loaders(rows=ROWS, seed=0):
    g = torch.Generator().manual_seed(seed)
    ds = TensorDataset(
        torch.randn(rows, 8, generator=g),
        torch.randint(0, 4, (rows,), generator=g),
    )
    val = TensorDataset(
        torch.randn(rows // 2, 8, generator=g),
        torch.randint(0, 4, (rows // 2,), generator=g),
    )
    return DataLoader(ds, batch_size=BATCH), DataLoader(val, batch_size=BATCH)


class _UnsizedValidationDataset(IterableDataset):
    """Validation source that makes Lightning use its look-ahead fetcher."""

    def __iter__(self):
        generator = torch.Generator().manual_seed(17)
        for _ in range(2):
            yield (
                torch.randn(BATCH, 8, generator=generator),
                torch.randint(0, 4, (BATCH,), generator=generator),
            )


def _trainer(L, callbacks, **kwargs):
    defaults = dict(
        accelerator="cpu",
        devices=1,
        enable_progress_bar=False,
        enable_model_summary=False,
        enable_checkpointing=False,
        logger=False,
        num_sanity_val_steps=0,
        limit_val_batches=0,
        max_epochs=1,
    )
    defaults.update(kwargs)
    return L.Trainer(callbacks=callbacks, **defaults)


def _counts(batches, name):
    return [sum(e.name == name for e in b.events) for b in batches]


@pytest.mark.parametrize(
    "scenario", ["model-callback", "conflict", "attachment-failure"]
)
def test_lightning_auto_attachment_preserves_user_setup(
    L, monkeypatch, capsys, scenario
):
    from traceml_ai.runtime import _import_hook, lightning_auto
    from traceml_ai.sdk import initial

    module = importlib.import_module(f"{L.Trainer.__module__}")
    connector = module._CallbackConnector
    # Restore the original method after this test's automatic activation.
    monkeypatch.setattr(
        connector, "_attach_model_callbacks", connector._attach_model_callbacks
    )
    monkeypatch.setattr(lightning_auto, "_WARNINGS", set())
    assert (
        _import_hook.install([module.__name__], lightning_auto._activate)
        is None
    )
    assert (
        _import_hook.install([module.__name__], lightning_auto._activate)
        is None
    )
    model = _module_class(L)(direct=True)

    class InnerModelCallback(traceml_lightning.TraceMLCallback):
        def _forward_target(self, pl_module):
            return pl_module.net

    callback = InnerModelCallback()
    if scenario == "model-callback":
        traceml_lightning.init()
        model.configure_callbacks = lambda: [callback]
    elif scenario == "conflict":
        import traceml_ai

        traceml_ai.init(mode="manual")
        config = initial.get_init_config()
    else:

        class FailingCallback:
            def __init__(self):
                raise RuntimeError("injected attachment failure")

        def unexpected_init():
            raise AssertionError("init ran before callback registration")

        monkeypatch.setattr(
            traceml_lightning, "TraceMLCallback", FailingCallback
        )
        monkeypatch.setattr(traceml_lightning, "init", unexpected_init)
    train, _ = _loaders()
    trainer = _trainer(L, [], max_steps=2)
    trainer.fit(model, train_dataloaders=train)
    assert trainer.global_step == 2
    if scenario == "model-callback":
        assert [
            cb
            for cb in trainer.callbacks
            if isinstance(cb, traceml_lightning.TraceMLCallback)
        ] == [callback]
        records = drain_step_time_batches()
        assert len(records) == 2
        assert _counts(records, FORWARD) == [1, 1]
    else:
        assert not any(
            isinstance(cb, traceml_lightning.TraceMLCallback)
            for cb in trainer.callbacks
        )
        assert drain_step_time_batches() == []
        if scenario == "conflict":
            assert initial.get_init_config() is config
            assert capsys.readouterr().err.count("incompatible TraceML") == 1
        else:
            assert "injected attachment failure" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("rows", "microbatches_per_step"),
    [
        pytest.param(ROWS, [2, 2], id="full-groups"),
        pytest.param(12, [2, 1], id="partial-final-group"),
    ],
)
@pytest.mark.parametrize("direct", [False, True])
def test_lightning_trainer_accumulation_groups_microbatches(
    L, rows, microbatches_per_step, direct
):
    traceml_lightning.init()
    train, _ = _loaders(rows=rows)
    model = _module_class(L)(direct=direct)
    trainer = _trainer(
        L, [traceml_lightning.TraceMLCallback()], accumulate_grad_batches=2
    )

    trainer.fit(model, train_dataloaders=train)
    batches = drain_step_time_batches()
    memory = drain_step_memory_events()

    expected_steps = list(range(1, len(microbatches_per_step) + 1))
    assert [b.step for b in batches] == expected_steps
    assert [event.step for event in memory] == expected_steps
    assert _counts(batches, FETCH) == microbatches_per_step
    assert _counts(batches, FORWARD) == microbatches_per_step
    assert _counts(batches, BACKWARD) == microbatches_per_step
    assert _counts(batches, STEP) == microbatches_per_step
    assert _counts(batches, OPTIMIZER) == [1] * len(expected_steps)
    zero_length = [
        e
        for b in batches
        for e in b.events
        if e.name == OPTIMIZER and e.cpu_start == 0.0 and e.cpu_end == 0.0
    ]
    assert zero_length == [], "no fabricated optimizer measurements"
    assert trainer.global_step == len(expected_steps)
    assert get_trace_session_state().step == trainer.global_step


def test_lightning_prefit_fetches_stay_out_of_input_wait(L):
    traceml_lightning.init()
    train, _ = _loaders()
    preview = iter(train)
    next(preview)
    next(preview)
    trainer = _trainer(L, [traceml_lightning.TraceMLCallback()], max_steps=3)
    trainer.fit(_module_class(L)(), train_dataloaders=train)
    batches = drain_step_time_batches()
    assert [batch.step for batch in batches] == [1, 2, 3]
    assert _counts(batches, FETCH) == [1, 1, 1]


def test_lightning_completed_step_counts_reach_summary(L, tmp_path):
    from tests.sqlite_fixtures import summary_database
    from traceml_ai.aggregator.sqlite_writers import step_memory, step_time
    from traceml_ai.reporting.sections.step_memory import (
        StepMemorySummarySection,
    )
    from traceml_ai.reporting.sections.step_time import StepTimeSummarySection
    from traceml_ai.runtime.sender import SenderIdentity
    from traceml_ai.samplers.step_memory_sampler import StepMemorySampler
    from traceml_ai.samplers.step_time_sampler import StepTimeSampler
    from traceml_ai.telemetry.envelope import normalize_telemetry_envelope

    traceml_lightning.init()
    train, _ = _loaders()
    trainer = _trainer(L, [traceml_lightning.TraceMLCallback()], max_steps=3)
    trainer.fit(_module_class(L)(), train_dataloaders=train)
    assert trainer.global_step == 3

    path = tmp_path / "summary.db"
    with summary_database(path) as conn:
        for sampler, writer in (
            (StepTimeSampler(), step_time),
            (StepMemorySampler(), step_memory),
        ):
            sampler.sample()
            sampler.sender.identity = SenderIdentity(
                global_rank=0,
                local_rank=0,
            )
            envelope = normalize_telemetry_envelope(
                sampler.sender.collect_payload()
            )
            assert envelope is not None
            rows_by_table = writer.build_rows(
                envelope, observed_timestamp_unix_ns=1
            )
            assert sum(map(len, rows_by_table.values())) == 3
            writer.insert_rows(conn, rows_by_table)
    for section in (StepTimeSummarySection, StepMemorySummarySection):
        payload = section().build(str(path)).payload
        assert (
            payload["metadata"]["training_total_steps"] == trainer.global_step
        )
        assert (
            payload["metadata"]["training_latest_step"] == trainer.global_step
        )


def test_lightning_out_of_batch_forwards_are_not_charged_to_steps(L):
    traceml_lightning.init()

    class ExtraForwards(L.Callback):
        def on_train_epoch_start(self, trainer, module):
            assert trainer.training
            with torch.no_grad():
                module(torch.zeros(1, 8))

        def on_train_batch_end(
            self, trainer, module, outputs, batch, batch_idx
        ):
            assert trainer.training
            with torch.no_grad():
                module(batch[0])

    train, _ = _loaders()
    trainer = _trainer(
        L, [traceml_lightning.TraceMLCallback(), ExtraForwards()], max_steps=3
    )
    trainer.fit(_module_class(L)(), train_dataloaders=train)
    batches = drain_step_time_batches()
    assert [batch.step for batch in batches] == [1, 2, 3]
    assert _counts(batches, FORWARD) == [1, 1, 1]
    assert _counts(batches, BACKWARD) == [1, 1, 1]


def test_lightning_trainer_validation_fetches_stay_out_of_input_wait(L):
    traceml_lightning.init()
    train, val = _loaders()
    model = _module_class(L)()
    trainer = _trainer(
        L,
        [traceml_lightning.TraceMLCallback()],
        num_sanity_val_steps=2,
        val_check_interval=2,
        limit_val_batches=2,
    )

    trainer.fit(model, train_dataloaders=train, val_dataloaders=val)
    batches = drain_step_time_batches()

    assert [b.step for b in batches] == [1, 2, 3, 4]
    assert _counts(batches, FETCH) == [1, 1, 1, 1]
    # The envelope and forward must survive the mid-epoch validation too.
    assert _counts(batches, STEP) == [1, 1, 1, 1]
    assert _counts(batches, FORWARD) == [1, 1, 1, 1]
    assert begin_step_capture().timing_events == []


def test_unsized_validation_prefetch_stays_out_of_input_wait(L):
    traceml_lightning.init()
    train, _ = _loaders()
    validation = DataLoader(_UnsizedValidationDataset(), batch_size=None)
    model = _module_class(L)()
    trainer = _trainer(
        L,
        [traceml_lightning.TraceMLCallback()],
        val_check_interval=2,
        limit_val_batches=1.0,
    )

    trainer.fit(
        model,
        train_dataloaders=train,
        val_dataloaders=validation,
    )
    batches = drain_step_time_batches()

    assert [b.step for b in batches] == [1, 2, 3, 4]
    assert _counts(batches, FETCH) == [1, 1, 1, 1]


def test_lightning_forward_setup_failure_preserves_training(L, capsys):
    traceml_lightning.init()

    class UnavailableTarget(traceml_lightning.TraceMLCallback):
        def _forward_target(self, pl_module):
            raise AttributeError("forward target unavailable")

    train, _ = _loaders()
    model = _module_class(L)()
    initial_weight = model.net[0].weight.detach().clone()
    trainer = _trainer(L, [UnavailableTarget()], max_steps=2)
    trainer.fit(model, train_dataloaders=train)

    assert trainer.global_step == 2
    assert len(model.losses) == 2
    assert not torch.equal(model.net[0].weight, initial_weight)
    assert "forward timing unavailable" in capsys.readouterr().err
    batches = drain_step_time_batches()
    # Failed instrumentation leaves forward absent, not a fabricated zero.
    assert _counts(batches, FORWARD) == [0, 0]
    assert _counts(batches, BACKWARD) == [1, 1]
    assert _counts(batches, OPTIMIZER) == [1, 1]
    assert "forward" not in model.__dict__


def test_lightning_model_forward_failure_still_propagates(L):
    traceml_lightning.init()
    failure = RuntimeError("model forward failed")

    class BrokenModel(_module_class(L)):
        def forward(self, x):
            raise failure

    train, _ = _loaders()
    model = BrokenModel()
    trainer = _trainer(L, [traceml_lightning.TraceMLCallback()], max_steps=2)
    with pytest.raises(RuntimeError) as caught:
        trainer.fit(model, train_dataloaders=train)

    assert caught.value is failure
    assert drain_step_time_batches() == []
    assert "forward" not in model.__dict__


def test_lightning_trainer_envelope_opens_before_the_batch_transfer(L):
    traceml_lightning.init()
    callback = traceml_lightning.TraceMLCallback()
    seen = []

    class Probe(_module_class(L)):
        def transfer_batch_to_device(self, batch, device, dataloader_idx):
            # Runs inside strategy.batch_to_device, i.e. during the H2D
            # window. The step envelope must already be open here.
            seen.append(callback._traceml_step_ctx is not None)
            return super().transfer_batch_to_device(
                batch, device, dataloader_idx
            )

    train, _ = _loaders()
    _trainer(L, [callback], max_steps=2).fit(Probe(), train_dataloaders=train)

    assert seen == [True, True]
    assert _counts(drain_step_time_batches(), STEP) == [1, 1]


@pytest.mark.parametrize("accumulate_grad_batches", [1, 2])
def test_lightning_trainer_injected_failure_discards_the_partial_step(
    L, accumulate_grad_batches
):
    traceml_lightning.init()
    train, _ = _loaders()
    callback = traceml_lightning.TraceMLCallback()
    model = _module_class(L)(fail_at_batch=2)
    trainer = _trainer(
        L,
        [callback],
        accumulate_grad_batches=accumulate_grad_batches,
    )

    with pytest.raises(RuntimeError, match="injected failure"):
        trainer.fit(model, train_dataloaders=train)

    completed_steps = 2 // accumulate_grad_batches
    expected = list(range(1, completed_steps + 1))
    batches = drain_step_time_batches()
    assert [b.step for b in batches] == expected
    assert [event.step for event in drain_step_memory_events()] == expected
    assert get_trace_session_state().step == completed_steps
    assert begin_step_capture().timing_events == []
    assert begin_step_capture().memory_event is None
    assert callback._traceml_step_ctx is None
    assert callback._backward_ctx is None
    assert callback._optimizer_ctx is None
    assert "forward" not in model.__dict__

    # A fresh fit after the failure starts clean.
    fresh = _module_class(L)()
    _trainer(
        L,
        [callback],
        max_steps=2,
        accumulate_grad_batches=accumulate_grad_batches,
    ).fit(fresh, train_dataloaders=train)
    later = drain_step_time_batches()
    later_steps = list(range(completed_steps + 1, completed_steps + 3))
    assert [b.step for b in later] == later_steps
    assert [event.step for event in drain_step_memory_events()] == later_steps
    assert _counts(later, FETCH) == [accumulate_grad_batches] * 2
    assert _counts(later, FORWARD) == [accumulate_grad_batches] * 2
    assert _counts(later, STEP) == [accumulate_grad_batches] * 2


def test_lightning_trainer_second_fit_does_not_inherit_pending_events(L):
    traceml_lightning.init()
    train, _ = _loaders()
    callback = traceml_lightning.TraceMLCallback()

    # A full epoch exhausts the loader; the fetch that raises StopIteration
    # is recorded after the last batch completed.
    _trainer(L, [callback], max_epochs=1).fit(
        _module_class(L)(), train_dataloaders=train
    )
    first = drain_step_time_batches()
    assert _counts(first, FETCH) == [1, 1, 1, 1]
    assert (
        begin_step_capture().timing_events == []
    ), "teardown must drop what is still pending"

    _trainer(L, [callback], max_steps=2).fit(
        _module_class(L)(), train_dataloaders=train
    )
    second = drain_step_time_batches()
    assert [b.step for b in second] == [5, 6]
    assert _counts(second, FETCH) == [1, 1]
    assert _counts(second, FORWARD) == [1, 1]


def test_lightning_module_copied_during_fit_is_independent(L):
    traceml_lightning.init()
    train, _ = _loaders()
    results = {}

    class CopyProbe(L.Callback):
        def on_train_batch_end(self, trainer, pl_module, *args):
            if results:
                return
            copied = copy.deepcopy(pl_module)
            copied.zero_grad(set_to_none=True)
            pl_module.zero_grad(set_to_none=True)
            copied.training_step(next(iter(train)), 0).backward()
            results["copy"] = copied.net[0].weight.grad is not None
            results["original"] = pl_module.net[0].weight.grad is not None
            copied(next(iter(train))[0])
            ref = weakref.ref(copied)
            del copied
            gc.collect()
            results["released"] = ref() is None

    _trainer(
        L, [traceml_lightning.TraceMLCallback(), CopyProbe()], max_steps=2
    ).fit(_module_class(L)(), train_dataloaders=train)

    assert results["released"], "the forward observer keeps the copy alive"
    assert results["copy"] and not results["original"]


@pytest.mark.parametrize(
    "kind", ["method", "partial", "partialmethod", "submodule-method"]
)
def test_lightning_copy_outlives_fit(L, kind):
    traceml_lightning.init()
    train, _ = _loaders()
    grads = {}
    kept = []

    def step(module, batch, batch_idx):
        x, y = batch
        return nn.functional.cross_entropy(module(x), y)

    class Head(nn.Linear):
        head_step = step

    class Model(_module_class(L)):
        training_step = (
            functools.partialmethod(step) if kind == "partialmethod" else step
        )

        def __init__(self):
            super().__init__()
            self.net = Head(8, 4)
            if kind == "partial":
                self.training_step = functools.partial(step, self)
            elif kind == "submodule-method":
                self.training_step = self.net.head_step

    class CopyProbe(L.Callback):
        def on_train_batch_end(self, trainer, pl_module, *args):
            if kept:
                return
            copied = copy.deepcopy(pl_module)
            copied.zero_grad(set_to_none=True)
            pl_module.zero_grad(set_to_none=True)
            copied.training_step(next(iter(train)), 0).backward()
            grads["copy"] = copied.net.weight.grad is not None
            grads["original"] = pl_module.net.weight.grad is not None
            kept.append(copied)

    model = Model()
    assigned = model.__dict__.get("training_step")
    trainer = _trainer(
        L, [traceml_lightning.TraceMLCallback(), CopyProbe()], max_steps=2
    )
    trainer.fit(model, train_dataloaders=train)

    assert grads == {"copy": True, "original": False}
    assert _counts(drain_step_time_batches(), FORWARD) == [1, 1]
    assert model.__dict__.get("training_step") is assigned

    refs = [weakref.ref(model), weakref.ref(trainer)]
    del model, trainer, assigned
    gc.collect()
    assert [ref() for ref in refs] == [None, None]
    kept[0].training_step(next(iter(train)), 0).backward()


def test_lightning_inference_after_fit_records_no_fetches(L):
    traceml_lightning.init()
    train, val = _loaders()
    model = _module_class(L)()
    _trainer(L, [traceml_lightning.TraceMLCallback()], max_steps=2).fit(
        model, train_dataloaders=train
    )
    drain_step_time_batches()

    # Grad stays on: a grad-off loop is untimed even without the callback.
    model.eval()
    for x, _ in val:
        model(x)

    assert begin_step_capture().timing_events == []


def test_lightning_trainer_standalone_validate_publishes_nothing(L):
    traceml_lightning.init()
    _, val = _loaders()
    callback = traceml_lightning.TraceMLCallback()

    _trainer(L, [callback], limit_val_batches=2).validate(
        _module_class(L)(), dataloaders=val
    )

    assert drain_step_time_batches() == []
    assert begin_step_capture().timing_events == []
    assert callback._dataloader_timing_scope is None
    assert callback._traceml_step_ctx is None


def test_lightning_trainer_iterator_mode_uses_the_fallback_open(L):
    # training_step(dataloader_iter): Lightning hands over the iterator and
    # never calls strategy.batch_to_device, so the envelope must open at
    # on_train_batch_start. The user's fetch then happens inside it, which
    # the docs call out; this test pins that the step is still published.
    traceml_lightning.init()
    train, _ = _loaders()

    class IterMode(L.LightningModule):
        def __init__(self):
            super().__init__()
            self.net = nn.Linear(8, 4)

        def forward(self, x):
            return self.net(x)

        def training_step(self, dataloader_iter):
            # Lightning's iterator mode yields (batch, batch_idx, dl_idx).
            batch, _, _ = next(dataloader_iter)
            x, y = batch
            return nn.functional.cross_entropy(self(x), y)

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.1)

    _trainer(L, [traceml_lightning.TraceMLCallback()], max_steps=2).fit(
        IterMode(), train_dataloaders=train
    )

    batches = drain_step_time_batches()
    assert [b.step for b in batches] == [1, 2]
    assert _counts(batches, STEP) == [1, 1]
    assert _counts(batches, FORWARD) == [1, 1]
    assert _counts(batches, FETCH) == [1, 1]


def test_lightning_trainer_callback_preserves_training(L):
    def run(with_callback):
        reset_trace_session_state()
        torch.manual_seed(42)
        train, _ = _loaders()
        model = _module_class(L)()
        callbacks = []
        if with_callback:
            traceml_lightning.init()
            callbacks = [traceml_lightning.TraceMLCallback()]
        _trainer(L, callbacks).fit(model, train_dataloaders=train)
        drained = len(drain_step_time_batches())
        return model.losses, model.state_dict(), drained

    untraced_losses, untraced_state, untraced_n = run(False)
    traced_losses, traced_state, traced_n = run(True)

    assert untraced_n == 0
    assert traced_n == ROWS // BATCH
    assert traced_losses == pytest.approx(untraced_losses)
    for key in untraced_state:
        torch.testing.assert_close(traced_state[key], untraced_state[key])


def test_lightning_trainer_manual_optimization_times_each_optimizer_step(L):
    traceml_lightning.init()
    train, _ = _loaders()
    model = _module_class(L)(manual_steps=2)
    # max_steps counts optimizer steps (two per batch here), so bound the
    # run by batches instead.
    _trainer(
        L, [traceml_lightning.TraceMLCallback()], limit_train_batches=2
    ).fit(model, train_dataloaders=train)

    batches = drain_step_time_batches()
    assert [b.step for b in batches] == [1, 2]
    assert _counts(batches, OPTIMIZER) == [2, 2]
    assert _counts(batches, BACKWARD) == [2, 2]
    assert _counts(batches, STEP) == [1, 1]


def test_lightning_trainer_warns_when_owed_streams_would_be_dark(L, capsys):
    import traceml_ai as traceml

    # Manual mode installs no automatic patches, so the two patch-gated
    # streams the callback owes (dataloader fetch, H2D) will be dark.
    traceml.init(mode="manual")
    train, _ = _loaders()
    model = _module_class(L)()

    _trainer(L, [traceml_lightning.TraceMLCallback()], max_steps=1).fit(
        model, train_dataloaders=train
    )

    messages = capsys.readouterr().err.splitlines()
    assert any(
        "dataloader_fetch" in m and "h2d" in m for m in messages
    ), messages
    drain_step_time_batches()


def test_lightning_trainer_publishes_runtime_environment(L):
    traceml_lightning.init()
    train, _ = _loaders()
    _trainer(L, [traceml_lightning.TraceMLCallback()], max_steps=2).fit(
        _module_class(L)(), train_dataloaders=train
    )

    record = pop_runtime_environment_record()
    assert record is not None
    assert record["topology"] == "single_process"
    assert record["distributed_initialized"] is False
    assert record["distributed_backend"] is None
    assert record["training_strategy"] == "single_process"
    assert record["strategy_source"] == "topology"
    assert record["strategy_confidence"] == "high"
    assert pop_runtime_environment_record() is None


def test_lightning_runtime_environment_failure_preserves_training(
    L, monkeypatch, capsys
):
    traceml_lightning.init()

    def fail(model):
        raise RuntimeError("injected runtime environment failure")

    monkeypatch.setattr(
        traceml_lightning, "_publish_runtime_environment", fail
    )
    train, _ = _loaders()
    model = _module_class(L)()
    trainer = _trainer(L, [traceml_lightning.TraceMLCallback()], max_steps=2)
    trainer.fit(model, train_dataloaders=train)

    assert trainer.global_step == 2
    assert len(model.losses) == 2
    assert pop_runtime_environment_record() is None
    err = capsys.readouterr().err
    assert "runtime environment detection failed" in err
    assert "injected runtime environment failure" in err


def test_lightning_namespace_under_test_is_the_requested_one(L):
    # Guard for the parametrization itself: the legacy namespace must really
    # be the one driving the Trainer, not an alias of the modern package.
    assert importlib.import_module(L.__name__) is L
    assert L.Trainer.__module__.startswith(L.__name__)
