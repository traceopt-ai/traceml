"""Scoped HF forward timing must preserve training and capture boundaries."""

import importlib.util
import subprocess
import sys
import textwrap
from contextlib import nullcontext

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("accelerate")

from transformers import Trainer  # noqa: E402

from traceml_ai.instrumentation.patches import (  # noqa: E402
    forward_auto_timer_patch as forward_patch,
)
from traceml_ai.instrumentation.step_events import (  # noqa: E402
    drain_step_time_batches,
)
from traceml_ai.integrations import huggingface as hf  # noqa: E402
from tests.integrations.test_hf_trainer import (  # noqa: E402
    _build_tiny_model,
    _build_training_args,
    _reset_traceml_state,
    _TinyTokenizedDataset,
)


def _forward_counts(batches):
    return [
        sum(e.name == "_traceml_internal:forward_time" for e in batch.events)
        for batch in batches
    ]


@pytest.mark.parametrize("kind", ["trainer", "sft"])
def test_scoped_forward_preserves_training_and_excludes_evaluation(
    tmp_path, kind
):
    """Use real Trainer/TRL loss, checkpointing and accumulation on CPU."""
    trainer_class = Trainer
    processing = {}
    if kind == "sft":
        trl = pytest.importorskip("trl")
        from datasets import Dataset
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import (
            PreTrainedTokenizerFast,
            Qwen3Config,
            Qwen3ForCausalLM,
        )

        trainer_class = trl.SFTTrainer
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(
                WordLevel({str(i): i for i in range(32)}, unk_token="0")
            ),
            unk_token="0",
            pad_token="1",
            eos_token="2",
        )
        processing = {"processing_class": tokenizer}
        dataset = Dataset.from_list([{"input_ids": list(range(2, 10))}] * 8)

        def build_model():
            return Qwen3ForCausalLM(
                Qwen3Config(
                    vocab_size=32,
                    hidden_size=16,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    num_key_value_heads=1,
                    head_dim=8,
                    intermediate_size=32,
                )
            )

    else:
        build_model = _build_tiny_model
        dataset = _TinyTokenizedDataset(num_rows=8)

    def build_trainer(traced):
        torch.manual_seed(123)
        args = _build_training_args(
            str(tmp_path),
            max_steps=2,
            gradient_accumulation_steps=2,
            batch_size=1,
            use_cpu=True,
        )
        args.gradient_checkpointing = True
        args.gradient_checkpointing_kwargs = {"use_reentrant": False}
        args.eval_strategy = type(args.eval_strategy)("steps")
        args.eval_steps = 1
        if kind == "sft":
            args = trl.SFTConfig(
                **args.to_dict(), max_length=32, completion_only_loss=False
            )
        return trainer_class(
            model=build_model(),
            args=args,
            train_dataset=dataset,
            eval_dataset=dataset,
            callbacks=[hf.TraceMLTrainerCallback()] if traced else [],
            **processing,
        )

    baseline = build_trainer(False)
    baseline_result = baseline.train()
    hf.init()
    _reset_traceml_state()
    trainer = build_trainer(True)
    saved_forward = vars(trainer.model).get("forward", hf._MISSING)
    native_calls = []
    handle = trainer.model.register_forward_pre_hook(
        lambda *_: native_calls.append(
            torch.nn.Module.__call__ is forward_patch._ORIG_MODULE_CALL
        )
    )
    try:
        result = trainer.train()
    finally:
        handle.remove()

    batches = drain_step_time_batches()
    assert [batch.step for batch in batches] == [1, 2]
    assert _forward_counts(batches) == [2, 2]  # Evaluation adds no events.
    assert native_calls and all(native_calls)
    assert result.training_loss == baseline_result.training_loss
    assert all(
        torch.equal(value, baseline.model.state_dict()[name])
        for name, value in trainer.model.state_dict().items()
    )
    assert vars(trainer.model).get("forward", hf._MISSING) is saved_forward
    assert torch.nn.Module.__call__ is forward_patch._traceml_module_call
    assert torch.nn.Module._traceml_forward_patched
    assert not forward_patch._suspended()

    # The class loss wrapper persists, but generic auto tracing stays single.
    trainer.model.train()
    batch = next(iter(trainer.get_train_dataloader()))
    with hf.trace_step(trainer.model):
        trainer.compute_loss(trainer.model, batch).backward()
    assert _forward_counts(drain_step_time_batches()) == [1]


@pytest.mark.parametrize(
    ("reentrant", "fail"), [(True, False), (False, False), (True, True)]
)
def test_saved_forward_checkpoint_replay_and_loss_failure(reentrant, fail):
    """Restore user wrappers; a saved callable must not retime backward."""
    from torch.utils.checkpoint import checkpoint

    hf.init()
    _reset_traceml_state()
    model = torch.nn.Linear(2, 1)
    original_forward = model.forward

    def user_forward(inputs):
        return original_forward(inputs)

    model.forward = user_forward

    class BaseLoss:
        def compute_loss(self, model, inputs):
            loss = checkpoint(model.forward, inputs, use_reentrant=reentrant)
            if fail:
                raise ValueError("training error")
            return loss

    class ChildLoss(BaseLoss):
        def compute_loss(self, model, inputs):
            return super().compute_loss(model, inputs)

    BaseLoss.compute_loss = hf._hf_wrap_loss(BaseLoss.compute_loss)
    ChildLoss.compute_loss = hf._hf_wrap_loss(ChildLoss.compute_loss)
    outcome = (
        pytest.raises(ValueError, match="training error")
        if fail
        else nullcontext()
    )
    with outcome:
        with forward_patch.suspend_forward_patch(), hf.trace_step(model):
            ChildLoss().compute_loss(
                model, torch.ones(1, 2, requires_grad=True)
            ).sum().backward()
    assert model.forward is user_forward
    assert torch.nn.Module.__call__ is forward_patch._traceml_module_call
    assert not forward_patch._suspended()
    assert _forward_counts(drain_step_time_batches()) == ([] if fail else [1])


def test_loss_installation_is_idempotent_and_observes_late_trl_import():
    if importlib.util.find_spec("trl") is None:
        pytest.skip("optional TRL is not installed")
    script = textwrap.dedent("""
        import sys
        from transformers import Trainer
        from traceml_ai.integrations import huggingface as hf

        assert "trl.trainer.sft_trainer" not in sys.modules
        hf._install_forward_loss_timing()
        original = Trainer.compute_loss
        finder = hf._SFT_LOSS_IMPORT_HOOK
        hf._install_forward_loss_timing()
        assert Trainer.compute_loss is original
        assert hf._SFT_LOSS_IMPORT_HOOK is finder
        assert "trl.trainer.sft_trainer" not in sys.modules

        from trl import SFTTrainer
        assert SFTTrainer.compute_loss._traceml_hf_loss_wrapped
        assert finder not in sys.meta_path
        original = SFTTrainer.compute_loss
        hf._install_forward_loss_timing()
        assert SFTTrainer.compute_loss is original
        """)
    subprocess.run(
        [sys.executable, "-B", "-c", script], check=True, timeout=60
    )
