"""Check our ChartQA formatting, without downloads or model weights."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("trl", minversion="1.19.0")
pytest.importorskip("peft", minversion="0.22.0")
Image = pytest.importorskip("PIL.Image")

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "examples/workloads/qwen3_5_9b_chartqa/train.py"
)
spec = importlib.util.spec_from_file_location("chartqa_train", SCRIPT)
train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train)


def test_format_preserves_image_question_answer_alignment_and_references():
    source = {
        "image": [Image.new("L", (16, 20)), Image.new("RGB", (24, 16))],
        "query": ["Which year?", "Which color?"],
        "label": [["2014", "twenty fourteen"], ["Blue"]],
    }
    result = train.format_batch(source)
    for i, answer in enumerate(("2014", "Blue")):
        assert result["images"][i][0].mode == "RGB"
        assert result["images"][i][0].size == source["image"][i].size
        assert (
            result["prompt"][i][0]["content"][1]["text"] == source["query"][i]
        )
        assert result["completion"][i][0]["content"][0]["text"] == answer
        assert result["chat_template_kwargs"][i] == {"enable_thinking": False}
    assert source["label"][0] == ["2014", "twenty fourteen"]


@pytest.mark.parametrize("question,answers", [("", ["1"]), ("Q?", [])])
def test_missing_training_content_is_rejected(question, answers):
    with pytest.raises(ValueError, match="question and an answer"):
        train.format_batch(
            {
                "image": [Image.new("RGB", (16, 16))],
                "query": [question],
                "label": [answers],
            }
        )


def test_screen_timer_synchronizes_only_at_window_boundaries(monkeypatch):
    steps = []
    clock = iter([100.0, 281.0])
    state = SimpleNamespace(global_step=0, max_steps=220)
    monkeypatch.setattr(train, "perf_counter", lambda: next(clock))
    monkeypatch.setattr(
        train.torch.cuda,
        "synchronize",
        lambda: steps.append(state.global_step),
    )
    timer = train.PostWarmupTimer()
    args = SimpleNamespace(warmup_steps=20)
    for step in range(1, state.max_steps + 1):
        state.global_step = step
        timer.on_step_end(args, state, None)
    assert steps == [20, 220]
    assert timer.seconds == 181.0


def test_compile_preserves_precision_when_trainer_config_enables_tf32(
    monkeypatch, tmp_path
):
    class Checked(Exception):
        pass

    class Data:
        def with_transform(self, transform):
            return self

        def __getitem__(self, index):
            return {}

    original = (
        train.torch.backends.cuda.matmul.allow_tf32,
        train.torch.backends.cudnn.allow_tf32,
    )
    try:
        train.torch.backends.cuda.matmul.allow_tf32 = False
        train.torch.backends.cudnn.allow_tf32 = True

        def config(**kwargs):
            assert kwargs["torch_compile"] is True
            train.torch.backends.cuda.matmul.allow_tf32 = True
            train.torch.backends.cudnn.allow_tf32 = True
            return SimpleNamespace()

        def trainer(**kwargs):
            assert train.torch.backends.cuda.matmul.allow_tf32 is False
            assert train.torch.backends.cudnn.allow_tf32 is True
            raise Checked

        monkeypatch.setattr(
            "sys.argv",
            [
                str(SCRIPT),
                "--torch-compile",
                "--output",
                str(tmp_path / "run"),
            ],
        )
        monkeypatch.setattr(train, "set_seed", lambda seed: None)
        monkeypatch.setattr(train.torch.cuda, "device_count", lambda: 1)
        monkeypatch.setattr(train, "load_split", lambda split: Data())
        monkeypatch.setattr(
            train.AutoProcessor, "from_pretrained", lambda *a, **k: object()
        )
        monkeypatch.setattr(
            train, "DataCollatorForVisionLanguageModeling", lambda **k: None
        )
        monkeypatch.setattr(train, "check_batch", lambda *a: None)
        model = SimpleNamespace(
            config=SimpleNamespace(
                get_text_config=lambda: SimpleNamespace(use_cache=True)
            )
        )
        monkeypatch.setattr(
            train.AutoModelForImageTextToText,
            "from_pretrained",
            lambda *a, **k: model,
        )
        monkeypatch.setattr(train, "lora_config", lambda: None)
        monkeypatch.setattr(train, "SFTConfig", config)
        monkeypatch.setattr(train, "SFTTrainer", trainer)
        with pytest.raises(Checked):
            train.main()
    finally:
        (
            train.torch.backends.cuda.matmul.allow_tf32,
            train.torch.backends.cudnn.allow_tf32,
        ) = original
