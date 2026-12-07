"""Check our ChartQA formatting, without downloads or model weights."""

import importlib.util
from pathlib import Path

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
