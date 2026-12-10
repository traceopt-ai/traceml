"""Check benchmark scoring boundaries and prevent reference leakage into prompts."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "examples/workloads/qwen3_5_9b_chartqa/evaluate.py"
)
spec = importlib.util.spec_from_file_location("chartqa_evaluate", SCRIPT)
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)


@pytest.mark.parametrize(
    "prediction,references,expected",
    [
        ("105", ["100"], True),
        ("105.01", ["100"], False),
        ("0.951", ["1"], True),
        ("-105", ["-100"], True),
        ("0.0", ["0"], True),
        ("0.001", ["0"], False),
        ("12%", ["0.12"], True),
        ("12%", ["12"], False),
        (" Blue\n", ["blue"], True),
        ("The answer is blue", ["blue"], False),
        ("blue.", ["blue"], False),
        ("green", ["blue", "green"], True),
        ("NaN", ["10"], False),
        ("Infinity", ["10"], False),
        ("", [""], False),
    ],
)
def test_paper_numeric_tolerance_and_explicit_normalization(
    prediction, references, expected
):
    assert evaluation.relaxed_correct(prediction, references) is expected


def test_prompt_contains_only_question_and_image():
    class Image:
        def convert(self, mode):
            assert mode == "RGB"
            return self

    class Processor:
        def apply_chat_template(self, messages, **kwargs):
            assert messages == [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": "Which year?"},
                    ],
                }
            ]
            assert kwargs == {
                "tokenize": False,
                "add_generation_prompt": True,
                "enable_thinking": False,
            }
            return "image + question + generation boundary"

        def __call__(self, **kwargs):
            assert kwargs["text"] == ["image + question + generation boundary"]
            assert kwargs["images"] == [[image]]
            assert kwargs["add_special_tokens"] is False
            assert kwargs["padding_side"] == "left"
            return "encoded input"

    image = Image()
    row = {
        "query": "Which year?",
        "image": image,
        "label": ["SECRET_REFERENCE"],
    }
    assert evaluation.prepare_inputs(Processor(), row) == "encoded input"
