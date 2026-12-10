"""Generate and score answers on the complete ChartQA val or test split."""

import argparse
import hashlib
import importlib.metadata as metadata
import json
import math
import time
from collections import Counter
from pathlib import Path

METRIC = "chartqa_relaxed_v1"
METRIC_SOURCE = "https://aclanthology.org/2022.findings-acl.177.pdf"
METRIC_REFERENCE = "EvalScope 1.15.1, evalscope/benchmarks/chartqa/utils.py"
SPLIT_SIZES = {"val": 1920, "test": 2500}


def relaxed_correct(prediction, references):
    """Paper §5.1: 5% relative numeric tolerance, otherwise exact text match.

    Normalize surrounding whitespace/case only; percentages represent fractions.
    Zero requires numeric zero. Do not extract answers from explanatory text,
    strip units/punctuation, or use a model judge. Record this policy explicitly.
    """

    def number(text):
        try:
            percent = text.endswith("%")
            return float(text[:-1] if percent else text) / (
                100 if percent else 1
            )
        except ValueError:
            return None

    pred = prediction.strip().lower()
    if not pred or not references:
        return False
    predicted_number = number(pred)
    for reference in references:
        target = reference.strip().lower()
        target_number = number(target)
        if predicted_number is not None and target_number is not None:
            if not (
                math.isfinite(predicted_number)
                and math.isfinite(target_number)
            ):
                continue
            # Match the published evaluator's float arithmetic, including its
            # boundary rounding, rather than silently changing the benchmark.
            if target_number == 0:
                hit = predicted_number == 0
            else:
                hit = (
                    abs(predicted_number - target_number) / abs(target_number)
                    <= 0.05
                )
            if hit:
                return True
        elif pred == target:
            return True
    return False


def prepare_inputs(processor, row):
    """Match train.py's user prompt; reference answers never enter the prompt."""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": row["query"]},
            ],
        }
    ]
    prompt = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return processor(
        text=[prompt],
        images=[[row["image"].convert("RGB")]],
        padding=True,
        padding_side="left",
        add_special_tokens=False,
        return_tensors="pt",
    )


def adapter_digest(directory):
    """Identify the exact local adapter, without hashing the base model weights."""
    files = sorted(directory.glob("*.safetensors"))
    if not files:
        raise ValueError(f"No safetensors adapter weights in {directory}")
    digest = hashlib.sha256()
    for path in [directory / "adapter_config.json", *files]:
        digest.update(path.name.encode())
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=SPLIT_SIZES, default="val")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh --output directory")
    training_dir = args.training_dir.resolve()
    training = json.loads((training_dir / "run.json").read_text())
    adapter = training_dir / "adapter"
    adapter_sha = adapter_digest(adapter)

    # Heavy dependencies are loaded only for generation, not scorer unit checks.
    import torch
    from peft import PeftModel
    from train import (
        DATASET_ID,
        DATASET_REVISION,
        MODEL_ID,
        MODEL_REVISION,
        load_split,
    )
    from transformers import (
        AutoModelForImageTextToText,
        AutoProcessor,
        GenerationConfig,
        set_seed,
    )

    expected = {
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "dataset": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
    }
    for key, value in expected.items():
        if training.get(key) != value:
            raise ValueError(f"Training metadata mismatch for {key}")
    if torch.cuda.device_count() != 1:
        raise ValueError("Evaluation requires exactly one visible CUDA GPU")
    set_seed(42)
    dataset = load_split(args.split)
    if len(dataset) != SPLIT_SIZES[args.split]:
        raise ValueError("Unexpected split size; refusing partial evaluation")
    groups = dataset.features["human_or_machine"]
    processor = AutoProcessor.from_pretrained(
        str(adapter), local_files_only=True
    )
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to("cuda:0")
    model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
    model.eval()
    # Evaluation uses the same greedy, non-thinking generation for every adapter.
    generation = GenerationConfig(
        do_sample=False,
        num_beams=1,
        max_new_tokens=256,
        use_cache=True,
        eos_token_id=processor.tokenizer.eos_token_id,
        pad_token_id=processor.tokenizer.pad_token_id,
        bos_token_id=processor.tokenizer.bos_token_id,
        disable_compile=True,
    )
    settings = {
        "metric": METRIC,
        "metric_source": METRIC_SOURCE,
        "metric_reference": METRIC_REFERENCE,
        "normalization": "strip + lowercase; numeric percentages /100; zero exact",
        **expected,
        "split": args.split,
        "expected_rows": len(dataset),
        "training_dir": str(training_dir),
        "training_settings": training["settings"],
        "adapter_sha256": adapter_sha,
        "evaluator_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "evaluation_batch_size": 1,
        "dtype": "bfloat16",
        "attention": "sdpa",
        "enable_thinking": False,
        "generation_seed": 42,
        "generation": generation.to_dict(),
        "image_processor": json.loads(
            processor.image_processor.to_json_string()
        ),
        "versions": {
            name: metadata.version(name)
            for name in (
                "torch",
                "transformers",
                "trl",
                "peft",
                "datasets",
                "accelerate",
            )
        },
    }
    args.output.mkdir(parents=True)
    (args.output / "evaluation_config.json").write_text(
        json.dumps(settings, indent=2) + "\n"
    )
    counts, correct, truncated = Counter(), Counter(), 0
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    # Flush each prediction so a failed run retains evidence. Final metrics are
    # written only after EVERY row succeeds; errors are never silently skipped.
    with (
        (args.output / "predictions.jsonl").open("w") as stream,
        torch.inference_mode(),
    ):
        for index, row in enumerate(dataset):
            if (
                not row["query"].strip()
                or not row["label"]
                or any(not value.strip() for value in row["label"])
            ):
                raise ValueError(f"Invalid question/reference at row {index}")
            group = groups.int2str(row["human_or_machine"])
            inputs = prepare_inputs(processor, row).to("cuda:0")
            generated = model.generate(**inputs, generation_config=generation)
            answer_ids = generated[0, inputs["input_ids"].shape[1] :]
            prediction = processor.decode(
                answer_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            capped = (
                len(answer_ids) == generation.max_new_tokens
                and int(answer_ids[-1]) != generation.eos_token_id
            )
            hit = relaxed_correct(prediction, row["label"])
            image = row["image"].convert("RGB")
            result = {
                "index": index,
                "group": group,
                "question": row["query"],
                "references": row["label"],
                "prediction": prediction,
                "correct": hit,
                "generation_capped": capped,
                "generated_tokens": len(answer_ids),
                "image_size": list(image.size),
                "image_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
            }
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
            for key in ("overall", group):
                counts[key] += 1
                correct[key] += int(hit)
            truncated += int(capped)
            if (index + 1) % 25 == 0 or index == 0:
                print(
                    f"{args.split}: {index + 1}/{len(dataset)} evaluated",
                    flush=True,
                )
            del inputs, generated, answer_ids
    torch.cuda.synchronize()
    if counts["overall"] != len(dataset):
        raise RuntimeError("Incomplete evaluation")
    summary = {
        "status": "completed",
        "split": args.split,
        "metric": METRIC,
        "scores": {
            key: {
                "count": count,
                "correct": correct[key],
                "accuracy_percent": 100 * correct[key] / count,
            }
            for key, count in sorted(counts.items())
        },
        "generation_capped_count": truncated,
        "evaluation_seconds_excluding_load": time.perf_counter() - start,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "adapter_sha256": adapter_sha,
    }
    (args.output / "eval_results.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
