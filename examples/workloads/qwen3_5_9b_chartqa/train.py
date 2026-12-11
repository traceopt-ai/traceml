"""One-GPU LoRA SFT on ChartQA; use --check-data for a CPU batch check."""

import argparse
import copy
import importlib.metadata as metadata
import json
from pathlib import Path
from time import perf_counter

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    TrainerCallback,
    set_seed,
)
from trl import SFTConfig, SFTTrainer
from trl.trainer.sft_trainer import DataCollatorForVisionLanguageModeling

# 1. Fixed workload. Change training settings through the command line.
MODEL_ID = "Qwen/Qwen3.5-9B"
MODEL_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
DATASET_ID = "HuggingFaceM4/ChartQA"
DATASET_REVISION = "b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5"


class PostWarmupTimer(TrainerCallback):
    """Time complete optimizer updates, including the next batch fetch."""

    seconds = None

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == args.warmup_steps:
            torch.cuda.synchronize()
            self.start = perf_counter()
        elif state.global_step == state.max_steps:
            torch.cuda.synchronize()
            self.seconds = perf_counter() - self.start


def load_split(split):
    # Restrict files too: selecting a split alone can still fetch other shards.
    return load_dataset(
        DATASET_ID,
        revision=DATASET_REVISION,
        split=split,
        data_files={split: f"data/{split}-*.parquet"},
    )


def format_batch(batch):
    """Image + question is the prompt; the first reference is the answer."""
    if any(not q.strip() for q in batch["query"]) or any(
        not answers or not answers[0].strip() for answers in batch["label"]
    ):
        raise ValueError("Every example needs a question and an answer")
    return {
        "images": [[image.convert("RGB")] for image in batch["image"]],
        "prompt": [
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": question},
                    ],
                }
            ]
            for question in batch["query"]
        ],
        "completion": [
            [
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": answers[0]}],
                }
            ]
            for answers in batch["label"]
        ],
        "chat_template_kwargs": [
            {"enable_thinking": False} for _ in batch["query"]
        ],
    }


def check_batch(processor, collator, examples):
    """Check real CPU targets once, outside the timed training loop."""
    batch = collator(copy.deepcopy(examples))
    labels, mask = batch["labels"], batch["attention_mask"]
    if (labels[mask == 0] != -100).any():
        raise ValueError("Padding must be excluded from the loss")
    for index, example in enumerate(examples):
        prompt = processor.apply_chat_template(
            example["prompt"],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        full = processor.apply_chat_template(
            example["prompt"] + example["completion"],
            tokenize=False,
            enable_thinking=False,
        )
        if not full.startswith(prompt):
            raise ValueError("Training template does not preserve the prompt")
        target = processor.tokenizer.encode(
            full[len(prompt) :], add_special_tokens=False
        )
        attended = labels[index][mask[index].bool()]
        expected = [-100] * (len(attended) - len(target)) + target
        if attended.tolist() != expected:
            raise ValueError("Labels must supervise only the complete answer")
        if processor.tokenizer.eos_token_id not in target:
            raise ValueError("Answer must include the end-of-turn token")
        if int((labels[index, 1:] != -100).sum()) != len(target):
            raise ValueError("Shifted answer-target count is incorrect")
    print(
        f"Batch check passed: {len(examples)} real images and answer targets."
    )


def lora_config():
    # PEFT excludes the output head; explicitly exclude the whole vision tower.
    return LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
        exclude_modules=r"model\.visual\..*",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-data", action="store_true")
    parser.add_argument(
        "--output", type=Path, default=Path("logs/qwen3_5_9b_chartqa/baseline")
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument("--torch-compile", action="store_true")
    parser.add_argument("--liger", action="store_true")
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.batch_size, args.gradient_accumulation_steps) < 1:
        parser.error("Batch size and accumulation must be positive")
    if args.num_workers < 0 or args.max_steps == 0 or args.max_steps < -1:
        parser.error("Use workers >= 0 and max-steps = -1 or a positive value")
    if not args.check_data:
        if args.output.exists():
            parser.error("Choose a fresh --output directory")
        if torch.cuda.device_count() != 1:
            parser.error("Training requires exactly one visible CUDA GPU")
    set_seed(args.seed)

    # 2. Load ordinary HF datasets; transform records when they are fetched.
    # The CPU check uses val (about 50 MB), leaving train for the GPU session.
    split = "val" if args.check_data else "train"
    raw = load_split(split)
    dataset = raw.with_transform(format_batch)
    processor = AutoProcessor.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION
    )
    collator = DataCollatorForVisionLanguageModeling(
        processor=processor, max_length=None, completion_only_loss=True
    )
    check_batch(processor, collator, [dataset[i] for i in range(0, 16, 2)])
    if args.check_data:
        return  # No model weights, training or output report on this path.

    # 3. Load the base model. Only language-model LoRA adapters will be trained.
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.config.get_text_config().use_cache = False

    # 4. Configure the normal TRL trainer. No TraceML-specific training code.
    # Trainer can enable TF32 with compile; preserve the existing precision
    # policy so this experiment isolates compilation.
    tf32_policy = (
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
    )
    config = SFTConfig(
        output_dir=str(args.output),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        dataloader_num_workers=args.num_workers,
        gradient_checkpointing=not args.no_gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        # Keep TRL's output head and loss identical in both runs.
        use_liger_kernel=args.liger,
        liger_kernel_config=(
            {"fused_linear_cross_entropy": False, "rope": False}
            if args.liger
            else None
        ),
        torch_compile=args.torch_compile,
        torch_compile_mode="default" if args.torch_compile else None,
        num_train_epochs=1,
        max_steps=args.max_steps,
        learning_rate=2e-4,
        warmup_steps=20,
        bf16=True,
        max_length=None,
        packing=False,
        completion_only_loss=True,
        remove_unused_columns=False,
        logging_steps=25,
        save_strategy="no",
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
    )
    if args.torch_compile:
        (
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.allow_tf32,
        ) = tf32_policy
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=dataset,
        processing_class=processor,
        data_collator=collator,
        peft_config=lora_config(),
    )
    screen_timer = PostWarmupTimer()
    if args.max_steps > config.warmup_steps:
        trainer.add_callback(screen_timer)
    elif args.max_steps > 0:
        print("Post-warmup timing skipped because the run ends during warmup.")
    trainable = [
        name
        for name, parameter in trainer.model.named_parameters()
        if parameter.requires_grad
    ]
    if not trainable or any(
        "model.language_model." not in name or "lora_" not in name
        for name in trainable
    ):
        raise ValueError("Expected only language-model LoRA weights to train")
    trainer.model.print_trainable_parameters()

    # 5. Train and save. Native Trainer runtime includes warmup and input fetch.
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "training_config.json").write_text(
        config.to_json_string(), encoding="utf-8"
    )
    run = {
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "dataset": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "train_rows": len(raw),
        "settings": {**vars(args), "output": str(args.output)},
        "gpu": torch.cuda.get_device_name(0),
        "dtype": "bfloat16",
        "attention": "sdpa",
        "tf32": {
            "matmul": torch.backends.cuda.matmul.allow_tf32,
            "cudnn": torch.backends.cudnn.allow_tf32,
        },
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
    (args.output / "run.json").write_text(
        json.dumps(run, indent=2) + "\n", encoding="utf-8"
    )
    torch.cuda.reset_peak_memory_stats()
    result = trainer.train()
    if screen_timer.seconds is not None:
        result.metrics["post_warmup_seconds"] = screen_timer.seconds
    result.metrics["peak_allocated_gib"] = (
        torch.cuda.max_memory_allocated() / 1024**3
    )
    trainer.save_metrics("train", result.metrics)
    trainer.save_model(str(args.output / "adapter"))
    processor.save_pretrained(args.output / "adapter")

    # 6. Held-out loss is a sanity check; task accuracy is still needed to publish.
    if not args.skip_eval:
        validation = load_split("val").with_transform(format_batch)
        trainer.save_metrics("eval", trainer.evaluate(validation))


if __name__ == "__main__":
    main()
