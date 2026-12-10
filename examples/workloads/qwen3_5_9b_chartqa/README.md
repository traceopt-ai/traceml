# Qwen3.5-9B LoRA SFT on ChartQA

[Run the Blackwell case study](../../case_studies/qwen3_5_9b_chartqa/README.md)
for setup, the worker comparison, and the full training and validation commands.

- [train.py](train.py) loads the pinned model and ChartQA split, applies LoRA
  to the language model, and trains with TRL `SFTTrainer`. The vision tower is
  frozen. Only answer tokens and their end marker contribute to the loss.
  The case-study runner sets batch size and accumulation explicitly.
- [evaluate.py](evaluate.py) loads a saved adapter and generates one answer per
  question. It uses greedy decoding with thinking off. Scoring accepts any
  reference answer, using trimmed, case-insensitive text matching or 5%
  relative tolerance for numbers. [ChartQA scoring method](https://aclanthology.org/2022.findings-acl.177.pdf)

After the install step, run this from the repository root for an optional CPU
check. It checks the prompts and loss mask on eight real validation examples.

```bash
traceml run examples/workloads/qwen3_5_9b_chartqa/train.py --args --check-data
```
