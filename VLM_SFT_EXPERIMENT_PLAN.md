# ChartQA LoRA training experiment

The original question was whether a single-GPU TRL fine-tune could take at
least 20% less training time for the same work, with acceptable answer quality.
The [case study and reproduction commands](examples/case_studies/qwen3_5_9b_chartqa/README.md)
report the measured Blackwell runs.

## Comparison protocol

- Pin the model and dataset revisions, train on the full ChartQA training
  split, and keep the data order, effective batch, image policy, loss and
  learning-rate schedule fixed.
- Screen one change at a time. Start each run from the base model. Measure
  updates 21–220, including input fetch, and repeat promising settings.
- Compare complete training-loop times over one epoch. Score the saved
  adapters on the same 1,920 validation questions using generated answers.
  Report memory use and settings that failed as well as improvements.

The original quality criterion was at most one percentage point of accuracy
loss across three paired seeds. The published comparison covers one seed.
Repeated full-epoch runs with TraceML off, additional seeds, and the reserved
test split remain open for a stronger speed or quality claim.
