# Case studies

Measured write-ups and reproduction packages using TraceML. Each linked
investigation documents its workload, environment, methodology and limitations.

## Measured case studies

| Case study | Workload | Finding | Result |
|---|---|---|---|
| [PyTorch 2.10 DataLoader slowdown](pytorch_dataloader_2_10/) | Synthetic CNN with GPU-resident input, one RTX PRO 6000 Blackwell Server Edition | Reproduced the slowdown and identified a TraceML gap in displaying available phase timings | Native loader-on steps rose from 13.818 to 34.784 ms (2.52×); loader-off baseline stayed near 10.3 ms |
| [LeRobot dataset regression](lerobot_v3_image_regression/README.md) | ACT with LeRobot v3 image data, one NVIDIA L4 | An upstream dataset-access regression dominated input wait | INPUT-BOUND → COMPUTE-BOUND; step time fell 92.2% and 92.4% across reversed-order pairs |
| [ResNet-18 input pipeline](resnet18_input_bound/) | ResNet-18, single T4 | Synchronous image loading left the GPU idle | 43.8% lower step time after fixing the input pipeline |
| [RF-DETR Nano training](rfdetr_nano_training/) | RF-DETR Nano with COCO, one and four T4s | Input loading kept up; DDP added time mainly in backward | 60.5 images/s on four T4s; 3.26x weak scaling |
| [RF-DETR non-JPEG release regression](rfdetr_input_pipeline_regression/) | RF-DETR Nano, one NVIDIA L4 | RF-DETR 1.11.0 added input wait while GPU compute became faster | 14.8% slower steps; 1.11.1 restored the baseline |

## Adding a case study

A case study should state the question, record the exact workload and
environment, explain the measurement boundaries, and report the result with its
limits. When it evaluates a change, hold unrelated settings constant and include
the before/after wall-clock measurement.

Keep datasets and raw telemetry out of git. Commit the reproduction code and the
small result needed to support the write-up.

Use one folder under `examples/case_studies/<case-name>/` for each case:

- `README.md` is the complete write-up: question and answer, measured results,
  workload and environment, reproduction commands, TraceML observations, limits.
- Keep the runnable script and any required configuration beside it. Add a
  notebook only when interactive analysis helps the reader.
- Include a small evidence file with the measurements behind the published
  numbers and their provenance. Put complete run outputs under `logs/` and keep
  them outside git.

Add a row here once measurements are available and a short link in
[`docs/case-studies.md`](../../docs/case-studies.md). Keep the full narrative in
the case folder so documentation and later posts can refer to the same source.
