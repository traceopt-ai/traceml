# Case studies

Measured write-ups and reproduction packages using TraceML. Each linked
investigation documents its workload, environment, methodology and limitations.

## Measured case studies

| Case study | Workload | Finding | Result |
|---|---|---|---|
| [Qwen3.5-9B LoRA on ChartQA](qwen3_5_9b_chartqa/) | TRL SFT, one RTX PRO 6000 Blackwell | Two loader workers removed most of the remaining input wait | Full recipe reduced training from 93.02 to 51.92 minutes |
| [LeRobot dataset regression](lerobot_v3_image_regression/README.md) | ACT with LeRobot v3 image data, one NVIDIA L4 | An upstream dataset-access regression dominated input wait | INPUT-BOUND → COMPUTE-BOUND; step time fell 92.2% and 92.4% across reversed-order pairs |
| [ResNet-18 input pipeline](resnet18_input_bound/) | ResNet-18, single T4 | Synchronous image loading left the GPU idle | 43.8% lower step time after fixing the input pipeline |
| [RF-DETR Nano training](rfdetr_nano_training/) | RF-DETR Nano with COCO, one and four T4s | Input loading kept up; DDP added time mainly in backward | 60.5 images/s on four T4s; 3.26x weak scaling |
| [RF-DETR non-JPEG release regression](rfdetr_input_pipeline_regression/) | RF-DETR Nano, one NVIDIA L4 | RF-DETR 1.11.0 added input wait while GPU compute became faster | 14.8% slower steps; 1.11.1 restored the baseline |
| [Lightning DataLoader startup](lightning_dataloader_startup/) | ResNet-18 on Imagenette, one RTX 5050 Laptop | Restarting four workers cost about 10 s per epoch, which TraceML does not count | Persistent workers cut later epochs from 30 s to 19 s |

## Adding a case study

A case study should state the question, record the exact workload and
environment, explain the measurement boundaries, and report the result with its
limits. When it evaluates a change, hold unrelated settings constant and include
the before/after wall-clock measurement.

Keep datasets and raw telemetry out of git. Commit the reproduction code and the
small result needed to support the write-up.
