# Reference results

Shared codec benchmarks live here so the baseline and fine-tuning studies can use the
same measurements. Experiment-specific comparison plots live with their experiments.

| Reference | Measurements |
|---|---|
| [JPEG](jpeg/README.md) | Pillow/libjpeg rate–distortion sweep on the 100 held-out DIV2K images. [Summary curve](jpeg/evaluation/jpeg_summary.json) · [Per-image results](jpeg/evaluation/jpeg_per_image.csv) |

Add future reference codecs in their own folders here. Keep the measurement settings,
summary, and per-image results together so experiments can link to the same run.
