# JPEG reference

This Pillow/libjpeg sweep uses optimized Huffman tables and 4:2:0 chroma subsampling
on the same 100 held-out DIV2K images as the autoencoder evaluations. It measures
complete JPEG file sizes and computes PSNR and SSIM against the original RGB8
images. The baselines and A/B study use this shared curve.

Run the benchmark from the repository root with `python jpeg_reference.py`.
The recorded [configuration](evaluation/config.yaml), [per-image measurements](evaluation/jpeg_per_image.csv),
and [summary curve](evaluation/jpeg_summary.json) are saved here. The shared entry point and
current JPEG defaults live at the paths below.

- [JPEG measurement script](../../../jpeg_reference.py)
- [Shared dataset and JPEG settings](../../baseline_5k/config.yaml)
