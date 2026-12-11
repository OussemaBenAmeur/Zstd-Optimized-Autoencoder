# Speaker notes — Zstd-Optimized Autoencoder

Authors: Oussema Ben Ameur and Yacin Ben Kacem
Academic supervisor: Dr Mehrez Abdellaoui
Source commit: e5f6b0580caa51c8a712ad282dd004c72aacacc0

15 slides, approximately 13–16 minutes. Problem and related work → setup → architecture → baseline selection → trial summary → zeroth-order optimization → codec comparison graph → image comparisons → thank you. V3 is the learned starting baseline; A is the matched additional-training control; JPEG is the external codec reference.

## 01. Zstd-Optimized Autoencoder

Introduce the two authors and Dr Mehrez Abdellaoui. The study uses an implemented residual autoencoder, selects its best reconstruction checkpoint as the baseline, and retains JPEG as an external reference. Only then do we test compression-aware fine-tuning. Class and academic year follow the project specification.

Sources:

- [Cahier_OussemaBenAmeur_YacinBenKacem.pdf](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/Cahier_OussemaBenAmeur_YacinBenKacem.pdf)

## 02. Presentation outline

The presentation contains 15 slides. We first position the problem in the literature, then describe our model and shared setup, follow the experimental sequence and baseline selection, and conclude with the controlled A/B evidence. The state-of-the-art material is context, not an additional set of reproduced benchmarks.

Sources:


## 03. Zstd-oriented neural image compression

The objective is more effective image compression using Zstd after a learned neural transform. An encoder maps the input image into latent values; those values are quantized to int8 and compressed by Zstd. We fine-tune the autoencoder so that the latents are easier for the fixed Zstd codec to compress while maintaining reconstruction quality. The decoder reconstructs an approximate image after Zstd decompression and dequantization. The overall codec is lossy; Zstd itself restores the quantized bytes exactly. We optimize measured Zstd file size using zeroth-order gradient estimates and evaluate both file size and reconstruction quality.

Sources:

- [Cahier_OussemaBenAmeur_YacinBenKacem.pdf](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/Cahier_OussemaBenAmeur_YacinBenKacem.pdf)
- [zae/model.py](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/zae/model.py)
- [zae/codec.py](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/zae/codec.py)
- [zae/losses.py](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/zae/losses.py)

## 04. Related work: learned image compression

Ballé, Laparra and Simoncelli (ICLR 2017) jointly optimize an autoencoder and a rate estimate, using a continuous quantization relaxation. Ballé et al. (ICLR 2018) introduce a scale hyperprior to improve the probability model of quantized latents. Minnen, Ballé and Toderici (NeurIPS 2018) combine autoregressive and hierarchical priors for entropy coding. These papers develop general learned image codecs and probability models. Our study uses the same rate–distortion principle with a specific deployment constraint: the quantized representation is stored with a fixed Zstd codec. Our main experiment estimates a gradient from measured Zstd file sizes; all reported rates use real Zstd files. These are related works, not reproduced benchmark runs.

Sources:

- [https://arxiv.org/abs/1611.01704](https://arxiv.org/abs/1611.01704)
- [https://arxiv.org/abs/1802.01436](https://arxiv.org/abs/1802.01436)
- [https://arxiv.org/abs/1809.02736](https://arxiv.org/abs/1809.02736)

## 05. Dataset and training environment

DIV2K uses 780 training, 20 internal validation and 100 held-out test images. Training samples 256-square random crops; in-training validation uses 512-square center crops; final evaluation uses full-resolution images. Earlier runs use batch 16; the new measured-size run uses batch 8. Archived environments supply software and hardware provenance for the earlier experiments; the new run was measured on this RTX 4050 Laptop GPU with 6 GB VRAM and about 16 GB system RAM, Python 3.12.14, PyTorch 2.13 and CUDA 13.0. Its total runtime was 32 minutes 58 seconds. Hydra supplies inherited presets and overrides; MLflow records parameters, metrics, environments, checkpoints and run lineage.

Sources:

- [documentation/usage.md](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/documentation/usage.md)
- [experiments/baseline_v3/training/environment.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/experiments/baseline_v3/training/environment.json)
- [experiments/zstd_actual_size/B/environment.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/experiments/zstd_actual_size/B/environment.json)
- [experiments/zstd_actual_size/results.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/experiments/zstd_actual_size/results.json)
- [zae/tracking.py](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/zae/tracking.py)

## 06. Baseline autoencoder architecture

We implemented a residual convolutional autoencoder and kept its architecture unchanged across v1, v2, v3 and A/B fine-tuning. The encoder uses four 3×3 stride-2 convolutions, each with a residual block at 128 channels, then a LeakyReLU and 128-to-64 latent head. The decoder begins with a 64-to-128 convolution and a residual block, uses three hidden Conv-to-PixelShuffle stages with residual blocks, then a final RGB PixelShuffle stage. LeakyReLU slope is 0.2. Each residual block adds its input to the output of activation, convolution, activation, convolution; there are no normalization layers. For a 256×256 crop the latent is 64×16×16. Baseline training uses continuous latents and MSE; symmetric int8 quantization and Zstd apply during file evaluation.

Sources:

- [zae/model.py](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/zae/model.py)
- [zae/codec.py](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/zae/codec.py)
- [experiments/baseline_v3/training/model_summary.txt](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/experiments/baseline_v3/training/model_summary.txt)

## 07. Experiment sequence

The order is v1, v2 and its calibration ablation, v3 selection, direct-Zstd gradient probing, matched entropy A/B fine-tuning, and a completed Zstd file-size A/B follow-up. Calibration reuse of v1 weights is an evaluation ablation rather than a new training run. V2 exposes a high-learning-rate spike. V3 improves stability and reconstruction and becomes the learned baseline; validation chooses its 29k checkpoint. The random-direction gradient diagnostic then motivates the differentiable entropy method. JPEG remains the external benchmark throughout the recorded comparisons. Calendar dates are not inferred.

Sources:

- [experiments/baseline_5k/README.md](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/experiments/baseline_5k/README.md)
- [experiments/baseline_v2/README.md](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/experiments/baseline_v2/README.md)
- [experiments/baseline_v3/README.md](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/experiments/baseline_v3/README.md)
- [experiments/zstd_finite_difference/review.md](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/experiments/zstd_finite_difference/review.md)
- [experiments/zstd_ab_finetune/README.md](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/experiments/zstd_ab_finetune/README.md)

## 08. Baseline training and selection

The chart shows measured internal-validation PSNR against training updates. V1 has 5k float32 updates and an input-decoding bottleneck. V2 caches images, uses bf16/channels-last/cuDNN tuning and trains 15k updates; peak LR 5e-4 causes a spike near step 4,050. V3 inherits the throughput and whole-image calibration changes, lowers peak LR to 3e-4, adds torch.compile and an extreme-gradient guard, and reaches 30k updates in 47.9 minutes with zero skipped updates. Highest validation PSNR within v3 selects step 29k. The table reports subsequent full-test int8+Zstd outcomes. Test PSNR improves by 5.63 dB over v1 while bpp falls by about 10%. These runs change several settings together, so the graph is not a one-factor attribution. A separate same-v1-weights calibration ablation reduces 1.700 to 1.611 bpp, motivating frozen scales.

Sources:

- [experiments/baseline_5k/training/history.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/experiments/baseline_5k/training/history.json)
- [experiments/baseline_v2/training/history.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/experiments/baseline_v2/training/history.json)
- [experiments/baseline_v3/training/history.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/experiments/baseline_v3/training/history.json)
- [experiments/baseline_v3/training/training_summary.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/experiments/baseline_v3/training/training_summary.json)
- [experiments/baseline_v3/evaluation/summary.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/experiments/baseline_v3/evaluation/summary.json)
- [experiments/baseline_v2/README.md](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/experiments/baseline_v2/README.md)

## 09. Fine-tuning experiments

Experiment 4 is a diagnostic of estimating a file-size gradient with four paired Gaussian directions. Its estimates were very noisy; it is not a completed successful training sweep. Experiment 5 used an estimated storage cost and is retained only as a table entry: its selected operating point is 0.735242 bpp at 31.815383 dB. The project now focuses on experiment 6, where measured Zstd bytes define the rate penalty and zeroth-order estimates supply its encoder gradient. Both experiment-6 arms start from the common v3 weights and use identical crops, frozen scales, quantization noise and codec; each trains for 2,000 updates with batch 8 and float32. A has zero rate weight and B uses 0.0001. At the base quantizer, A measures 1.539971 bpp and 33.056737 dB; B measures 1.423178 bpp and 33.039142 dB. This is 7.584% smaller with a 0.017595 dB drop, not an equal-quality saving. The run took 32 minutes 58 seconds on the RTX 4050 6 GB. Fine-tuned outcomes use all 100 full-resolution test images. Budgets differ across experiments, so this table does not isolate the better loss method.

Sources:

- [experiments/zstd_finite_difference/review.md](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/experiments/zstd_finite_difference/review.md)
- [experiments/zstd_ab_finetune/ft_B_lambda0.001/test_summary.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/experiments/zstd_ab_finetune/ft_B_lambda0.001/test_summary.json)
- [experiments/zstd_actual_size/PROTOCOL.md](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/experiments/zstd_actual_size/PROTOCOL.md)
- [experiments/zstd_actual_size/results.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/experiments/zstd_actual_size/results.json)

## 10. Zeroth-order optimization

Zstd and quantization return discrete byte counts; the codec supplies no ordinary backpropagation gradient. We therefore use zeroth-order optimization: infer a gradient direction from function values, here measured compressed file sizes. In quantized-symbol units, perturb the latent in opposite directions, quantize and Zstd-compress both variants, and compare complete file byte counts. Combine the size difference with the perturbation direction, average over random pairs, and convert the estimate back to latent units. Send this estimated gradient through the encoder with a custom autograd backward. The gradient targets Gaussian-smoothed file size, not an exact derivative through discrete Zstd bytes. The reconstruction MSE still uses ordinary backpropagation through encoder and decoder. Experiment 4 found that four pairs were too noisy. Experiment 6 uses sixteen pairs per image, a smaller size weight, trained v3 initialization and quantization-aware reconstruction. More pairs reduce sampling variance but do not remove smoothing bias or guarantee improvement at every update. Sigma is one quantized symbol, and the decoder receives uniform quantization-scale noise during fine-tuning.

Sources:

- [zae/losses.py](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/zae/losses.py)
- [train.py](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/train.py)
- [experiments/zstd_actual_size/PROTOCOL.md](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/experiments/zstd_actual_size/PROTOCOL.md)
- [experiments/zstd_finite_difference/review.md](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/experiments/zstd_finite_difference/review.md)

## 11. v3, Zstd fine-tuning trials and JPEG

All points come from saved measurements on the same 100 full-resolution DIV2K test images. Lower bits per pixel means smaller complete files; higher mean image PSNR means better reconstruction. V3 is shown at its recorded int8+Zstd operating point, 1.530628 bpp and 33.046795 dB. Trial 6 A and B each have measured quantizer multipliers 1,2,4,8, connected as curves. A is the matched reconstruction-only fine-tuning control; B adds the measured Zstd file-size penalty. Their architecture, frozen scales and Zstd settings agree. Trial 5 B at lambda 0.001 now shows its complete measured quantizer sweep: multipliers 1,2,4,8,16,32. All six points are included, including the low-quality coarse settings. Its base operating point remains 0.735242 bpp at 31.815383 dB. No extra method section is introduced. JPEG is the shared measured Pillow/libjpeg benchmark with 4:2:0 subsampling and optimized tables. All twelve measured JPEG quality settings are shown. The horizontal axis is logarithmic to cover the entire measured rate range without clipping the very low-rate trial-5 points. The v3 marker nearly overlaps the highest-rate A point because their recorded rates and PSNR are very close; no points are moved or jittered. Lines connect measured settings, not new measurements. Trial 4 has no completed test curve and is not plotted. Training budgets differ across trials, so the figure compares delivered codecs rather than isolating the effect of each training method. All neural sizes include the Zstd latent-file metadata; shared decoder weights are reported separately.

Sources:

- [experiments/baseline_v3/evaluation/summary.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/experiments/baseline_v3/evaluation/summary.json)
- [experiments/zstd_actual_size/A/test_summary.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/experiments/zstd_actual_size/A/test_summary.json)
- [experiments/zstd_actual_size/B/test_summary.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/experiments/zstd_actual_size/B/test_summary.json)
- [experiments/zstd_ab_finetune/ft_B_lambda0.001/test_summary.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/experiments/zstd_ab_finetune/ft_B_lambda0.001/test_summary.json)
- [experiments/references/jpeg/evaluation/jpeg_summary.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/experiments/references/jpeg/evaluation/jpeg_summary.json)

## 12. Fine-tuned reconstructions: penguin

These are measured reconstructions of held-out DIV2K image 0801.png from the Zstd file-size study. Both models have 2,000 updates from the common v3 checkpoint. The original and reconstruction panels show identical 384-square center crops from full-resolution encoding and decoding. Reconstructions are produced by quantizing, serializing, Zstd-compressing, decompressing, dequantizing and decoding, then rounding to RGB8. The reported PSNR and bpp refer to the whole image, not the crop. Error is the mean absolute RGB difference in 8-bit intensity units, displayed with the same magma scale from 0 to 32 in every panel; dark means smaller error, bright means larger error, and values above 32 saturate. No panel is normalized independently. Rows A and B denote different fine-tuning runs. Rows B ×1 and B ×8 denote the same trained model with different quantizer steps, not additional training runs. These examples illustrate individual images and do not replace the 100-image aggregate comparison.

Sources:

- [presentation/assets/visual_results/metrics.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/presentation/assets/visual_results/metrics.json)
- [presentation/build_visual_results.py](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/presentation/build_visual_results.py)
- [experiments/zstd_actual_size/A/test_per_image.csv](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/experiments/zstd_actual_size/A/test_per_image.csv)
- [experiments/zstd_actual_size/B/test_per_image.csv](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/experiments/zstd_actual_size/B/test_per_image.csv)

## 13. Fine-tuned reconstructions: flower

These are measured reconstructions of held-out DIV2K image 0803.png from the Zstd file-size study. Both models have 2,000 updates from the common v3 checkpoint. The original and reconstruction panels show identical 384-square center crops from full-resolution encoding and decoding. Reconstructions are produced by quantizing, serializing, Zstd-compressing, decompressing, dequantizing and decoding, then rounding to RGB8. The reported PSNR and bpp refer to the whole image, not the crop. Error is the mean absolute RGB difference in 8-bit intensity units, displayed with the same magma scale from 0 to 32 in every panel; dark means smaller error, bright means larger error, and values above 32 saturate. No panel is normalized independently. Rows A and B denote different fine-tuning runs. Rows B ×1 and B ×8 denote the same trained model with different quantizer steps, not additional training runs. These examples illustrate individual images and do not replace the 100-image aggregate comparison.

Sources:

- [presentation/assets/visual_results/metrics.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/presentation/assets/visual_results/metrics.json)
- [presentation/build_visual_results.py](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/presentation/build_visual_results.py)
- [experiments/zstd_actual_size/A/test_per_image.csv](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/experiments/zstd_actual_size/A/test_per_image.csv)
- [experiments/zstd_actual_size/B/test_per_image.csv](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/experiments/zstd_actual_size/B/test_per_image.csv)

## 14. Quantization trial: portrait

These are measured reconstructions of held-out DIV2K image 0855.png from the Zstd file-size study. Both models have 2,000 updates from the common v3 checkpoint. The original and reconstruction panels show identical 384-square center crops from full-resolution encoding and decoding. Reconstructions are produced by quantizing, serializing, Zstd-compressing, decompressing, dequantizing and decoding, then rounding to RGB8. The reported PSNR and bpp refer to the whole image, not the crop. Error is the mean absolute RGB difference in 8-bit intensity units, displayed with the same magma scale from 0 to 32 in every panel; dark means smaller error, bright means larger error, and values above 32 saturate. No panel is normalized independently. Rows A and B denote different fine-tuning runs. Rows B ×1 and B ×8 denote the same trained model with different quantizer steps, not additional training runs. These examples illustrate individual images and do not replace the 100-image aggregate comparison.

Sources:

- [presentation/assets/visual_results/metrics.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/presentation/assets/visual_results/metrics.json)
- [presentation/build_visual_results.py](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/presentation/build_visual_results.py)
- [experiments/zstd_actual_size/A/test_per_image.csv](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/experiments/zstd_actual_size/A/test_per_image.csv)
- [experiments/zstd_actual_size/B/test_per_image.csv](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/e5f6b0580caa51c8a712ad282dd004c72aacacc0/experiments/zstd_actual_size/B/test_per_image.csv)

## 15. Thank you

Thank the audience, credit both authors and academic supervisor Dr Mehrez Abdellaoui, and invite questions about zeroth-order file-size optimization, reconstruction quality and the displayed error maps.

Sources:

- [https://commons.wikimedia.org/wiki/File:Logo_ENISo,_Tunisie.svg](https://commons.wikimedia.org/wiki/File:Logo_ENISo,_Tunisie.svg)
