# Speaker notes — Zstd-Optimized Autoencoder

Authors: Oussema Ben Ameur and Yacin Ben Kacem
Academic supervisor: Dr Mehrez Abdellaoui
Source commit: d79fac1f9fd7ac74c0641521f845cee67ef18150

20 slides, approximately 16–20 minutes. Problem and related work → experimental setup → architecture → baseline selection → fine-tuning results. V3 is the learned starting baseline; A is the matched additional-training control; JPEG is the external codec reference.

## 01. Zstd-Optimized Autoencoder

Introduce the two authors and Dr Mehrez Abdellaoui. The study uses an implemented residual autoencoder, selects its best reconstruction checkpoint as the baseline, and retains JPEG as an external reference. Only then do we test compression-aware fine-tuning. Class and academic year follow the project specification.

Sources:

- [Cahier_OussemaBenAmeur_YacinBenKacem.pdf](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/Cahier_OussemaBenAmeur_YacinBenKacem.pdf)

## 02. Presentation outline

The presentation contains 20 slides. We first position the problem in the literature, then describe our model and shared setup, follow the experimental sequence and baseline selection, and conclude with the controlled A/B evidence. The state-of-the-art material is context, not an additional set of reproduced benchmarks.

Sources:


## 03. Zstd-oriented neural image compression

The objective is more effective image compression using Zstd after a learned neural transform. An encoder maps the input image into latent values; those values are quantized to int8 and compressed by Zstd. We fine-tune the autoencoder so that the latents are easier for the fixed Zstd codec to compress while maintaining reconstruction quality. The decoder reconstructs an approximate image after Zstd decompression and dequantization. The overall codec is lossy; Zstd itself restores the quantized bytes exactly. We compare entropy-based fine-tuning with a follow-up using measured Zstd file sizes and finite-difference gradient estimates. Both are evaluated using measured Zstd files.

Sources:

- [Cahier_OussemaBenAmeur_YacinBenKacem.pdf](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/Cahier_OussemaBenAmeur_YacinBenKacem.pdf)
- [zae/model.py](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/zae/model.py)
- [zae/codec.py](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/zae/codec.py)
- [zae/losses.py](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/zae/losses.py)

## 04. Related work: learned image compression

Ballé, Laparra and Simoncelli (ICLR 2017) jointly optimize an autoencoder and a rate estimate, using a continuous quantization relaxation. Ballé et al. (ICLR 2018) introduce a scale hyperprior to improve the probability model of quantized latents. Minnen, Ballé and Toderici (NeurIPS 2018) combine autoregressive and hierarchical priors for entropy coding. These papers develop general learned image codecs and probability models. Our study uses the same rate–distortion principle with a specific deployment constraint: the quantized representation is stored with a fixed Zstd codec. Our entropy term is a training approximation; all reported rates use real Zstd files. These are related works, not reproduced benchmark runs.

Sources:

- [https://arxiv.org/abs/1611.01704](https://arxiv.org/abs/1611.01704)
- [https://arxiv.org/abs/1802.01436](https://arxiv.org/abs/1802.01436)
- [https://arxiv.org/abs/1809.02736](https://arxiv.org/abs/1809.02736)

## 05. Dataset and training environment

DIV2K uses 780 training, 20 internal validation and 100 held-out test images. Training samples 256-square random crops; in-training validation uses 512-square center crops; final evaluation uses full-resolution images. Earlier runs use batch 16; the new measured-size run uses batch 8. Archived environments supply software and hardware provenance for the earlier experiments; the new run was measured on this RTX 4050 Laptop GPU with 6 GB VRAM and about 16 GB system RAM, Python 3.12.14, PyTorch 2.13 and CUDA 13.0. Its total runtime was 32 minutes 58 seconds. Hydra supplies inherited presets and overrides; MLflow records parameters, metrics, environments, checkpoints and run lineage.

Sources:

- [documentation/usage.md](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/documentation/usage.md)
- [experiments/baseline_v3/training/environment.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/baseline_v3/training/environment.json)
- [experiments/zstd_actual_size/B/environment.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/zstd_actual_size/B/environment.json)
- [experiments/zstd_actual_size/results.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/zstd_actual_size/results.json)
- [zae/tracking.py](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/zae/tracking.py)

## 06. Baseline autoencoder architecture

We implemented a residual convolutional autoencoder and kept its architecture unchanged across v1, v2, v3 and A/B fine-tuning. The encoder uses four 3×3 stride-2 convolutions, each with a residual block at 128 channels, then a LeakyReLU and 128-to-64 latent head. The decoder begins with a 64-to-128 convolution and a residual block, uses three hidden Conv-to-PixelShuffle stages with residual blocks, then a final RGB PixelShuffle stage. LeakyReLU slope is 0.2. Each residual block adds its input to the output of activation, convolution, activation, convolution; there are no normalization layers. For a 256×256 crop the latent is 64×16×16. Baseline training uses continuous latents and MSE; symmetric int8 quantization and Zstd apply during file evaluation.

Sources:

- [zae/model.py](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/zae/model.py)
- [zae/codec.py](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/zae/codec.py)
- [experiments/baseline_v3/training/model_summary.txt](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/baseline_v3/training/model_summary.txt)

## 07. Experiment sequence

The order is v1, v2 and its calibration ablation, v3 selection, direct-Zstd gradient probing, matched entropy A/B fine-tuning, and a completed Zstd file-size A/B follow-up. Calibration reuse of v1 weights is an evaluation ablation rather than a new training run. V2 exposes a high-learning-rate spike. V3 improves stability and reconstruction and becomes the learned baseline; validation chooses its 29k checkpoint. The random-direction gradient diagnostic then motivates the differentiable entropy method. JPEG remains the external benchmark throughout the recorded comparisons. Calendar dates are not inferred.

Sources:

- [experiments/baseline_5k/README.md](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/baseline_5k/README.md)
- [experiments/baseline_v2/README.md](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/baseline_v2/README.md)
- [experiments/baseline_v3/README.md](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/baseline_v3/README.md)
- [experiments/zstd_finite_difference/review.md](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/zstd_finite_difference/review.md)
- [experiments/zstd_ab_finetune/README.md](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/zstd_ab_finetune/README.md)

## 08. Baseline training and selection

The chart shows measured internal-validation PSNR against training updates. V1 has 5k float32 updates and an input-decoding bottleneck. V2 caches images, uses bf16/channels-last/cuDNN tuning and trains 15k updates; peak LR 5e-4 causes a spike near step 4,050. V3 inherits the throughput and whole-image calibration changes, lowers peak LR to 3e-4, adds torch.compile and an extreme-gradient guard, and reaches 30k updates in 47.9 minutes with zero skipped updates. Highest validation PSNR within v3 selects step 29k. The table reports subsequent full-test int8+Zstd outcomes. Test PSNR improves by 5.63 dB over v1 while bpp falls by about 10%. These runs change several settings together, so the graph is not a one-factor attribution. A separate same-v1-weights calibration ablation reduces 1.700 to 1.611 bpp, motivating frozen scales.

Sources:

- [experiments/baseline_5k/training/history.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/baseline_5k/training/history.json)
- [experiments/baseline_v2/training/history.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/baseline_v2/training/history.json)
- [experiments/baseline_v3/training/history.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/baseline_v3/training/history.json)
- [experiments/baseline_v3/training/training_summary.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/baseline_v3/training/training_summary.json)
- [experiments/baseline_v3/evaluation/summary.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/baseline_v3/evaluation/summary.json)
- [experiments/baseline_v2/README.md](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/baseline_v2/README.md)

## 09. Training when file size has no gradient

Quantization and Zstd return discrete byte counts. Zstd is not a differentiable PyTorch operation and supplies no ordinary backpropagation gradient. In experiments 4 and 6 we treat the codec as a black box. Starting from a latent, add a small random perturbation and subtract the same perturbation, quantize and compress both variants, then compare the complete file sizes. The size difference together with the perturbation direction estimates a gradient: it favors moving toward the smaller-file variant. Average over pairs, convert from symbol units to latent units, and backpropagate the estimate through the encoder. This targets Gaussian-smoothed size, not an exact derivative of discrete Zstd bytes, and does not guarantee that each optimizer step reduces file size. Experiment 4 used four paired directions and found very noisy estimates; it was a diagnostic, not a completed successful A/B training run. Experiment 6 used sixteen pairs, a smaller rate weight, common trained v3 weights and quantization-aware reconstruction in a matched A/B run. More pairs reduce sampling noise but do not eliminate it. Experiment 5 instead differentiates an approximate storage cost based on entropy and measures Zstd size separately. The reconstruction term uses ordinary backpropagation through the encoder and decoder in both fine-tuning studies; the size term directly supplies an encoder gradient only.

Sources:

- [zae/losses.py](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/zae/losses.py)
- [train.py](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/train.py)
- [experiments/zstd_finite_difference/review.md](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/zstd_finite_difference/review.md)
- [experiments/zstd_ab_finetune/config.yaml](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/zstd_ab_finetune/config.yaml)
- [experiments/zstd_actual_size/PROTOCOL.md](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/zstd_actual_size/PROTOCOL.md)

## 10. First fine-tuning protocol

V3 is the selected learned starting baseline. A is the reconstruction-only fine-tuning control, given the same additional training as B. JPEG is the independent external codec curve. Both neural fine-tunes start from the identical v3 step-29k weights with fresh Adam, the same seed, crop stream, batch 16, schedule, quantization noise, scales and codec. Each gets exactly 5,000 updates with early stopping disabled; last.pt is evaluated. The LR warms up for 200 steps and decays from 1e-4 to 1e-5. Only B has a nonzero rate penalty.

Sources:

- [experiments/zstd_ab_finetune/config.yaml](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/zstd_ab_finetune/config.yaml)
- [experiments/zstd_ab_finetune/README.md](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/zstd_ab_finetune/README.md)

## 11. First fine-tuning results

These are the four recorded fine-tuning configurations at quantizer multiplier 1, all evaluated after the same 5,000 additional updates. Measured complete int8+Zstd files determine rate; PSNR and SSIM come from the same 100 full-resolution images. Lambda 0.001 is a useful compromise, not the maximum-quality run. Comparing it only to the base-step A point mixes quality and bitrate changes; the following curve comparison gives A its own coarser-quantization sweep.

Sources:

- [experiments/zstd_ab_finetune/ft_A_lambda0/test_summary.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/zstd_ab_finetune/ft_A_lambda0/test_summary.json)
- [experiments/zstd_ab_finetune/ft_B_lambda0.0003/test_summary.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/zstd_ab_finetune/ft_B_lambda0.0003/test_summary.json)
- [experiments/zstd_ab_finetune/ft_B_lambda0.001/test_summary.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/zstd_ab_finetune/ft_B_lambda0.001/test_summary.json)
- [experiments/zstd_ab_finetune/ft_B_lambda0.003/test_summary.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/zstd_ab_finetune/ft_B_lambda0.003/test_summary.json)

## 12. Rate–distortion comparison

The figure contains measured A and selected-lambda B operating points, the original selected v3 point, and the measured conventional JPEG reference curve. A gets step multipliers 1,2,4,8,16,32; selected B also has a full sweep, while the plot focuses on the useful range. At B lambda 0.001, multiplier 1, measured test PSNR is 31.815383 dB and measured rate is 0.735242 bpp. A needs 0.863085 bpp at the same PSNR by linear interpolation in log bpp: a 14.812% saving. At the same selected PSNR, interpolated JPEG needs 0.705936 bpp, so B still uses 4.151% more bits than this JPEG benchmark. These are matched-quality comparisons at the selected point. The lower B rate relative to the unswept v3 point is not presented as an equal-quality gain, since their PSNR differs. Modern literature methods are not plotted or claimed to be outperformed.

Sources:

- [experiments/zstd_ab_finetune/ab_curves.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/zstd_ab_finetune/ab_curves.json)
- [experiments/zstd_ab_finetune/jpeg_comparison.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/zstd_ab_finetune/jpeg_comparison.json)
- [experiments/references/jpeg/evaluation/jpeg_summary.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/references/jpeg/evaluation/jpeg_summary.json)
- [experiments/baseline_v3/evaluation/summary.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/baseline_v3/evaluation/summary.json)

## 13. Fine-tuning with Zstd file size

This follow-up uses the existing ZstdSizeLoss custom autograd function. Forward returns measured complete int8+Zstd file bpp, including the header. Backward compresses paired Gaussian perturbations and estimates the gradient of Gaussian-smoothed size; it is not an exact derivative through Zstd bytes and uses no entropy proxy. Both arms start from the same v3 step-29k checkpoint, use the same seed, crop stream, quantization noise, frozen scales and Zstd settings. Both train for 2,000 updates with batch 8, float32, fresh Adam, a 100-step warmup and LR 1e-4 to 1e-5. A has zero rate weight; B uses 0.0001, sigma one symbol and 16 paired directions. Final last.pt weights are evaluated. B makes 528,000 compressions across training. This was run in the ml environment on the RTX 4050 6 GB; total runtime was 32 minutes 58 seconds, with zero skipped updates.

Sources:

- [experiments/zstd_actual_size/PROTOCOL.md](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/zstd_actual_size/PROTOCOL.md)
- [experiments/zstd_actual_size/config.yaml](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/zstd_actual_size/config.yaml)
- [experiments/zstd_actual_size/results.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/zstd_actual_size/results.json)
- [zae/losses.py](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/zae/losses.py)

## 14. Zstd file-size experiment: results

Both final checkpoints were evaluated on all 100 full-resolution test images with step multipliers 1,2,4,8, plus float32 diagnostics. At multiplier one, A uses 1.539971 bpp at 33.056737 dB and SSIM 0.916869. B uses 1.423178 bpp at 33.039142 dB and SSIM 0.916263. Complete files total 54,573,285 bytes for A and 50,434,377 for B: a 7.584% size reduction with a 0.017595 dB PSNR decrease, not an equal-quality saving. Interpolation against the PSNR frontier estimates 3.23% fewer bits at matched PSNR; across comparable B points the estimate is about 3.2%. The equal-size PSNR gain at multiplier one is only 0.0126 dB, and SSIM is slightly below the reference there. With one seed and coarse steps this is preliminary evidence. All 1,200 validation/test latent round-trip checks passed. The curves use measured Zstd bytes; reconstructed-PNG diagnostic encoding is not the compressed rate.

Sources:

- [experiments/zstd_actual_size/results.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/zstd_actual_size/results.json)
- [experiments/zstd_actual_size/A/test_summary.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/zstd_actual_size/A/test_summary.json)
- [experiments/zstd_actual_size/B/test_summary.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/zstd_actual_size/B/test_summary.json)
- [experiments/zstd_actual_size/README.md](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/zstd_actual_size/README.md)

## 15. Fine-tuned reconstructions: penguin

These are measured reconstructions of held-out DIV2K image 0801.png from the Zstd file-size study. Both models have 2,000 updates from the common v3 checkpoint. The original and reconstruction panels show identical 384-square center crops from full-resolution encoding and decoding. Reconstructions are produced by quantizing, serializing, Zstd-compressing, decompressing, dequantizing and decoding, then rounding to RGB8. The reported PSNR and bpp refer to the whole image, not the crop. Error is the mean absolute RGB difference in 8-bit intensity units, displayed with the same magma scale from 0 to 32 in every panel; dark means smaller error, bright means larger error, and values above 32 saturate. No panel is normalized independently. Rows A and B denote different fine-tuning runs. Rows B ×1 and B ×8 denote the same trained model with different quantizer steps, not additional training runs. These examples illustrate individual images and do not replace the 100-image aggregate comparison.

Sources:

- [presentation/assets/visual_results/metrics.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/presentation/assets/visual_results/metrics.json)
- [presentation/build_visual_results.py](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/presentation/build_visual_results.py)
- [experiments/zstd_actual_size/A/test_per_image.csv](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/zstd_actual_size/A/test_per_image.csv)
- [experiments/zstd_actual_size/B/test_per_image.csv](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/zstd_actual_size/B/test_per_image.csv)

## 16. Fine-tuned reconstructions: flower

These are measured reconstructions of held-out DIV2K image 0803.png from the Zstd file-size study. Both models have 2,000 updates from the common v3 checkpoint. The original and reconstruction panels show identical 384-square center crops from full-resolution encoding and decoding. Reconstructions are produced by quantizing, serializing, Zstd-compressing, decompressing, dequantizing and decoding, then rounding to RGB8. The reported PSNR and bpp refer to the whole image, not the crop. Error is the mean absolute RGB difference in 8-bit intensity units, displayed with the same magma scale from 0 to 32 in every panel; dark means smaller error, bright means larger error, and values above 32 saturate. No panel is normalized independently. Rows A and B denote different fine-tuning runs. Rows B ×1 and B ×8 denote the same trained model with different quantizer steps, not additional training runs. These examples illustrate individual images and do not replace the 100-image aggregate comparison.

Sources:

- [presentation/assets/visual_results/metrics.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/presentation/assets/visual_results/metrics.json)
- [presentation/build_visual_results.py](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/presentation/build_visual_results.py)
- [experiments/zstd_actual_size/A/test_per_image.csv](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/zstd_actual_size/A/test_per_image.csv)
- [experiments/zstd_actual_size/B/test_per_image.csv](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/zstd_actual_size/B/test_per_image.csv)

## 17. Quantization trial: portrait

These are measured reconstructions of held-out DIV2K image 0855.png from the Zstd file-size study. Both models have 2,000 updates from the common v3 checkpoint. The original and reconstruction panels show identical 384-square center crops from full-resolution encoding and decoding. Reconstructions are produced by quantizing, serializing, Zstd-compressing, decompressing, dequantizing and decoding, then rounding to RGB8. The reported PSNR and bpp refer to the whole image, not the crop. Error is the mean absolute RGB difference in 8-bit intensity units, displayed with the same magma scale from 0 to 32 in every panel; dark means smaller error, bright means larger error, and values above 32 saturate. No panel is normalized independently. Rows A and B denote different fine-tuning runs. Rows B ×1 and B ×8 denote the same trained model with different quantizer steps, not additional training runs. These examples illustrate individual images and do not replace the 100-image aggregate comparison.

Sources:

- [presentation/assets/visual_results/metrics.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/presentation/assets/visual_results/metrics.json)
- [presentation/build_visual_results.py](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/presentation/build_visual_results.py)
- [experiments/zstd_actual_size/A/test_per_image.csv](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/zstd_actual_size/A/test_per_image.csv)
- [experiments/zstd_actual_size/B/test_per_image.csv](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/zstd_actual_size/B/test_per_image.csv)

## 18. Comparing the two training approaches

The outputs are directly comparable: identical architecture, frozen quantizer, Zstd settings, full-resolution test images and metrics. At a comparable low bitrate, entropy B with lambda 0.001 at multiplier one uses 0.735242 bpp at 31.815383 dB, while measured-size B at multiplier eight uses 0.753726 bpp at 30.912739 dB. The older model produces both a smaller file and better reconstruction at these two measured points. It remains the selected compression result. The Zstd file-size model reaches higher quality at higher rates, so this is not a claim of domination at every quality. Training budgets differ: entropy uses 5,000 updates times batch 16, or 80,000 crops; measured-size uses 2,000 times batch 8, or 16,000 crops, plus the expensive size probes. Training precision and schedules also differ. We can rank the delivered compression outputs, but this does not isolate which loss method is better under equal conditions.

Sources:

- [experiments/zstd_ab_finetune/ft_B_lambda0.001/test_summary.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/zstd_ab_finetune/ft_B_lambda0.001/test_summary.json)
- [experiments/zstd_actual_size/B/test_summary.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/zstd_actual_size/B/test_summary.json)
- [experiments/zstd_actual_size/config.yaml](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/zstd_actual_size/config.yaml)
- [experiments/zstd_ab_finetune/config.yaml](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/zstd_ab_finetune/config.yaml)

## 19. Conclusions and limitations

V3 is the shared starting checkpoint and JPEG is the external reference. Entropy fine-tuning remains the selected compression result, with a 14.8% interpolated saving at 31.82 dB against its own A control. The new measured-size experiment uses real Zstd bytes in its loss and finite-difference gradients, with a preliminary approximately 3.2% saving at matched PSNR against its own A control. It is a completed training experiment, unlike the earlier four-direction diagnostic. Neither experiment provides an exact derivative through Zstd. One seed, coarse quantizer sweeps, one dataset and unequal budgets across methods limit interpretation. Repeat seeds, use denser curves and match budgets before attributing method superiority.

Sources:

- [experiments/best/README.md](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/best/README.md)
- [experiments/zstd_ab_finetune/README.md](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/zstd_ab_finetune/README.md)
- [experiments/zstd_actual_size/README.md](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/zstd_actual_size/README.md)
- [experiments/zstd_actual_size/results.json](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/d79fac1f9fd7ac74c0641521f845cee67ef18150/experiments/zstd_actual_size/results.json)

## 20. Thank you

Thank the audience, credit both authors and academic supervisor Dr Mehrez Abdellaoui, and invite questions about baseline selection, residual architecture, entropy versus measured-size gradients, and fair curve comparison.

Sources:

- [https://commons.wikimedia.org/wiki/File:Logo_ENISo,_Tunisie.svg](https://commons.wikimedia.org/wiki/File:Logo_ENISo,_Tunisie.svg)
