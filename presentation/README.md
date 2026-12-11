# Zstd-Optimized Autoencoder — ENISo presentation

An English, 16:9, 15-slide presentation focused on Zstd file-size optimization and reconstructed images. Source evidence is pinned to commit `e5f6b05`; updated 11 December 2026.

**Authors:** Oussema Ben Ameur and Yacin Ben Kacem  
**Academic supervisor:** Dr Mehrez Abdellaoui  
**Institution:** École Nationale d’Ingénieurs de Sousse (ENISo)  
**Academic year:** 2026–2027

- [Editable PowerPoint](Zstd_Optimized_Autoencoder_ENISo.pptx)
- [PDF](Zstd_Optimized_Autoencoder_ENISo.pdf)
- [Speaker notes and evidence](speaker_notes.md)
- [Technical Q&A reference](technical_qa.md)
- [Baseline architecture diagram](assets/baseline_v3_architecture.png)
- [Slide manifest](slide_manifest.json)
- [Validation](validation.json)

Allow approximately 13–16 minutes.

| Slides | Content |
|---|---|
| 1–2 | Title and outline |
| 3–4 | Compression objective and related work |
| 5–6 | Dataset, environment, Hydra/MLflow, and residual autoencoder |
| 7–8 | Experiment sequence and baseline selection |
| 9 | Compact summary of experiments 4, 5 and 6; experiment 5 has one operating point and no dedicated method section |
| 10 | Non-differentiability and zeroth-order optimization: perturb → quantize/compress → compare bytes → update encoder |
| 11 | One graph comparing v3, trial 6 A/B, trial 5’s full quantizer curve, and JPEG |
| 12–14 | Original, reconstructed and error-map comparisons |
| 15 | Thank you |

The method uses measured compressed sizes to estimate the gradient of smoothed file size. The estimated gradient is then backpropagated through the encoder; no exact derivative through Zstd is claimed. The reconstruction term retains ordinary backpropagation. The four-direction diagnostic is distinguished from the sixteen-direction fine-tuning run. Sampling variance and smoothing bias remain.

The Zstd file-size study uses the common v3 checkpoint and matched A/B settings: 2,000 updates, batch 8, float32, fixed quantization scales, identical quantization noise, crops and Zstd parameters. The measured run used an RTX 4050 Laptop GPU with 6 GB VRAM and approximately 16 GB system RAM, in the ml environment. It completed in 32 minutes 58 seconds. Archived records preserve the provenance of earlier runs.

The three image slides use identical 384×384 center crops. The first two compare the saved A and B fine-tuning runs. The third compares quantizer steps ×1 and ×8 for the same B model, not additional training runs. Error is the mean absolute RGB difference in RGB8 units, shown on the same 0–32 scale for every map. Bright regions have larger errors; values above 32 saturate. PSNR and bitrate captions refer to full images. Reconstruction sizes and quality were verified against the saved test CSVs after restoring the Zstd-compressed latent bytes. These examples do not replace the aggregate evaluation on all 100 full-resolution test images.

[Visual metrics and provenance](assets/visual_results/metrics.json)

## Rebuild

Presentation dependencies are separate from model dependencies:

```bash
python3 -m venv /tmp/zae-presentation-env
/tmp/zae-presentation-env/bin/pip install -r presentation/requirements-presentation.txt
/tmp/zae-presentation-env/bin/python presentation/build_presentation.py
libreoffice -env:UserInstallation=file:///tmp/zae-lo-presentation \
  --headless --convert-to pdf --outdir presentation \
  presentation/Zstd_Optimized_Autoencoder_ENISo.pptx
```

The deck builds from committed measurements and image assets without training or inference. To regenerate the image assets, provide the DIV2K test images and both fine-tuning checkpoints, then run:

```bash
/home/gnar/ml/.venv/bin/python presentation/build_visual_results.py
```

Slides have editable text and tables, embedded notes, white backgrounds, Source Serif Pro headings, Source Sans Pro body text and a restrained red accent. The PDF preserves the reviewed fonts and layout. The ENISo logo attribution is in [assets/eniso_attribution.txt](assets/eniso_attribution.txt).

The comparison graph uses mean test PSNR versus measured complete file bpp. Trial
6 A and B curves connect their four measured quantizer settings. Trial 5 B at
λ = 0.001 includes all six quantizer multipliers (1, 2, 4, 8, 16, 32), and all
12 JPEG quality settings are shown. The rate axis is logarithmic to include the
full measured range without clipping coarse-quantizer points. V3 remains one
recorded operating point. All use
the same 100 full-resolution images. Budgets differ across trials, and the
figure is not an equal-budget comparison of training methods.
