# Zstd-Optimized Autoencoder — ENISo presentation

An English, 16:9 presentation based on repository snapshot `568e2fa`, updated on 11 December 2026 with the completed actual-Zstd-size experiment.

**Authors:** Oussema Ben Ameur and Yacin Ben Kacem  
**Academic supervisor:** Dr Mehrez Abdellaoui  
**Institution:** École Nationale d’Ingénieurs de Sousse (ENISo)  
**Academic year:** 2026–2027

- [Editable PowerPoint](Zstd_Optimized_Autoencoder_ENISo.pptx)
- [PDF presentation](Zstd_Optimized_Autoencoder_ENISo.pdf)
- [Speaker notes and slide-by-slide evidence](speaker_notes.md)
- [Brief technical Q&A](technical_qa.md)
- [Baseline v3 architecture diagram](assets/baseline_v3_architecture.png) — [SVG](assets/baseline_v3_architecture.svg) · [PDF](assets/baseline_v3_architecture.pdf); includes the full stage sequence, tensor shapes, residual skip and PixelShuffle example.
- [Slide content manifest](slide_manifest.json)
- [Rebuild script](build_presentation.py)

The 17-slide version follows the research process: state the reconstruction/storage problem, position it in the literature, train and refine our own architecture, select v3 as the learned baseline, retain JPEG as the external benchmark, and then test controlled A/B fine-tuning. Experiment tables remain central; the figures explain baseline selection and the measured quality–size tradeoffs. The latent-symbol histogram slide has been removed; the storage-cost estimate is introduced only briefly as one training tool.

Allow approximately 14–17 minutes. The structure is:

| Slides | Purpose |
|---|---|
| 1–2 | Title, authors, supervisor and outline |
| 3 | Image → fine-tuned autoencoder → int8 quantization → Zstd; reconstruction quality and file size define the objective |
| 4 | Related work: Ballé et al. 2017 and 2018; Minnen et al. 2018; general entropy regularization versus measured-Zstd-size optimization |
| 5–6 | Dataset, hardware, environment, Hydra and MLflow first; baseline architecture second |
| 7 | Timeline: v1 → v2/calibration → v3 → gradient probe → entropy A/B → actual-size A/B |
| 8 | Validation-learning curves and test-result table explain v3 selection |
| 9–11 | Reconstruction/storage objective, first matched A/B protocol and measured fine-tuning results |
| 12 | Quality–size curves for A, selected B, JPEG and the v3 starting point |
| 13–15 | Actual-size protocol, measured test curves, and comparison with the entropy study |
| 16–17 | Conclusion, limits and final thank-you slide |

The timeline describes trial order and the reasoning behind each transition; calendar dates are not inferred. The calibration ablation reuses v1 weights rather than representing another training run. V3's step-29,000 checkpoint was chosen by validation PSNR; the accompanying table reports subsequent test measurements. V3 is the selected learned starting baseline; A is the equally fine-tuned reconstruction-only control; JPEG is an independent external codec benchmark.

The related-work section covers [Ballé et al. 2017](https://arxiv.org/abs/1611.01704), [Ballé et al. 2018](https://arxiv.org/abs/1802.01436), and [Minnen et al. 2018](https://arxiv.org/abs/1809.02736). These optimize general learned image codecs. Our study instead fine-tunes an autoencoder for a fixed int8 + Zstd codec. Conventional JPEG is the external benchmark; the related papers are not reproduced experiments.

The new actual-size run was measured on an **RTX 4050 Laptop GPU with 6 GB VRAM and approximately 16 GB system RAM**, with Python 3.12.14, PyTorch 2.13.0 and CUDA 13.0 in the existing ml environment. The new study uses batch 8, float32 and 2,000 updates per arm; the entropy study uses batch 16 and 5,000 updates per arm. Archived environment records retain their original hardware and package provenance rather than being relabeled as the new machine.

Hydra provides YAML presets, configuration inheritance, CLI overrides and resolved run settings. MLflow tracks parameters, quality/rate metrics, system metrics, environment information, checkpoints, plots and training/evaluation lineage.

Every slide has embedded PowerPoint speaker notes. The separate Markdown notes contain the same explanations and links pinned to the source commit. Diagrams, tables and slide text are editable. The rate–distortion plot is rendered from committed JSON measurements by the rebuild script.

The headline is **14.8% fewer bits at approximately 31.82 dB PSNR**, relative to Model A's interpolated rate–distortion curve. It is distinct from comparing A and B at one quantizer setting, which changes quality. The entropy branch trains on a general entropy estimate and reports actual Zstd sizes. The new completed actual-size study uses real Zstd bytes as the loss and paired finite-difference gradient estimates: 7.58% smaller default files with a 0.0176 dB PSNR drop, or approximately 3.2% fewer bits at matched PSNR by interpolation. These estimates are preliminary. The deck distinguishes this completed 16-direction study from the earlier unsuccessful four-direction gradient diagnostic. It does not claim an exact derivative through Zstd. The older entropy model remains the selected compression result; unequal training budgets prevent attributing method superiority to the loss alone.

## Rebuild

Use a separate presentation environment; these packages are not additions to the model's runtime dependencies.

```bash
python3 -m venv /tmp/zae-presentation-env
/tmp/zae-presentation-env/bin/pip install -r presentation/requirements-presentation.txt
/tmp/zae-presentation-env/bin/python presentation/build_presentation.py
libreoffice -env:UserInstallation=file:///tmp/zae-lo-presentation \
  --headless --convert-to pdf --outdir presentation \
  presentation/Zstd_Optimized_Autoencoder_ENISo.pptx
```

The new visual system uses white backgrounds throughout, Source Serif Pro headings, Source Sans Pro body text, a restrained red accent, and open tables with thin rules. Titles and captions use technical wording. The restored cover autoencoder illustration and ENISo logo occupy separate areas, and all author/supervisor names use the same font size and regular weight. Charts share the deck palette. PowerPoint may substitute fonts when unavailable; the PDF preserves the reviewed layout. The original logo SVG is included, along with [its source and attribution](assets/eniso_attribution.txt). The deck reads saved measurements; rebuilding it does not run training or evaluation.

The build checks that cited local evidence exists, verifies key numbers against JSON artifacts, and checks slide element boundaries. The PDF was rendered and visually reviewed. [Validation details](validation.json) record the final artifact checks.
