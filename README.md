# Zstd-Optimized Autoencoder

Learned image compression with int8 latents and Zstd.

![Model B uses 14.8% fewer bits at 31.82 dB PSNR. A DIV2K sample shows the original, Model A, and Model B side by side.](experiments/zstd_ab_finetune/best_result.png)

[Setup](documentation/usage.md) · [Best runs](experiments/best/README.md) · [A/B report](experiments/zstd_ab_finetune/README.md) · [Reference benchmarks](experiments/references/README.md)

[Zstd file-size experiment](experiments/zstd_actual_size/README.md): measured-file-size fine-tuning, with a preliminary 3.2% bitrate saving at matched PSNR against its matched control. [Presentation](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/tree/main/presentation) · [Source ZIP](https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/main/Zstd-Optimized-Autoencoder-source.zip)
