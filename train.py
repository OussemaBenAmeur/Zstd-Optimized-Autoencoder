"""Train a baseline; Hydra config and all run artifacts are recorded in MLflow."""
import csv
import json
import logging
import math
import random
import time
from pathlib import Path

import hydra
import mlflow
import numpy as np
import torch
import torch.nn.functional as F
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf
from PIL import Image
from torch.utils.data import DataLoader

from zae.codec import calibration_path
from zae.data import TrainingCrops, center_crop, decode_all, load_rgb, manifest, split_paths
from zae.early_stopping import EarlyStopping
from zae.losses import ZstdSizeLoss, entropy_bpp
from zae.metrics import encode_padded, psnr, round_rgb, ssim
from zae.model import AutoEncoder
from zae.tracking import (choose_device, log_context, seed_everything, sha256,
                          setup_tracking, validate_config, write_json)

log = logging.getLogger("train")


def learning_rate(step, cfg):
    if step < cfg.warmup_steps:
        return cfg.learning_rate * (step + 1) / cfg.warmup_steps
    # Reaches the configured minimum on the last update.
    progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps - 1)
    return cfg.minimum_learning_rate + 0.5 * (cfg.learning_rate - cfg.minimum_learning_rate) * (
        1 + math.cos(math.pi * min(progress, 1)))


@torch.inference_mode()
def validate(model, images, batch_size, device, quantized=None):
    """quantized: optional (size_loss, lambda_rate) to also measure the stored int8 + Zstd path."""
    model.eval()
    psnrs, ssims, latents = [], [], []
    q_psnrs, q_ssims, q_mses, q_bpps = [], [], [], []
    for start in range(0, len(images), batch_size):
        x = torch.stack(images[start:start + batch_size]).to(device)
        h, w = x.shape[-2:]
        z = encode_padded(model, x)
        reconstruction = round_rgb(model.decode(z)[..., :h, :w])
        psnrs.extend(psnr(reconstruction, x).tolist())
        ssims.extend(ssim(reconstruction, x).tolist())
        latents.append(z.flatten().float().cpu())
        if quantized is not None:
            size_loss = quantized[0]
            step = size_loss.scales.to(device)
            symbols = (z.float() / step).round().clamp(-size_loss.qmax, size_loss.qmax)
            q_reconstruction = round_rgb(model.decode(symbols * step)[..., :h, :w])
            q_psnrs.extend(psnr(q_reconstruction, x).tolist())
            q_ssims.extend(ssim(q_reconstruction, x).tolist())
            q_mses.extend((q_reconstruction - x).square().flatten(1).mean(1).tolist())
            q_bpps.extend(size_loss.measure(z.float().cpu() / size_loss.scales, h, w).tolist())
    model.train()
    z = torch.cat(latents)
    magnitude = z.abs()
    # Latent scale matters for the later quantization/Zstd study, so it is tracked from the start.
    sample = magnitude if magnitude.numel() <= 16_000_000 else magnitude[::magnitude.numel() // 16_000_000 + 1]
    record = {}
    if quantized is not None:
        record = {"val_psnr_int8": sum(q_psnrs) / len(q_psnrs), "val_ssim_int8": sum(q_ssims) / len(q_ssims),
                  "val_zstd_bpp": sum(q_bpps) / len(q_bpps),
                  "val_rd_loss": sum(q_mses) / len(q_mses) + quantized[1] * sum(q_bpps) / len(q_bpps)}
    return {**record, "val_psnr": sum(psnrs) / len(psnrs), "val_ssim": sum(ssims) / len(ssims),
            "val_psnr_min": min(psnrs), "val_psnr_max": max(psnrs),
            "val_psnr_std": float(np.std(psnrs)), "val_ssim_min": min(ssims),
            "latent_mean": z.mean().item(), "latent_std": z.std().item(),
            "latent_abs_p999": torch.quantile(sample, 0.999).item(), "latent_abs_max": magnitude.max().item()}


@torch.inference_mode()
def reconstruction_examples(model, images, names, device):
    model.eval()
    examples = []
    for image, name in zip(images, names):
        x = image.unsqueeze(0).to(device)
        h, w = x.shape[-2:]
        reconstruction = round_rgb(model.decode(encode_padded(model, x))[..., :h, :w])
        examples.append({"name": name, "psnr": psnr(reconstruction, x).item(), "ssim": ssim(reconstruction, x).item(),
                         "original": x[0].permute(1, 2, 0).cpu().numpy(),
                         "reconstruction": reconstruction[0].permute(1, 2, 0).cpu().numpy()})
    model.train()
    return examples


@torch.inference_mode()
def save_validation_examples(model, images, count, directory, step, device):
    """Original on the left, float32-latent reconstruction on the right."""
    directory.mkdir(parents=True, exist_ok=True)
    was_training = model.training
    model.eval()
    examples = []
    try:
        for index, image in enumerate(images[:count]):
            x = image.unsqueeze(0).to(device)
            h, w = x.shape[-2:]
            reconstruction = round_rgb(model.decode(encode_padded(model, x))[..., :h, :w])
            pair = torch.cat((round_rgb(x[0]), reconstruction[0]), dim=-1)
            array = pair.mul(255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
            filename = f"validation_{index + 1:02d}.png"
            Image.fromarray(array).save(directory / filename)
            examples.append({"file": filename, "validation_index": index,
                             "psnr_db": psnr(reconstruction, x).item(),
                             "ssim": ssim(reconstruction, x).item()})
        write_json(directory / "index.json", {"checkpoint_step": step, "examples": examples})
    finally:
        model.train(was_training)


def save_checkpoint(path, model, optimizer, step, best, cfg, data_manifest, history,
                    early_stopping, training_log_state, performance=None):
    state = {
        "model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
        "best_psnr": best, "model_config": OmegaConf.to_container(cfg.model),
        "config": OmegaConf.to_container(cfg, resolve=True), "manifest": data_manifest,
        "history": history, "run_id": mlflow.active_run().info.run_id,
        "early_stopping": early_stopping.state_dict(),
        "training_log_state": training_log_state,
        # Wall-clock measurements are kept apart from the reproducible training history.
        "performance": performance or [],
        "torch_rng": torch.get_rng_state(), "numpy_rng": np.random.get_state(),
        "python_rng": random.getstate(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def check_resume(checkpoint, cfg, data_manifest):
    saved = checkpoint["config"]
    # Paths and hardware can change between PCs; the experiment and data must agree.
    for section in ["model", "training", "validation"]:
        current = OmegaConf.to_container(cfg[section], resolve=True)
        previous = dict(saved[section])
        if section == "training":
            # Checkpoints from earlier experiment branches omit these inactive defaults.
            previous.setdefault("skip_update_grad_norm", None)
            previous.setdefault("init_checkpoint", None)
            previous.setdefault("quantization_noise", False)
            for settings in (current, previous):
                settings.pop("resume_checkpoint", None)
                if "zstd_loss" in settings:
                    loss = settings["zstd_loss"] = dict(settings["zstd_loss"])
                    loss.setdefault("gradient", "finite_difference")
                    if loss.get("calibration_file"):
                        loss["calibration_file"] = calibration_path(loss["calibration_file"]).resolve()
        elif section == "validation":
            for settings in (current, previous):
                settings.pop("save_examples", None)  # Preview output has no effect on training.
        if current != previous:
            raise ValueError(f"Cannot resume with changed {section} settings")
    for field in ["crop_size", "horizontal_flip"]:
        if cfg.data[field] != saved["data"][field]:
            raise ValueError(f"Cannot resume with changed data.{field}")
    if cfg.experiment.seed != saved["experiment"]["seed"]:
        raise ValueError("Cannot resume with changed seed")
    if data_manifest != checkpoint["manifest"]:
        raise ValueError("Dataset contents or split changed since checkpoint")
    if checkpoint.get("early_stopping", {}).get("stopped", False):
        raise ValueError("Checkpoint has already early-stopped; start a new experiment to change the policy")


def clock(seconds):
    seconds = int(max(0, seconds))
    return f"{seconds // 3600:d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def parameter_count(module):
    return sum(p.numel() for p in module.parameters())


def describe_run(cfg, out, device, model, data_manifest, start, checkpoint):
    t, v = cfg.training, cfg.validation
    rule = "=" * 88
    log.info(rule)
    log.info("Experiment '%s': %s", cfg.experiment.name, cfg.experiment.description)
    log.info("Output directory: %s", out)
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        log.info("Device: %s (%s, %.1f GiB, compute capability %d.%d)", device, properties.name,
                 properties.total_memory / 2 ** 30, properties.major, properties.minor)
    else:
        log.info("Device: %s (%d CPU threads)", device, torch.get_num_threads())
    log.info("PyTorch %s | CUDA %s | cuDNN %s | float32 matmul precision '%s'", torch.__version__,
             torch.version.cuda, torch.backends.cudnn.version(), torch.get_float32_matmul_precision())
    log.info("Dataset %s… under %s: %d train / %d validation / %d test images",
             data_manifest["dataset_id"][:12], Path(cfg.data.root).expanduser().resolve(),
             len(data_manifest["train"]), len(data_manifest["validation"]), len(data_manifest["test"]))
    log.info("Validation images: %s", ", ".join(Path(p).name for p in data_manifest["validation"]))
    factor = model.factor
    channels = cfg.model.latent_channels
    log.info("Model: %s, %d hidden / %d latent channels, %d downsampling stages (factor %d)",
             cfg.model.name, cfg.model.hidden_channels, channels, cfg.model.downsampling_stages, factor)
    log.info("Parameters: %s total = %s encoder + %s decoder (%.2f MiB float32 decoder)",
             f"{parameter_count(model):,}", f"{parameter_count(model.encoder):,}",
             f"{parameter_count(model.decoder):,}", 4 * parameter_count(model.decoder) / 2 ** 20)
    crop = cfg.data.crop_size
    log.info("Latent for a %d² crop: %d×%d×%d = %.4f values/pixel -> %.2f bpp float32, %.2f bpp int8 "
             "before Zstd", crop, channels, crop // factor, crop // factor, channels / factor ** 2,
             32 * channels / factor ** 2, 8 * channels / factor ** 2)
    crops = t.max_steps * t.batch_size
    log.info("Budget: up to %s steps × batch %d = %s random %d² crops (≈%.0f visits per training image)",
             f"{t.max_steps:,}", t.batch_size, f"{crops:,}", crop, crops / len(data_manifest["train"]))
    log.info("Optimizer: Adam, lr %.2e, linear warmup %d steps, cosine to %.1e, gradient clip %.2f, loss %s",
             t.learning_rate, t.warmup_steps, t.minimum_learning_rate, t.gradient_clip, t.loss)
    log.info("Spike guard: %s", "off" if t.skip_update_grad_norm is None else
             f"skip updates with gradient norm > {t.skip_update_grad_norm}")
    es = t.early_stopping
    log.info("Validation: every %d steps on %d center crops of %d²; best checkpoint by %s; early stopping %s",
             v.every_steps, len(data_manifest["validation"]), v.crop_size, v.checkpoint_metric,
             f"on (patience {es.patience} checks, min gain {es.min_delta} dB)" if es.enabled else "off")
    log.info("Data loader: %d workers, images %s, horizontal flip %s; logging every %d steps",
             cfg.runtime.num_workers, "decoded once into RAM" if cfg.data.cache_images else "decoded per sample",
             cfg.data.horizontal_flip, cfg.tracking.log_every_steps)
    log.info("Runtime: training precision %s (validation/evaluation always float32), cudnn.benchmark %s, "
             "channels_last %s, torch.compile %s", cfg.runtime.precision, cfg.runtime.cudnn_benchmark,
             cfg.runtime.channels_last, cfg.runtime.compile)
    if checkpoint:
        log.info("RESUMING from %s at step %d (best val PSNR %.3f dB, patience %d/%d)",
                 cfg.training.resume_checkpoint, start, checkpoint["best_psnr"],
                 checkpoint["early_stopping"]["bad_checks"], es.patience)
    log.info("MLflow run %s at %s", mlflow.active_run().info.run_id, mlflow.get_tracking_uri())
    log.info("Resolved configuration:\n%s", OmegaConf.to_yaml(cfg, resolve=True).rstrip())
    log.info(rule)


def write_model_summary(model, path):
    lines = [str(model), "", f"{'parameter':60s} {'shape':>22s} {'count':>12s}"]
    for name, parameter in model.named_parameters():
        lines.append(f"{name:60s} {str(tuple(parameter.shape)):>22s} {parameter.numel():>12,}")
    lines.append(f"{'total':60s} {'':>22s} {parameter_count(model):>12,}")
    Path(path).write_text("\n".join(lines) + "\n")


def refresh_plots(cfg, out, history, performance, examples, step, final=False):
    """Plot failures are reported but never interrupt a training run."""
    if not cfg.tracking.plots:
        return
    try:
        from zae import plots
        directory = out / "plots"
        title = f"{cfg.experiment.name} — step {step:,}" + (" (final)" if final else "")
        curves = plots.training_curves(history, performance, directory / "training_curves.png", title,
                                       OmegaConf.to_container(cfg.training.early_stopping),
                                       cfg.training.gradient_clip)
        mlflow.log_artifact(str(curves), "plots")
        if examples:
            grid = plots.reconstruction_grid(examples, directory / "reconstructions" / f"step_{step:06d}.png",
                                             f"Validation reconstructions — step {step:,}")
            mlflow.log_artifact(str(grid), "plots/reconstructions")
    except Exception:  # noqa: BLE001 - diagnostics must not cost a long run
        log.exception("Plotting failed at step %d; training continues", step)


@hydra.main(version_base="1.3", config_path="configs", config_name="config")
def main(cfg):
    validate_config(cfg)
    seed_everything(cfg.experiment.seed, cfg.runtime.cpu_threads)
    device = choose_device(cfg.runtime.device)
    if cfg.runtime.precision == "bfloat16_mixed" and device.type != "cuda":
        raise ValueError("runtime.precision=bfloat16_mixed requires a CUDA device")
    torch.backends.cudnn.benchmark = cfg.runtime.cudnn_benchmark
    memory_format = torch.channels_last if cfg.runtime.channels_last else torch.contiguous_format
    out = Path(HydraConfig.get().runtime.output_dir)
    log.info("Hashing dataset contents and building the split manifest…")
    data_manifest = manifest(cfg)
    model = AutoEncoder(**OmegaConf.to_container(cfg.model)).to(device, memory_format=memory_format)
    size_loss = ZstdSizeLoss.from_config(cfg, data_manifest) if cfg.training.loss == "mse_zstd" else None
    rate_gradient = OmegaConf.select(cfg, "training.zstd_loss.gradient", default="finite_difference")
    noise = cfg.training.quantization_noise
    step_size = size_loss.scales.to(device) if size_loss is not None else None

    def forward_train(x):
        """Encoder, optional additive-uniform quantization noise (one frozen step), decoder."""
        z = model.encode(x)
        decoder_input = z.float() + (torch.rand_like(z, dtype=torch.float32) - 0.5) * step_size if noise else z
        return model.decode(decoder_input), z, decoder_input

    # The compiled wrapper shares parameters with `model`; validation and checkpoints use `model`.
    train_model = torch.compile(forward_train) if cfg.runtime.compile else forward_train
    init_sha = None
    if cfg.training.init_checkpoint and not cfg.training.resume_checkpoint:
        initial = torch.load(cfg.training.init_checkpoint, map_location="cpu", weights_only=False)
        if initial["model_config"] != OmegaConf.to_container(cfg.model):
            raise ValueError("init_checkpoint architecture differs from the configured model")
        if initial["manifest"] != data_manifest:
            raise ValueError("init_checkpoint was trained on a different dataset or split")
        model.load_state_dict(initial["model"])
        init_sha = sha256(cfg.training.init_checkpoint)
        log.info("Initialized weights from %s (step %d, sha256 %s…); optimizer and schedule start fresh",
                 cfg.training.init_checkpoint, initial["step"], init_sha[:12])
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.training.learning_rate)
    early_stopping = EarlyStopping(**OmegaConf.to_container(cfg.training.early_stopping))
    start, best, history, checkpoint, performance = 0, -float("inf"), [], None, []
    if cfg.training.resume_checkpoint:
        checkpoint = torch.load(cfg.training.resume_checkpoint, map_location="cpu", weights_only=False)
        check_resume(checkpoint, cfg, data_manifest)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        for state in optimizer.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to(device)
        start, best, history = checkpoint["step"], checkpoint["best_psnr"], checkpoint["history"]
        performance = checkpoint.get("performance", [])
        early_stopping.load_state_dict(checkpoint["early_stopping"])
        if start >= cfg.training.max_steps:
            raise ValueError("Checkpoint already reached max_steps; no training is needed")
        torch.set_rng_state(checkpoint["torch_rng"])
        np.random.set_state(checkpoint["numpy_rng"])
        random.setstate(checkpoint["python_rng"])
        if device.type == "cuda" and checkpoint["cuda_rng"]:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])

    validation_paths = split_paths(cfg, data_manifest, "validation")
    monitor = [center_crop(load_rgb(p), cfg.validation.crop_size) for p in validation_paths]
    sample_count = min(cfg.tracking.reconstruction_samples, len(monitor))
    sample_images, sample_names = monitor[:sample_count], [p.name for p in validation_paths[:sample_count]]
    train_paths = split_paths(cfg, data_manifest, "train")
    cached = None
    if cfg.data.cache_images:
        cache_start = time.perf_counter()
        cached = decode_all(train_paths, cfg.runtime.cpu_threads * 2)
        log.info("Decoded %d training images into RAM in %.1fs (%.2f GiB uint8)", len(cached),
                 time.perf_counter() - cache_start, sum(x.numel() for x in cached) / 2 ** 30)
    dataset = TrainingCrops(train_paths, cfg.data.crop_size,
                            cfg.training.max_steps * cfg.training.batch_size,
                            cfg.experiment.seed, cfg.data.horizontal_flip, cached)
    # DataLoader gets a separate generator so its worker setup does not perturb model RNG.
    loader = DataLoader(dataset, batch_size=cfg.training.batch_size,
                        sampler=range(start * cfg.training.batch_size, len(dataset)),
                        num_workers=cfg.runtime.num_workers, pin_memory=device.type == "cuda",
                        generator=torch.Generator().manual_seed(cfg.experiment.seed))
    setup_tracking(cfg)
    run_args = {"run_id": checkpoint["run_id"]} if checkpoint else {"run_name": cfg.experiment.name}
    with mlflow.start_run(**run_args, log_system_metrics=cfg.tracking.system_metrics):
        log_context(cfg, out, data_manifest, "training", device)
        describe_run(cfg, out, device, model, data_manifest, start, checkpoint)
        if init_sha:
            mlflow.set_tags({"init_checkpoint_sha256": init_sha})
        log.info("Loss: %s%s | quantization noise at decoder input: %s", cfg.training.loss,
                 f" (lambda {cfg.training.zstd_loss.lambda_rate}, rate gradient {rate_gradient})"
                 if size_loss is not None else "", noise)
        write_model_summary(model, out / "model_summary.txt")
        mlflow.log_artifact(str(out / "model_summary.txt"))
        mlflow.log_metric("model_parameters", parameter_count(model))
        mlflow.log_metric("encoder_parameters", parameter_count(model.encoder))
        mlflow.log_metric("decoder_parameters", parameter_count(model.decoder))
        mlflow.log_metric("model_weight_bytes", sum(p.numel() * p.element_size() for p in model.parameters()))
        mlflow.log_metric("decoder_weight_bytes", sum(p.numel() * p.element_size() for p in model.decoder.parameters()))
        model.train()
        pending = checkpoint["training_log_state"] if checkpoint else {}
        accumulated, count = pending.get("loss_sum", 0.0), pending.get("batches", 0)
        grad_sum, grad_max = pending.get("grad_sum", 0.0), pending.get("grad_max", 0.0)
        skipped_updates = pending.get("skipped_updates", 0)
        rate_sum = pending.get("zstd_bpp_sum", 0.0)
        measured_bpp = float("nan")
        completed_steps, stop_reason = start, "max_steps"
        max_steps = cfg.training.max_steps
        session_start = window_start = time.perf_counter()
        window_steps, data_seconds, validation_seconds = 0, 0.0, 0.0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        log.info("Training from step %d to at most %d…", start, max_steps)
        fetch_start = time.perf_counter()
        for step, x in enumerate(loader, start):
            data_seconds += time.perf_counter() - fetch_start
            x = x.to(device, non_blocking=True).contiguous(memory_format=memory_format)
            lr = learning_rate(step, cfg.training)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16,
                                enabled=cfg.runtime.precision == "bfloat16_mixed"):
                reconstructed, z, decoder_input = train_model(x)
            # The loss and the optimizer state stay in float32.
            mse = F.mse_loss(reconstructed.float(), x)
            loss = mse
            lambda_rate = cfg.training.zstd_loss.lambda_rate if size_loss is not None else 0
            if size_loss is not None and rate_gradient == "finite_difference":
                # Only the loss observes quantized/compressed copies.
                rate_input = z if lambda_rate else z.detach()
                rate = size_loss(rate_input, *x.shape[-2:])
                loss = mse + lambda_rate * rate
                rate_sum += rate.detach().item()
            elif size_loss is not None:
                # Differentiable whole-latent byte entropy of the (noisy) symbols drives the gradient.
                units = decoder_input.float() / step_size
                rate = entropy_bpp(units if lambda_rate else units.detach(), *x.shape[-2:], size_loss.qmax).mean()
                loss = mse + lambda_rate * rate
                rate_sum += rate.detach().item()
                if (step + 1) % cfg.tracking.log_every_steps == 0 or step + 1 == cfg.training.max_steps:
                    # Real stored size of this batch (rounded, un-noised latent), for logging.
                    measured_bpp = size_loss.measure(z.detach().float().cpu() / size_loss.scales,
                                                     *x.shape[-2:]).mean().item()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss at step {step + 1}")
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.gradient_clip,
                                                  error_if_nonfinite=True)
            grad_value = grad.item()
            skip_limit = cfg.training.skip_update_grad_norm
            if skip_limit is not None and grad_value > skip_limit:
                # A clipped spike still pollutes Adam's moment estimates; dropping the step protects them.
                skipped_updates += 1
                log.warning("Skipped update at step %d: gradient norm %.3g > %.3g (skipped so far: %d)",
                            step + 1, grad_value, skip_limit, skipped_updates)
                optimizer.zero_grad(set_to_none=True)
            else:
                optimizer.step()
            accumulated += mse.item()
            count += 1
            grad_sum += grad_value
            grad_max = max(grad_max, grad_value)
            window_steps += 1
            done = step + 1
            completed_steps = done
            validation_record, should_stop = None, False
            if done % cfg.validation.every_steps == 0 or done == max_steps:
                validation_start = time.perf_counter()
                validation_record = validate(model, monitor, cfg.validation.batch_size, device,
                                             (size_loss, lambda_rate) if size_loss is not None else None)
                validation_seconds = time.perf_counter() - validation_start
                validation_duration = validation_seconds
                should_stop = early_stopping.update(validation_record["val_psnr"])
            # Flush the final training window even when stopping between logging intervals.
            if done % cfg.tracking.log_every_steps == 0 or done == max_steps or should_stop:
                mean_mse = accumulated / count
                record = {"train_mse": mean_mse, "train_psnr": -10 * math.log10(mean_mse),
                          "learning_rate": lr, "gradient_norm": grad_value,
                          "gradient_norm_mean": grad_sum / count, "gradient_norm_max": grad_max}
                if size_loss is not None and rate_gradient == "finite_difference":
                    record.update({"train_zstd_bpp": rate_sum / count,
                                   "train_loss": mean_mse + lambda_rate * rate_sum / count})
                elif size_loss is not None:
                    record.update({"train_entropy_bpp": rate_sum / count, "train_zstd_bpp": measured_bpp,
                                   "train_loss": mean_mse + lambda_rate * rate_sum / count})
                mlflow.log_metrics(record, step=done)
                history.append({"step": done, **record})
                now = time.perf_counter()
                elapsed = now - window_start - validation_seconds
                speed = window_steps / max(elapsed, 1e-9)
                timing = {"step": done, "steps_per_second": speed,
                          "images_per_second": speed * cfg.training.batch_size,
                          "data_wait_fraction": min(1.0, data_seconds / max(elapsed, 1e-9)),
                          "session_elapsed_seconds": now - session_start}
                if device.type == "cuda":
                    timing["gpu_memory_allocated_gib"] = torch.cuda.memory_allocated(device) / 2 ** 30
                    timing["gpu_memory_peak_gib"] = torch.cuda.max_memory_allocated(device) / 2 ** 30
                    torch.cuda.reset_peak_memory_stats(device)
                performance.append(timing)
                mlflow.log_metrics({f"perf_{k}": v for k, v in timing.items() if k != "step"}, step=done)
                gpu = (f" | GPU mem {timing['gpu_memory_allocated_gib']:.2f}/{timing['gpu_memory_peak_gib']:.2f} GiB"
                       if device.type == "cuda" else "")
                log.info("[train] step %d/%d (%5.1f%%) | mse %.6f (%.2f dB) | lr %.2e | grad mean %.3f max %.3f"
                         " | %.2f it/s, %.1f crops/s | data wait %2.0f%%%s | elapsed %s ETA %s",
                         done, max_steps, 100 * done / max_steps, mean_mse, record["train_psnr"], lr,
                         record["gradient_norm_mean"], grad_max, speed, timing["images_per_second"],
                         100 * timing["data_wait_fraction"], gpu, clock(now - session_start),
                         clock((max_steps - done) / max(speed, 1e-9)))
                if "train_entropy_bpp" in record:
                    log.info("[rate]  step %d/%d | entropy estimate %.4f bpp | real Zstd (this batch) %.4f bpp | "
                             "loss %.6f", done, max_steps, record["train_entropy_bpp"], record["train_zstd_bpp"],
                             record["train_loss"])
                previous_mse = [r["train_mse"] for r in history[:-1] if "train_mse" in r]
                if grad_max > 100 * cfg.training.gradient_clip or (previous_mse and mean_mse > 10 * previous_mse[-1]):
                    log.warning("Possible divergence at step %d: window max gradient norm %.3g (clip %.3g), "
                                "window MSE %.3g vs %.3g before", done, grad_max, cfg.training.gradient_clip,
                                mean_mse, previous_mse[-1] if previous_mse else float("nan"))
                accumulated, count, grad_sum, grad_max = 0.0, 0, 0.0, 0.0
                rate_sum = 0.0
                window_start, window_steps, data_seconds, validation_seconds = now, 0, 0.0, 0.0
            if validation_record is not None:
                record = {**validation_record,
                          "early_stopping_bad_checks": early_stopping.bad_checks,
                          "early_stopping_reference_psnr": early_stopping.reference_psnr}
                mlflow.log_metrics(record, step=done)
                previous = [r["val_psnr"] for r in history if "val_psnr" in r]
                history.append({"step": done, **record})
                improved = record["val_psnr"] > best
                best = max(best, record["val_psnr"])
                state = {"loss_sum": accumulated, "batches": count, "grad_sum": grad_sum, "grad_max": grad_max,
                         "skipped_updates": skipped_updates}
                if size_loss is not None:
                    state["zstd_bpp_sum"] = rate_sum
                if improved:
                    save_checkpoint(out / "best.pt", model, optimizer, done, best, cfg, data_manifest, history,
                                    early_stopping, state, performance)
                    mlflow.log_artifact(str(out / "best.pt"), "checkpoints")
                    if cfg.validation.save_examples:
                        previews = out / "validation_examples"
                        save_validation_examples(model, monitor, cfg.validation.save_examples,
                                                 previews, done, device)
                        mlflow.log_artifacts(str(previews), "validation_examples")
                save_checkpoint(out / "last.pt", model, optimizer, done, best, cfg, data_manifest, history,
                                early_stopping, state, performance)
                mlflow.log_artifact(str(out / "last.pt"), "checkpoints")
                delta = f"{record['val_psnr'] - previous[-1]:+.3f}" if previous else "first"
                extra = (f" (min {record['val_psnr_min']:.2f}, max {record['val_psnr_max']:.2f})"
                         if "val_psnr_min" in record else "")
                latent = (f" | latent std {record['latent_std']:.3f}, |z| p99.9 {record['latent_abs_p999']:.3f}"
                          if "latent_std" in record else "")
                if "val_psnr_int8" in record:
                    latent += (f" | int8 {record['val_psnr_int8']:.3f} dB / SSIM {record['val_ssim_int8']:.4f} at "
                               f"{record['val_zstd_bpp']:.4f} bpp Zstd, RD loss {record['val_rd_loss']:.6f}")
                log.info("[val]   step %d/%d | PSNR %.3f dB (Δ %s)%s | SSIM %.5f | best %.3f dB%s | patience "
                         "%d/%d (ref %.3f dB)%s | %.1fs", done, max_steps, record["val_psnr"], delta, extra,
                         record["val_ssim"], best, " ★ new best, saved best.pt" if improved else "",
                         early_stopping.bad_checks, early_stopping.patience, early_stopping.reference_psnr,
                         latent, validation_duration)
                examples = (reconstruction_examples(model, sample_images, sample_names, device)
                            if cfg.tracking.plots and sample_count else [])
                refresh_plots(cfg, out, history, performance, examples, done)
                if should_stop and done < max_steps:
                    stop_reason = "early_stopping"
                    log.info("Early stopping at step %d: %d validation checks without a PSNR gain > %s dB.",
                             done, early_stopping.bad_checks, early_stopping.min_delta)
                    break
            fetch_start = time.perf_counter()
        # Keep the best artifact accessible locally after a resume even if it never improved.
        if not (out / "best.pt").exists():
            mlflow.artifacts.download_artifacts(run_id=mlflow.active_run().info.run_id,
                                               artifact_path="checkpoints/best.pt", dst_path=str(out))
        write_json(out / "history.json", history)
        with (out / "history.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=sorted({k for row in history for k in row}))
            writer.writeheader()
            writer.writerows(history)
        write_json(out / "performance.json", performance)
        for name in ["history.json", "history.csv", "performance.json"]:
            mlflow.log_artifact(str(out / name))
        mlflow.set_tags({"stop_reason": stop_reason, "stopped_early": str(stop_reason == "early_stopping").lower()})
        mlflow.log_metrics({"completed_steps": completed_steps, "best_val_psnr": best, "skipped_updates": skipped_updates,
                            "stopped_early": int(stop_reason == "early_stopping")}, step=completed_steps)
        best_step = max((r for r in history if "val_psnr" in r), key=lambda r: r["val_psnr"], default={})
        write_json(out / "training_summary.json", {"steps": completed_steps,
                   "max_steps": cfg.training.max_steps, "stop_reason": stop_reason,
                   "stopped_early": stop_reason == "early_stopping", "early_stopping": early_stopping.state_dict(),
                   "early_stopping_config": OmegaConf.to_container(cfg.training.early_stopping),
                   "gradient_clip": cfg.training.gradient_clip, "skipped_updates": skipped_updates,
                   "best_val_psnr": best, "best_step": best_step.get("step"),
                   "best_val_ssim": best_step.get("val_ssim"),
                   "session_seconds": time.perf_counter() - session_start,
                   "run_id": mlflow.active_run().info.run_id})
        mlflow.log_artifact(str(out / "training_summary.json"))
        refresh_plots(cfg, out, history, performance, [], completed_steps, final=True)
        rule = "=" * 88
        log.info(rule)
        log.info("Finished: %d/%d steps, stop reason '%s', session time %s", completed_steps, max_steps,
                 stop_reason, clock(time.perf_counter() - session_start))
        if best_step:
            log.info("Best validation: %.3f dB PSNR, SSIM %.5f at step %d -> %s", best,
                     best_step["val_ssim"], best_step["step"], out / "best.pt")
        log.info("Plots: %s", out / "plots")
        log.info("Next: python evaluate.py evaluation.checkpoint=%s", (out / "best.pt").resolve())
        log.info(rule)
        log_file = out / f"{HydraConfig.get().job.name}.log"
        if log_file.is_file():
            mlflow.log_artifact(str(log_file), "logs")
        print(json.dumps({"output_dir": str(out), "run_id": mlflow.active_run().info.run_id}), flush=True)


if __name__ == "__main__":
    main()
