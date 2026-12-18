from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from PIL import Image
from torch.utils.data import DataLoader

from src.models.auxiliary_heads import temporal_smoothness_loss
from src.training.losses import (
    apply_binary_mask_loss_weight,
    focal_cross_entropy,
    multiclass_accuracy,
    temporal_change_weight,
    vae_kl_loss,
)


def frames_to_one_hot(
    frames: torch.Tensor,
    num_colors: int,
    *,
    dtype: torch.dtype = torch.float32,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if frames.ndim != 4:
        raise ValueError(f"Expected frames with shape (B, T, H, W), got {tuple(frames.shape)}")

    if frames.dtype != torch.long:
        frames = frames.long()
    expected_shape = (frames.shape[0], num_colors, frames.shape[1], frames.shape[2], frames.shape[3])
    if (
        out is None
        or out.shape != expected_shape
        or out.dtype != dtype
        or out.device != frames.device
    ):
        out = torch.empty(expected_shape, dtype=dtype, device=frames.device)
    out.zero_()
    out.scatter_(1, frames.unsqueeze(1), 1)
    return out


def apply_palette_index_augmentation(
    frames: torch.Tensor,
    *,
    sample_prob: float = 1.0,
    replacement_prob: float,
    replacement_probs: torch.Tensor,
) -> torch.Tensor:
    if frames.ndim != 4:
        raise ValueError(f"Expected frames with shape (B, T, H, W), got {tuple(frames.shape)}")
    if not (0.0 <= sample_prob <= 1.0):
        raise ValueError("sample_prob must be in [0, 1]")
    if not (0.0 <= replacement_prob <= 1.0):
        raise ValueError("replacement_prob must be in [0, 1]")
    if sample_prob == 0.0 or replacement_prob == 0.0:
        return frames
    if replacement_probs.ndim != 1:
        raise ValueError("replacement_probs must be a 1D tensor")

    num_classes = int(replacement_probs.numel())
    if num_classes <= 0:
        raise ValueError("replacement_probs must not be empty")
    probs = replacement_probs.to(device=frames.device, dtype=torch.float32)
    probs_sum = probs.sum()
    if probs_sum <= 0:
        raise ValueError("replacement_probs must sum to a positive value")
    probs = probs / probs_sum

    if frames.dtype.is_floating_point or frames.dtype.is_complex:
        raise ValueError("frames must contain integer palette indices")
    if int(frames.max().item()) >= num_classes or int(frames.min().item()) < 0:
        raise ValueError("frames contain palette indices outside the augmentation distribution")

    sample_mask = torch.rand((frames.shape[0], 1, 1, 1), device=frames.device) < sample_prob
    if not bool(sample_mask.any()):
        return frames

    replace_mask = sample_mask & (torch.rand(frames.shape, device=frames.device) < replacement_prob)
    replace_count = int(replace_mask.sum().item())
    if replace_count == 0:
        return frames

    augmented = frames.clone()
    sampled = torch.multinomial(probs, num_samples=replace_count, replacement=True)
    augmented[replace_mask] = sampled.to(device=frames.device, dtype=frames.dtype)
    return augmented

def save_video_preview(
    path: Path,
    frames: torch.Tensor,
    logits: torch.Tensor,
    palette: torch.Tensor,
    max_frames: int = 8,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = frames[0, :max_frames].detach().cpu()
    recon = logits[0, :, :max_frames].argmax(dim=0).detach().cpu()
    palette_u8 = (palette.detach().cpu().clamp(0.0, 1.0).numpy() * 255.0).astype(np.uint8)

    target_rgb = palette_u8[frames.numpy()]
    recon_rgb = palette_u8[recon.numpy()]
    rows = [np.concatenate([target_rgb[idx], recon_rgb[idx]], axis=1) for idx in range(target_rgb.shape[0])]
    Image.fromarray(np.concatenate(rows, axis=0)).save(path)


def evaluate_video_vae(
    model: torch.nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    num_colors: int,
    kl_weight: float,
    kl_free_bits: float = 0.0,
    onehot_dtype: torch.dtype = torch.float32,
    focal_gamma: float = 0.0,
    temporal_change_boost: float = 0.0,
    sprite_mask_loss_weight: float = 1.0,
    eval_latent_noise_std: float = 0.0,
    next_frame_predictor: torch.nn.Module | None = None,
    next_frame_weight: float = 0.0,
    temporal_smooth_weight: float = 0.0,
    accelerator: Accelerator | None = None,
    aggregate_losses: bool = False,
    autocast_enabled: bool = False,
    autocast_dtype: torch.dtype = torch.bfloat16,
) -> tuple[dict[str, float], tuple[torch.Tensor, torch.Tensor] | None]:
    model.eval()
    decode_model = accelerator.unwrap_model(model) if accelerator is not None else model
    aux_modules = [next_frame_predictor]
    module_modes = [
        (module, module.training)
        for module in aux_modules
        if isinstance(module, torch.nn.Module)
    ]
    for module, _was_training in module_modes:
        module.eval()
    recon_losses: list[float] = []
    accuracies: list[float] = []
    sprite_correct = 0.0
    sprite_total = 0.0
    noisy_accuracies: list[float] = []
    noisy_sprite_correct = 0.0
    noisy_sprite_total = 0.0
    latent_stds: list[float] = []
    latent_kurtoses: list[float] = []
    latent_max_abs = 0.0
    kl_losses: list[float] = []
    raw_kl_losses: list[float] = []
    next_frame_losses: list[float] = []
    temporal_smooth_losses: list[float] = []
    preview: tuple[torch.Tensor, torch.Tensor] | None = None
    onehot_buffer: torch.Tensor | None = None
    noise_gen = torch.Generator(device=device) if eval_latent_noise_std > 0.0 else None
    if noise_gen is not None:
        noise_gen.manual_seed(12345)

    def autocast_context():
        if accelerator is not None:
            return accelerator.autocast()
        if not autocast_enabled:
            return nullcontext()
        return torch.autocast(device_type="cuda", dtype=autocast_dtype)

    with torch.no_grad():
        for batch in loader:
            frames = batch["frames"].to(device, non_blocking=True).long()
            model_input = frames_to_one_hot(frames, num_colors, dtype=onehot_dtype, out=onehot_buffer)
            onehot_buffer = model_input
            with autocast_context():
                outputs = model(model_input, sample_posterior=False)
            recon_logits = outputs.logits
            recon_targets = frames

            sprite_mask_raw = batch.get("sprite_mask")
            sprite_mask_dev = sprite_mask_raw.to(device, non_blocking=True).bool() if sprite_mask_raw is not None else None

            pixel_weight = None
            if temporal_change_boost > 0:
                pixel_weight = temporal_change_weight(frames, boost=temporal_change_boost)
            if sprite_mask_loss_weight != 1.0 and sprite_mask_dev is not None:
                pixel_weight = apply_binary_mask_loss_weight(
                    pixel_weight,
                    sprite_mask_dev,
                    weight=sprite_mask_loss_weight,
                )

            recon_loss = focal_cross_entropy(
                recon_logits,
                recon_targets,
                gamma=focal_gamma,
                pixel_weight=pixel_weight,
            )
            accuracy = multiclass_accuracy(recon_logits, recon_targets)
            if sprite_mask_dev is not None:
                spr_n = int(sprite_mask_dev.sum().item())
                if spr_n > 0:
                    pred_idx = recon_logits.argmax(dim=1)
                    sprite_correct += float((pred_idx[sprite_mask_dev] == recon_targets[sprite_mask_dev]).sum().item())
                    sprite_total += float(spr_n)

            mu_f = outputs.posterior_mean.detach().float()
            mu_std = float(mu_f.std().clamp_min(1e-6).item())
            latent_stds.append(mu_std)
            latent_max_abs = max(latent_max_abs, float(mu_f.abs().max().item()))
            latent_kurtoses.append(float((((mu_f - mu_f.mean()) / mu_std) ** 4).mean().item()))

            if eval_latent_noise_std > 0.0 and hasattr(decode_model, "decode"):
                eps = torch.randn(
                    outputs.posterior_mean.shape,
                    generator=noise_gen,
                    device=device,
                    dtype=torch.float32,
                )
                noisy_z = (mu_f + (float(eval_latent_noise_std) * mu_std) * eps).to(dtype=outputs.posterior_mean.dtype)
                with autocast_context():
                    noisy_logits = decode_model.decode(
                        noisy_z,
                        output_shape=(frames.shape[1], frames.shape[2], frames.shape[3]),
                    )
                noisy_accuracies.append(multiclass_accuracy(noisy_logits, recon_targets).item())
                if sprite_mask_dev is not None:
                    spr_n = int(sprite_mask_dev.sum().item())
                    if spr_n > 0:
                        noisy_pred = noisy_logits.argmax(dim=1)
                        noisy_sprite_correct += float(
                            (noisy_pred[sprite_mask_dev] == recon_targets[sprite_mask_dev]).sum().item()
                        )
                        noisy_sprite_total += float(spr_n)
                del noisy_z, noisy_logits

            kl_loss = vae_kl_loss(outputs.posterior_mean, outputs.posterior_logvar, free_bits=kl_free_bits)
            if kl_free_bits > 0.0:
                raw_kl_loss = vae_kl_loss(outputs.posterior_mean, outputs.posterior_logvar)
                raw_kl_losses.append(raw_kl_loss.item())
            recon_losses.append(recon_loss.item())
            accuracies.append(accuracy.item())
            kl_losses.append(kl_loss.item())
            with autocast_context():
                if next_frame_predictor is not None and next_frame_weight > 0:
                    actions = batch["actions"].to(device, non_blocking=True)
                    nf_pred, nf_target = next_frame_predictor(outputs.posterior_mean, actions)
                    next_frame_loss = F.mse_loss(nf_pred, nf_target)
                    next_frame_losses.append(next_frame_loss.item())

                if temporal_smooth_weight > 0:
                    temporal_loss = temporal_smoothness_loss(outputs.posterior_mean)
                    temporal_smooth_losses.append(temporal_loss.item())
            if preview is None:
                with autocast_context():
                    preview_out = model(model_input[:1], sample_posterior=False)
                preview = (frames[:1].detach().cpu(), preview_out.logits.detach().cpu())
                del preview_out
            del recon_logits, recon_targets, recon_loss, kl_loss, outputs, model_input, frames

    model.train()
    for module, was_training in module_modes:
        module.train(was_training)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not recon_losses:
        metrics = {"recon_loss": 0.0, "kl_loss": 0.0, "loss": 0.0, "accuracy": 0.0}
        if next_frame_predictor is not None:
            metrics["next_frame_loss"] = 0.0
        if temporal_smooth_weight > 0:
            metrics["temporal_smooth_loss"] = 0.0
        return metrics, preview

    mean_recon = float(np.mean(recon_losses))
    mean_accuracy = float(np.mean(accuracies)) if accuracies else 0.0
    mean_kl = float(np.mean(kl_losses))
    mean_raw_kl = float(np.mean(raw_kl_losses)) if raw_kl_losses else mean_kl
    mean_next_frame = float(np.mean(next_frame_losses)) if next_frame_losses else 0.0
    mean_temporal_smooth = float(np.mean(temporal_smooth_losses)) if temporal_smooth_losses else 0.0
    mean_noisy_acc = float(np.mean(noisy_accuracies)) if noisy_accuracies else 0.0
    mean_latent_std = float(np.mean(latent_stds)) if latent_stds else 0.0
    mean_latent_kurt = float(np.mean(latent_kurtoses)) if latent_kurtoses else 0.0
    if aggregate_losses and accelerator is not None and accelerator.num_processes > 1:
        local_stats = torch.tensor(
            [
                float(np.sum(recon_losses)),
                float(np.sum(accuracies)),
                float(np.sum(kl_losses)),
                float(np.sum(raw_kl_losses) if raw_kl_losses else np.sum(kl_losses)),
                float(np.sum(next_frame_losses)),
                float(np.sum(temporal_smooth_losses)),
                float(len(recon_losses)),
                float(sprite_correct),
                float(sprite_total),
                float(np.sum(noisy_accuracies)),
                float(len(noisy_accuracies)),
                float(noisy_sprite_correct),
                float(noisy_sprite_total),
                float(np.sum(latent_stds)),
                float(np.sum(latent_kurtoses)),
            ],
            device=device,
            dtype=torch.float64,
        )
        reduced_stats = accelerator.reduce(local_stats, reduction="sum")
        denom = max(float(reduced_stats[6].item()), 1.0)
        mean_recon = float(reduced_stats[0].item() / denom)
        mean_accuracy = float(reduced_stats[1].item() / denom)
        mean_kl = float(reduced_stats[2].item() / denom)
        mean_raw_kl = float(reduced_stats[3].item() / denom)
        mean_next_frame = float(reduced_stats[4].item() / denom)
        mean_temporal_smooth = float(reduced_stats[5].item() / denom)
        sprite_correct = float(reduced_stats[7].item())
        sprite_total = float(reduced_stats[8].item())
        noisy_denom = float(reduced_stats[10].item())
        mean_noisy_acc = float(reduced_stats[9].item() / noisy_denom) if noisy_denom > 0.0 else 0.0
        noisy_sprite_correct = float(reduced_stats[11].item())
        noisy_sprite_total = float(reduced_stats[12].item())
        mean_latent_std = float(reduced_stats[13].item() / denom)
        mean_latent_kurt = float(reduced_stats[14].item() / denom)
        max_abs_t = torch.tensor([latent_max_abs], device=device, dtype=torch.float64)
        latent_max_abs = float(accelerator.reduce(max_abs_t, reduction="max").item())
    metrics = {
        "recon_loss": mean_recon,
        "accuracy": mean_accuracy,
        "kl_loss": mean_kl,
        "latent_std": mean_latent_std,
        "latent_max_abs": latent_max_abs,
        "latent_kurtosis": mean_latent_kurt,
        "loss": (
            mean_recon
            + kl_weight * mean_kl
            + next_frame_weight * mean_next_frame
            + temporal_smooth_weight * mean_temporal_smooth
        ),
    }
    if sprite_total > 0.0:
        metrics["sprite_accuracy"] = sprite_correct / sprite_total
    if eval_latent_noise_std > 0.0 and (noisy_accuracies or (aggregate_losses and accelerator is not None and accelerator.num_processes > 1)):
        metrics["eval_latent_noise_std"] = float(eval_latent_noise_std)
        metrics["noisy_accuracy"] = mean_noisy_acc
        if noisy_sprite_total > 0.0:
            metrics["noisy_sprite_accuracy"] = noisy_sprite_correct / noisy_sprite_total
    if next_frame_predictor is not None:
        metrics["next_frame_loss"] = mean_next_frame
    if temporal_smooth_weight > 0:
        metrics["temporal_smooth_loss"] = mean_temporal_smooth
    if kl_free_bits > 0.0:
        metrics["raw_kl_loss"] = mean_raw_kl
        metrics["kl_free_bits"] = float(kl_free_bits)
    return metrics, preview
