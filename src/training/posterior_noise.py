from __future__ import annotations

import concurrent.futures
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.data.latent_dataset import LatentSequenceDataset, _log
from src.models.latent_utils import LatentNormalization
from src.system_info import get_available_memory, get_effective_cpu_count


class LatentSequenceDatasetWithPosteriorLogvars(LatentSequenceDataset):
    def __init__(self, *args: Any, posterior_logvar_key: str, **kwargs: Any) -> None:
        num_workers = kwargs.get("num_workers")
        system_info = kwargs.get("system_info")
        super().__init__(*args, **kwargs)
        self.posterior_logvar_key = posterior_logvar_key
        self.logvars_by_file: list[np.ndarray] | None = None
        if num_workers is None:
            num_workers = get_effective_cpu_count(system_info)
        self.logvar_load_workers = max(int(num_workers), 1)
        if self.latents_by_file is not None:
            self._maybe_load_logvars_into_ram()

    def _estimated_logvar_bytes(self) -> int:
        with np.load(self.data_files[0], mmap_mode="r") as npz:
            if self.posterior_logvar_key not in npz.files:
                raise KeyError(
                    f"{self.data_files[0].name} is missing posterior logvar array "
                    f"'{self.posterior_logvar_key}'"
                )
            logvars = npz[self.posterior_logvar_key]
            itemsize = int(logvars.dtype.itemsize)
        return int(self.total_latents) * int(self.latent_channels) * int(self.latent_height) * int(self.latent_width) * itemsize

    def _maybe_load_logvars_into_ram(self) -> None:
        estimated_bytes = self._estimated_logvar_bytes()
        available = get_available_memory()
        headroom = 2 * 2**30
        if available > 0 and estimated_bytes >= max(available - headroom, 0):
            _log(
                f"Posterior logvars too large for remaining RAM ({estimated_bytes / 2**30:.1f} GB, "
                f"{available / 2**30:.1f} GB available). Loading on demand."
            )
            return

        _log(
            f"Loading posterior logvars into RAM ({estimated_bytes / 2**30:.1f} GB, "
            f"{self.logvar_load_workers} workers)..."
        )

        def _load_logvar_file(file_idx: int) -> tuple[int, np.ndarray]:
            path = self.data_files[file_idx]
            with np.load(path) as npz:
                if self.posterior_logvar_key not in npz.files:
                    raise KeyError(
                        f"{path.name} is missing posterior logvar array '{self.posterior_logvar_key}'"
                    )
                logvars = np.asarray(npz[self.posterior_logvar_key])
            if logvars.ndim != 4:
                raise ValueError(
                    f"{path.name} has invalid posterior logvar shape {tuple(logvars.shape)}; "
                    "expected (C, T, H, W)"
                )
            return file_idx, logvars

        logvars_by_file: list[np.ndarray | None] = [None] * self.num_files
        load_start = time.time()
        last_load_report = load_start
        completed_load = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.logvar_load_workers) as pool:
            futures = [pool.submit(_load_logvar_file, file_idx) for file_idx in range(self.num_files)]
            for future in concurrent.futures.as_completed(futures):
                file_idx, logvars = future.result()
                logvars_by_file[file_idx] = logvars

                completed_load += 1
                now = time.time()
                if completed_load == self.num_files or now - last_load_report >= 2.0:
                    elapsed = max(now - load_start, 1e-9)
                    rate = completed_load / elapsed
                    _log(
                        f"  Loaded posterior logvars {completed_load}/{self.num_files} files into RAM "
                        f"({rate:.1f} files/s)"
                    )
                    last_load_report = now

        if any(logvars is None for logvars in logvars_by_file):
            raise RuntimeError("Failed to load all posterior logvar arrays")
        loaded_logvars = [logvars for logvars in logvars_by_file if logvars is not None]
        loaded_bytes = int(sum(logvars.nbytes for logvars in loaded_logvars))
        self.logvars_by_file = loaded_logvars
        _log(f"Loaded {loaded_bytes / 2**30:.1f} GB of posterior logvars into RAM")

    def _load_logvars(self, file_idx: int, start_idx: int, end_idx: int) -> torch.Tensor:
        if self.logvars_by_file is not None:
            logvars = self.logvars_by_file[file_idx][:, start_idx:end_idx]
        else:
            npz = self._get_npz(file_idx)
            if self.posterior_logvar_key not in npz.files:
                raise KeyError(
                    f"{self.data_files[file_idx].name} is missing posterior logvar array "
                    f"'{self.posterior_logvar_key}'"
                )
            logvars = np.asarray(npz[self.posterior_logvar_key][:, start_idx:end_idx])
        return torch.from_numpy(np.asarray(logvars).copy())

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = super().__getitem__(idx)
        file_idx = int(sample["file_idx"])
        start_idx = int(sample["start_idx"])
        sample["posterior_logvars"] = self._load_logvars(
            file_idx,
            start_idx,
            start_idx + self.clip_latents,
        )
        return sample

    def get_clip(self, file_idx: int, start_idx: int, num_latents: int) -> dict[str, Any]:
        sample = super().get_clip(file_idx, start_idx, num_latents)
        sample["posterior_logvars"] = self._load_logvars(
            file_idx,
            start_idx,
            start_idx + num_latents,
        )
        return sample


def posterior_logvars_available(data_files: list[Path], logvar_key: str) -> bool:
    if not data_files:
        return False
    for path in data_files:
        with np.load(path, mmap_mode="r") as npz:
            if logvar_key not in npz.files:
                return False
    return True


def posterior_noise_enabled(*, probability: float, scale: float) -> bool:
    return probability > 0.0 and scale > 0.0


def posterior_std_in_training_space(
    logvars: torch.Tensor,
    *,
    latent_normalization: LatentNormalization | None,
    dtype: torch.dtype,
) -> torch.Tensor:
    logvars = torch.nan_to_num(logvars.float(), nan=-30.0, posinf=10.0, neginf=-30.0)
    std = torch.exp(0.5 * logvars.clamp(min=-30.0, max=10.0))
    if latent_normalization is not None:
        std = std / latent_normalization.std.to(device=std.device, dtype=std.dtype)
    return std.to(dtype=dtype)


def perturb_history_with_posterior_noise(
    history_latents: torch.Tensor,
    posterior_logvars: torch.Tensor,
    *,
    latent_normalization: LatentNormalization | None,
    probability: float,
    scale: float,
    compute_stats: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    if probability <= 0.0 or scale <= 0.0:
        return history_latents, {
            "posterior_noise_frac": 0.0,
            "posterior_noise_norm": 0.0,
            "posterior_std_mean": 0.0,
        }

    posterior_std = posterior_std_in_training_space(
        posterior_logvars,
        latent_normalization=latent_normalization,
        dtype=history_latents.dtype,
    )
    sample_mask = (
        torch.rand(history_latents.shape[0], 1, 1, 1, 1, device=history_latents.device) < probability
    ).to(dtype=history_latents.dtype)
    perturb = scale * posterior_std * torch.randn_like(history_latents) * sample_mask
    if not compute_stats:
        return history_latents + perturb, {
            "posterior_noise_frac": 0.0,
            "posterior_noise_norm": 0.0,
            "posterior_std_mean": 0.0,
        }
    return history_latents + perturb, {
        "posterior_noise_frac": float(sample_mask.float().mean().item()),
        "posterior_noise_norm": float(perturb.detach().float().norm(dim=1).mean().item()),
        "posterior_std_mean": float(posterior_std.detach().float().mean().item()),
    }
