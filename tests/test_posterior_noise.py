from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.training.posterior_noise import (
    LatentSequenceDatasetWithPosteriorLogvars,
    posterior_logvars_available,
    posterior_std_in_training_space,
)
from src.models.latent_utils import LatentNormalization


def test_latent_dataset_with_posterior_logvars_returns_windows(tmp_path: Path) -> None:
    latents = np.arange(4 * 8 * 2 * 3, dtype=np.float16).reshape(4, 8, 2, 3)
    logvars = (latents + 100).astype(np.float16)
    actions = np.arange(16, dtype=np.uint8).reshape(8, 2)
    np.savez_compressed(tmp_path / "sample.npz", latents=latents, logvars=logvars, actions=actions)

    dataset = LatentSequenceDatasetWithPosteriorLogvars(
        tmp_path,
        clip_latents=4,
        include_actions=True,
        posterior_logvar_key="logvars",
    )
    sample = dataset[2]
    clip = dataset.get_clip(0, 1, 3)

    assert dataset.logvars_by_file is not None
    assert posterior_logvars_available(dataset.data_files, "logvars")
    assert sample["posterior_logvars"].shape == (4, 4, 2, 3)
    np.testing.assert_array_equal(sample["posterior_logvars"].numpy(), logvars[:, 2:6])
    np.testing.assert_array_equal(clip["posterior_logvars"].numpy(), logvars[:, 1:4])


def test_posterior_std_is_scaled_into_normalized_training_space() -> None:
    logvars = torch.zeros(1, 2, 3, 1, 1)
    latent_normalization = LatentNormalization(
        mean=torch.zeros(1, 2, 1, 1, 1),
        std=torch.tensor([[[[[2.0]]], [[[4.0]]]]]),
    )

    std = posterior_std_in_training_space(
        logvars,
        latent_normalization=latent_normalization,
        dtype=torch.float32,
    )

    expected = torch.tensor([[[[[0.5]], [[0.5]], [[0.5]]], [[[0.25]], [[0.25]], [[0.25]]]]])
    torch.testing.assert_close(std, expected)
