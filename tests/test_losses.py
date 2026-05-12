from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
project_root_str = str(PROJECT_ROOT)
if project_root_str not in sys.path:
    sys.path.insert(0, project_root_str)

from src.training.losses import vae_kl_loss


def test_vae_kl_loss_matches_global_mean_without_free_bits() -> None:
    mean = torch.tensor([[[[[0.0]], [[1.0]]], [[[2.0]], [[0.5]]]]])
    logvar = torch.zeros_like(mean)

    expected = (-0.5 * (1.0 + logvar - mean.square() - logvar.exp())).mean()

    assert vae_kl_loss(mean, logvar) == pytest.approx(expected.item())


def test_vae_kl_loss_applies_channelwise_free_bits() -> None:
    mean = torch.tensor(
        [
            [
                [[[0.0]], [[0.0]]],
                [[[2.0]], [[2.0]]],
            ]
        ]
    )
    logvar = torch.zeros_like(mean)

    # Channel KLs are [0.0, 2.0], then channel-wise free bits clamps to [0.5, 2.0].
    assert vae_kl_loss(mean, logvar, free_bits=0.5) == pytest.approx(1.25)


def test_vae_kl_loss_rejects_negative_free_bits() -> None:
    mean = torch.zeros(1, 2, 1, 1, 1)
    logvar = torch.zeros_like(mean)

    with pytest.raises(ValueError, match="free_bits"):
        vae_kl_loss(mean, logvar, free_bits=-0.1)