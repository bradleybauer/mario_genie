"""Lightweight auxiliary heads for shaping video VAE latents.

These modules attach to the *encoder output* (posterior mean) of an already-
trained or in-training VideoVAE. They add small predictive losses that
encourage the latent space to be temporally smooth and action-predictable.

None of these modules modify the core VAE architecture.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor, nn


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def align_actions_to_latent_time(actions: Tensor, t_lat: int, *, temporal_stride: int = 2) -> Tensor:
    """Select actions aligned to latent temporal grid.

    For temporally downsampled latents, latent frame *k* corresponds to input
    frame ``k * temporal_stride``.  If the actions are already latent-aligned,
    their temporal length may exactly match ``t_lat`` and they are returned as-is.

    Args:
        actions: ``(B, T_input)`` per-frame action indices.
        t_lat:   number of latent temporal frames.
        temporal_stride: input-frame stride between consecutive latent frames.

    Returns:
        ``(B, t_lat)`` action indices aligned to latent frames.
    """
    if actions.ndim != 2:
        raise ValueError(f"Expected actions with shape (B, T), got {tuple(actions.shape)}")
    if t_lat <= 0:
        raise ValueError("t_lat must be > 0")
    if temporal_stride <= 0:
        raise ValueError("temporal_stride must be > 0")
    if actions.shape[1] == t_lat:
        return actions
    max_action_index = (t_lat - 1) * temporal_stride
    if actions.shape[1] <= max_action_index:
        raise ValueError(
            f"Cannot align {actions.shape[1]} action frames to {t_lat} latent frames "
            f"with temporal_stride={temporal_stride}"
        )
    return actions[:, : max_action_index + 1 : temporal_stride]


# ---------------------------------------------------------------------------
# Next-Frame Predictor
# ---------------------------------------------------------------------------

class NextFramePredictor(nn.Module):
    """Predict next projected flattened latent frame from current frame + action."""

    def __init__(
        self,
        latent_dim: int = 16,
        latent_height: int = 7,
        latent_width: int = 7,
        num_actions: int = 42,
        action_embed_dim: int = 16,
        hidden_dim: int = 128,
        projected_latent_dim: int | None = None,
        action_temporal_stride: int = 2,
    ) -> None:
        super().__init__()
        if action_temporal_stride <= 0:
            raise ValueError("action_temporal_stride must be > 0")
        self.action_temporal_stride = action_temporal_stride
        projected_latent_dim = max(1, latent_dim // 2) if projected_latent_dim is None else projected_latent_dim
        flattened_latent_dim = projected_latent_dim * latent_height * latent_width
        self.feature_proj = nn.Conv3d(latent_dim, projected_latent_dim, kernel_size=1)
        self.action_embed = nn.Embedding(num_actions, action_embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(flattened_latent_dim + action_embed_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, flattened_latent_dim),
        )

    def forward(
        self,
        posterior_mean: Tensor,
        actions: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Predict next-frame flattened projected latent for each consecutive pair.

        Args:
            posterior_mean: ``(B, C, T_lat, H, W)`` encoder posterior mean.
            actions: ``(B, T_input)`` per-frame action indices.

        Returns:
            (predictions, targets) each ``(B, T_lat - 1, C_proj * H * W)``.
            Targets are **not** detached — gradients flow to encoder.
        """
        # Upcast to float32 — auxiliary heads are tiny; bf16 MSE can overflow.
        z = self.feature_proj(posterior_mean.float())
        z = rearrange(z, "b c t h w -> b t (c h w)")
        t_lat = z.shape[1]

        aligned_actions = align_actions_to_latent_time(
            actions,
            t_lat,
            temporal_stride=self.action_temporal_stride,
        ).long()  # (B, T_lat)
        a_embed = self.action_embed(aligned_actions)  # (B, T_lat, action_embed_dim)

        # Predict z_{t+1} from (z_t, a_t) for t in [0, T_lat - 1).
        z_input = z[:, :-1]
        a_input = a_embed[:, :-1]  # (B, T_lat-1, action_embed_dim)
        x = torch.cat([z_input, a_input], dim=-1)
        predictions = self.mlp(x)
        targets = z[:, 1:]

        return predictions, targets


# ---------------------------------------------------------------------------
# Temporal Smoothness
# ---------------------------------------------------------------------------

def temporal_smoothness_loss(posterior_mean: Tensor) -> Tensor:
    """Cosine-similarity temporal smoothness on encoder posterior mean.

    Encourages consecutive latent frames to be similar (scale-invariant,
    does not fight with KL which controls magnitude).

    Args:
        posterior_mean: ``(B, C, T_lat, H, W)`` encoder posterior mean.

    Returns:
        Scalar loss: ``1 - mean(cosine_sim(z_t, z_{t+1}))``.
    """
    B, C, T, H, W = posterior_mean.shape
    # Upcast to float32 — cosine similarity norms underflow in bf16 for
    # 784-dim vectors, producing NaN.
    z = posterior_mean.float().permute(0, 2, 1, 3, 4).reshape(B, T, C * H * W)

    z_curr = z[:, :-1]  # (B, T-1, D)
    z_next = z[:, 1:]   # (B, T-1, D)

    cos_sim = F.cosine_similarity(z_curr, z_next, dim=-1)  # (B, T-1)
    return 1.0 - cos_sim.mean()


