"""ViT-backed palette Video VAE.

The public tensor contract mirrors :mod:`src.models.video_vae`: inputs are
one-hot palette videos with shape ``(B, C, T, 224, 224)``, outputs expose
``logits``, ``posterior_mean``, ``posterior_logvar``, and ``latents``, and
the temporal bottleneck can be either full-rate or 2x downsampled.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.models.video_vae import (
    CausalConv3d,
    FramewiseGroupNorm,
    ResidualBlock3D,
    SpatialUpsample3D,
    VIDEO_VAE_FRAME_HEIGHT,
    VIDEO_VAE_FRAME_WIDTH,
    VideoVAEOutput,
    VideoVAEPredictiveOutput,
    _downsampled_spatial_size,
    _num_groups,
    normalize_latent_grid_size,
)


def _patch_size_for_latent_grid(*, latent_grid_size: int) -> int:
    normalize_latent_grid_size(latent_grid_size)
    return 8


def _swin_decoder_patch_size() -> int:
    return 4


def _overlap_decoder_patch_size() -> int:
    return 8


def _overlap_decoder_stride() -> int:
    return 4


def _original_patch_size_for_latent_grid(*, latent_grid_size: int) -> int:
    return 16 if normalize_latent_grid_size(latent_grid_size) == 14 else 32


def _patch_grid_size(size: int, *, patch_size: int) -> int:
    if size % patch_size != 0:
        raise ValueError(f"size={size} must be divisible by patch_size={patch_size}")
    return size // patch_size


def _merge_factor_for_latent_grid(*, patch_grid_size: int, latent_grid_size: int) -> int:
    latent_grid_size = normalize_latent_grid_size(latent_grid_size)
    if patch_grid_size % latent_grid_size != 0:
        raise ValueError(
            f"patch_grid_size={patch_grid_size} must be divisible by latent_grid_size={latent_grid_size}"
        )
    return patch_grid_size // latent_grid_size


def _make_transformer_encoder(
    *,
    hidden_dim: int,
    depth: int,
    num_heads: int,
    mlp_ratio: float,
    dropout: float,
) -> nn.TransformerEncoder:
    if depth <= 0:
        raise ValueError("depth must be > 0")
    if num_heads <= 0:
        raise ValueError("num_heads must be > 0")
    if hidden_dim % num_heads != 0:
        raise ValueError(f"hidden_dim={hidden_dim} must be divisible by num_heads={num_heads}")
    if mlp_ratio <= 0.0:
        raise ValueError("mlp_ratio must be > 0")
    layer = nn.TransformerEncoderLayer(
        d_model=hidden_dim,
        nhead=num_heads,
        dim_feedforward=max(int(hidden_dim * mlp_ratio), hidden_dim),
        dropout=dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(
        layer,
        num_layers=depth,
        norm=nn.LayerNorm(hidden_dim),
        enable_nested_tensor=False,
    )


def _apply_transformer_to_video_tokens(x: Tensor, transformer: nn.TransformerEncoder) -> Tensor:
    batch_size, channels, frames, height, width = x.shape
    tokens = x.permute(0, 2, 3, 4, 1).reshape(batch_size, frames * height * width, channels)
    tokens = transformer(tokens)
    return tokens.reshape(batch_size, frames, height, width, channels).permute(0, 4, 1, 2, 3)


def _init_spatial_identity_conv3d(conv: nn.Conv3d) -> None:
    if conv.kernel_size[0] != 1 or conv.kernel_size[1] % 2 != 1 or conv.kernel_size[2] % 2 != 1:
        raise ValueError(f"Expected temporal-1 odd-spatial kernel, got {conv.kernel_size}")
    if conv.in_channels != conv.out_channels or conv.groups != 1:
        raise ValueError("Identity initialization requires matching in/out channels and groups=1")
    nn.init.zeros_(conv.weight)
    if conv.bias is not None:
        nn.init.zeros_(conv.bias)
    center_h = conv.kernel_size[1] // 2
    center_w = conv.kernel_size[2] // 2
    with torch.no_grad():
        for channel in range(conv.in_channels):
            conv.weight[channel, channel, 0, center_h, center_w] = 1.0


class LocalResidualBlock3D(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.conv2(F.gelu(self.conv1(F.gelu(x))))


class DirectPatchLogitDecoder(nn.Module):
    def __init__(
        self,
        *,
        hidden_dim: int,
        num_colors: int,
        temporal_patch: int,
        patch_size: int,
        refine_depth: int = 2,
    ) -> None:
        super().__init__()
        if refine_depth < 0:
            raise ValueError("refine_depth must be >= 0")
        self.unpatchify = nn.ConvTranspose3d(
            hidden_dim,
            num_colors,
            kernel_size=(temporal_patch, patch_size, patch_size),
            stride=(temporal_patch, patch_size, patch_size),
        )
        self.refine_blocks = nn.Sequential(
            *[LocalResidualBlock3D(num_colors) for _ in range(refine_depth)]
        )
        self.refine_out = nn.Conv3d(num_colors, num_colors, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        _init_spatial_identity_conv3d(self.refine_out)

    def forward(self, x: Tensor) -> Tensor:
        return self.refine_out(self.refine_blocks(self.unpatchify(x)))


def _window_partition(x: Tensor, window_size: int) -> Tensor:
    batch_size, height, width, channels = x.shape
    if height % window_size != 0 or width % window_size != 0:
        raise ValueError(f"Feature grid {(height, width)} must be divisible by window_size={window_size}")
    x = x.reshape(
        batch_size,
        height // window_size,
        window_size,
        width // window_size,
        window_size,
        channels,
    )
    return x.permute(0, 1, 3, 2, 4, 5).reshape(-1, window_size * window_size, channels)


def _window_reverse(windows: Tensor, *, window_size: int, height: int, width: int) -> Tensor:
    windows_per_sample = (height // window_size) * (width // window_size)
    if windows.shape[0] % windows_per_sample != 0:
        raise ValueError("Window batch is not divisible by the requested grid shape")
    batch_size = windows.shape[0] // windows_per_sample
    channels = windows.shape[-1]
    x = windows.reshape(
        batch_size,
        height // window_size,
        width // window_size,
        window_size,
        window_size,
        channels,
    )
    return x.permute(0, 1, 3, 2, 4, 5).reshape(batch_size, height, width, channels)


class WindowAttention2D(nn.Module):
    def __init__(
        self,
        *,
        hidden_dim: int,
        num_heads: int,
        window_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim={hidden_dim} must be divisible by num_heads={num_heads}")
        self.num_heads = num_heads
        self.window_size = window_size
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim**-0.5
        window_tokens = window_size * window_size
        self.relative_position_bias = nn.Parameter(torch.zeros(num_heads, window_tokens, window_tokens))
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3)
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.proj_drop = nn.Dropout(dropout)
        nn.init.trunc_normal_(self.relative_position_bias, std=0.02)

    def forward(self, x: Tensor, attn_mask: Tensor | None = None) -> Tensor:
        batch_windows, tokens, channels = x.shape
        qkv = self.qkv(x).reshape(batch_windows, tokens, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        query, key, value = qkv.unbind(0)
        attn = (query * self.scale) @ key.transpose(-2, -1)
        attn = attn + self.relative_position_bias.unsqueeze(0).to(dtype=attn.dtype, device=attn.device)
        if attn_mask is not None:
            num_windows = attn_mask.shape[0]
            attn = attn.reshape(-1, num_windows, self.num_heads, tokens, tokens)
            attn = attn + attn_mask.unsqueeze(0).unsqueeze(2).to(dtype=attn.dtype, device=attn.device)
            attn = attn.reshape(batch_windows, self.num_heads, tokens, tokens)
        attn = self.attn_drop(attn.softmax(dim=-1))
        x = (attn @ value).transpose(1, 2).reshape(batch_windows, tokens, channels)
        return self.proj_drop(self.proj(x))


class SwinBlock2D(nn.Module):
    def __init__(
        self,
        *,
        hidden_dim: int,
        num_heads: int,
        window_size: int,
        shift_size: int,
        mlp_ratio: float,
        dropout: float,
    ) -> None:
        super().__init__()
        if not (0 <= shift_size < window_size):
            raise ValueError("shift_size must be in [0, window_size)")
        self.window_size = window_size
        self.shift_size = shift_size
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.attn = WindowAttention2D(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            window_size=window_size,
            dropout=dropout,
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        mlp_hidden_dim = max(int(hidden_dim * mlp_ratio), hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, hidden_dim),
            nn.Dropout(dropout),
        )

    def _attention_mask(self, *, height: int, width: int, device: torch.device) -> Tensor | None:
        if self.shift_size == 0:
            return None
        img_mask = torch.zeros((1, height, width, 1), device=device)
        height_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        width_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        region_id = 0
        for height_slice in height_slices:
            for width_slice in width_slices:
                img_mask[:, height_slice, width_slice, :] = region_id
                region_id += 1
        mask_windows = _window_partition(img_mask, self.window_size).squeeze(-1)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        return attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(attn_mask == 0, 0.0)

    def forward(self, x: Tensor) -> Tensor:
        batch_size, channels, frames, height, width = x.shape
        residual = x.permute(0, 2, 3, 4, 1).reshape(batch_size * frames, height, width, channels)
        x_windows_input = self.norm1(residual)
        if self.shift_size > 0:
            x_windows_input = torch.roll(
                x_windows_input,
                shifts=(-self.shift_size, -self.shift_size),
                dims=(1, 2),
            )
        x_windows = _window_partition(x_windows_input, self.window_size)
        x_windows = self.attn(
            x_windows,
            attn_mask=self._attention_mask(height=height, width=width, device=x.device),
        )
        x_attn = _window_reverse(x_windows, window_size=self.window_size, height=height, width=width)
        if self.shift_size > 0:
            x_attn = torch.roll(x_attn, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        x_tokens = residual + x_attn
        x_tokens = x_tokens + self.mlp(self.norm2(x_tokens))
        return x_tokens.reshape(batch_size, frames, height, width, channels).permute(0, 4, 1, 2, 3)


class SwinStage3D(nn.Module):
    def __init__(
        self,
        *,
        hidden_dim: int,
        depth: int,
        num_heads: int,
        window_size: int,
        mlp_ratio: float,
        dropout: float,
    ) -> None:
        super().__init__()
        if depth <= 0:
            raise ValueError("depth must be > 0")
        blocks: list[nn.Module] = []
        for block_idx in range(depth):
            blocks.append(
                SwinBlock2D(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=0 if block_idx % 2 == 0 else window_size // 2,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                )
            )
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x: Tensor) -> Tensor:
        return self.blocks(x)


class HierarchicalSwinPatchDecoder(nn.Module):
    def __init__(
        self,
        *,
        latent_channels: int,
        hidden_dim: int,
        num_colors: int,
        temporal_patch: int,
        latent_grid_size: int,
        first_grid_size: int,
        output_patch_size: int,
        depth: int,
        num_heads: int,
        mlp_ratio: float,
        dropout: float,
        max_temporal_positions: int,
        final_refine: bool,
    ) -> None:
        super().__init__()
        self.latent_grid_size = normalize_latent_grid_size(latent_grid_size)
        self.first_grid_size = int(first_grid_size)
        self.output_patch_size = int(output_patch_size)
        self.final_grid_size = _patch_grid_size(VIDEO_VAE_FRAME_HEIGHT, patch_size=self.output_patch_size)
        if self.first_grid_size % self.latent_grid_size != 0:
            raise ValueError(
                f"first_grid_size={self.first_grid_size} must be divisible by latent_grid_size={self.latent_grid_size}"
            )
        if self.final_grid_size % self.first_grid_size != 0:
            raise ValueError(
                f"final_grid_size={self.final_grid_size} must be divisible by first_grid_size={self.first_grid_size}"
            )
        if depth <= 0:
            raise ValueError("depth must be > 0")

        first_factor = self.first_grid_size // self.latent_grid_size
        second_factor = self.final_grid_size // self.first_grid_size
        self.in_proj = nn.Conv3d(latent_channels, hidden_dim, kernel_size=1)
        self.global_mixer = _make_transformer_encoder(
            hidden_dim=hidden_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
        )
        self.first_expand = (
            nn.Linear(hidden_dim, hidden_dim * first_factor * first_factor)
            if first_factor > 1
            else nn.Identity()
        )
        self.second_expand = (
            nn.Linear(hidden_dim, hidden_dim * second_factor * second_factor)
            if second_factor > 1
            else nn.Identity()
        )
        self.first_factor = first_factor
        self.second_factor = second_factor
        self.first_swin = SwinStage3D(
            hidden_dim=hidden_dim,
            depth=2,
            num_heads=num_heads,
            window_size=7,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
        )
        self.second_swin = SwinStage3D(
            hidden_dim=hidden_dim,
            depth=2,
            num_heads=num_heads,
            window_size=7,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
        )
        self.temporal_pos = nn.Parameter(torch.zeros(1, hidden_dim, max_temporal_positions, 1, 1))
        self.latent_spatial_pos = nn.Parameter(torch.zeros(1, hidden_dim, 1, self.latent_grid_size, self.latent_grid_size))
        self.first_spatial_pos = nn.Parameter(torch.zeros(1, hidden_dim, 1, self.first_grid_size, self.first_grid_size))
        self.second_spatial_pos = nn.Parameter(torch.zeros(1, hidden_dim, 1, self.final_grid_size, self.final_grid_size))
        for pos in (self.temporal_pos, self.latent_spatial_pos, self.first_spatial_pos, self.second_spatial_pos):
            nn.init.trunc_normal_(pos, std=0.02)

        self.temporal_upsample = (
            nn.ConvTranspose3d(
                hidden_dim,
                hidden_dim,
                kernel_size=(temporal_patch, 1, 1),
                stride=(temporal_patch, 1, 1),
            )
            if temporal_patch > 1
            else nn.Identity()
        )

        if final_refine:
            refine_channels = max(num_colors, hidden_dim // 4)
            self.unpatchify = nn.ConvTranspose3d(
                hidden_dim,
                refine_channels,
                kernel_size=(1, self.output_patch_size, self.output_patch_size),
                stride=(1, self.output_patch_size, self.output_patch_size),
            )
            self.refine_blocks = nn.Sequential(
                LocalResidualBlock3D(refine_channels),
                LocalResidualBlock3D(refine_channels),
            )
            self.refine_out = nn.Conv3d(refine_channels, num_colors, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        else:
            self.unpatchify = nn.ConvTranspose3d(
                hidden_dim,
                num_colors,
                kernel_size=(1, self.output_patch_size, self.output_patch_size),
                stride=(1, self.output_patch_size, self.output_patch_size),
            )
            self.refine_blocks = nn.Identity()
            self.refine_out = nn.Identity()

    def _add_position(self, x: Tensor, spatial_pos: Tensor) -> Tensor:
        _, _, frames, height, width = x.shape
        if frames <= self.temporal_pos.shape[2]:
            temporal_pos = self.temporal_pos[:, :, :frames]
        else:
            temporal_pos = F.interpolate(
                self.temporal_pos.squeeze(-1).squeeze(-1),
                size=frames,
                mode="linear",
                align_corners=False,
            ).unsqueeze(-1).unsqueeze(-1)
        if (height, width) != (spatial_pos.shape[3], spatial_pos.shape[4]):
            spatial_pos = F.interpolate(
                spatial_pos.squeeze(2),
                size=(height, width),
                mode="bicubic",
                align_corners=False,
            ).unsqueeze(2)
        return x + temporal_pos.to(device=x.device, dtype=x.dtype) + spatial_pos.to(device=x.device, dtype=x.dtype)

    @staticmethod
    def _expand_grid(x: Tensor, *, expand: nn.Module, factor: int, target_grid_size: int) -> Tensor:
        if factor == 1:
            return x
        batch_size, channels, frames, height, width = x.shape
        x = x.permute(0, 2, 3, 4, 1)
        x = expand(x)
        x = x.reshape(batch_size, frames, height, width, factor, factor, channels)
        return x.permute(0, 6, 1, 2, 4, 3, 5).reshape(
            batch_size,
            channels,
            frames,
            target_grid_size,
            target_grid_size,
        )

    def forward(self, latents: Tensor) -> Tensor:
        x = self.in_proj(latents)
        x = self._add_position(x, self.latent_spatial_pos)
        x = _apply_transformer_to_video_tokens(x, self.global_mixer)
        x = self._expand_grid(
            x,
            expand=self.first_expand,
            factor=self.first_factor,
            target_grid_size=self.first_grid_size,
        )
        x = self._add_position(x, self.first_spatial_pos)
        x = self.first_swin(x)
        x = self._expand_grid(
            x,
            expand=self.second_expand,
            factor=self.second_factor,
            target_grid_size=self.final_grid_size,
        )
        x = self._add_position(x, self.second_spatial_pos)
        x = self.second_swin(x)
        x = self.temporal_upsample(x)
        return self.refine_out(self.refine_blocks(self.unpatchify(x)))


class OverlappingPatchDecoder(nn.Module):
    def __init__(
        self,
        *,
        latent_channels: int,
        hidden_dim: int,
        num_colors: int,
        temporal_patch: int,
        latent_grid_size: int,
        depth: int,
        num_heads: int,
        mlp_ratio: float,
        dropout: float,
        max_temporal_positions: int,
    ) -> None:
        super().__init__()
        self.latent_grid_size = normalize_latent_grid_size(latent_grid_size)
        self.feature_grid_size = _patch_grid_size(
            VIDEO_VAE_FRAME_HEIGHT,
            patch_size=_overlap_decoder_stride(),
        )
        if self.feature_grid_size % self.latent_grid_size != 0:
            raise ValueError(
                f"feature_grid_size={self.feature_grid_size} must be divisible by "
                f"latent_grid_size={self.latent_grid_size}"
            )
        expand_factor = self.feature_grid_size // self.latent_grid_size
        self.expand_factor = expand_factor
        self.in_proj = nn.Conv3d(latent_channels, hidden_dim, kernel_size=1)
        self.mixer = _make_transformer_encoder(
            hidden_dim=hidden_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
        )
        self.token_expand = nn.Linear(hidden_dim, hidden_dim * expand_factor * expand_factor)
        self.feature_blocks = nn.Sequential(LocalResidualBlock3D(hidden_dim), LocalResidualBlock3D(hidden_dim))
        self.temporal_upsample = (
            nn.ConvTranspose3d(
                hidden_dim,
                hidden_dim,
                kernel_size=(temporal_patch, 1, 1),
                stride=(temporal_patch, 1, 1),
            )
            if temporal_patch > 1
            else nn.Identity()
        )
        self.overlap_unpatchify = nn.ConvTranspose3d(
            hidden_dim,
            num_colors,
            kernel_size=(1, _overlap_decoder_patch_size(), _overlap_decoder_patch_size()),
            stride=(1, _overlap_decoder_stride(), _overlap_decoder_stride()),
            padding=(0, 2, 2),
        )
        self.temporal_pos = nn.Parameter(torch.zeros(1, hidden_dim, max_temporal_positions, 1, 1))
        self.latent_spatial_pos = nn.Parameter(torch.zeros(1, hidden_dim, 1, self.latent_grid_size, self.latent_grid_size))
        self.feature_spatial_pos = nn.Parameter(torch.zeros(1, hidden_dim, 1, self.feature_grid_size, self.feature_grid_size))
        nn.init.trunc_normal_(self.temporal_pos, std=0.02)
        nn.init.trunc_normal_(self.latent_spatial_pos, std=0.02)
        nn.init.trunc_normal_(self.feature_spatial_pos, std=0.02)

    def _add_position(self, x: Tensor, spatial_pos: Tensor) -> Tensor:
        _, _, frames, height, width = x.shape
        if frames <= self.temporal_pos.shape[2]:
            temporal_pos = self.temporal_pos[:, :, :frames]
        else:
            temporal_pos = F.interpolate(
                self.temporal_pos.squeeze(-1).squeeze(-1),
                size=frames,
                mode="linear",
                align_corners=False,
            ).unsqueeze(-1).unsqueeze(-1)
        if (height, width) != (spatial_pos.shape[3], spatial_pos.shape[4]):
            spatial_pos = F.interpolate(
                spatial_pos.squeeze(2),
                size=(height, width),
                mode="bicubic",
                align_corners=False,
            ).unsqueeze(2)
        return x + temporal_pos.to(device=x.device, dtype=x.dtype) + spatial_pos.to(device=x.device, dtype=x.dtype)

    def _expand_to_feature_grid(self, x: Tensor) -> Tensor:
        batch_size, channels, frames, height, width = x.shape
        if (height, width) != (self.latent_grid_size, self.latent_grid_size):
            raise ValueError(
                f"Expected {self.latent_grid_size}x{self.latent_grid_size} latents before overlap upsample, "
                f"got {(height, width)}"
            )
        factor = self.expand_factor
        x = x.permute(0, 2, 3, 4, 1)
        x = self.token_expand(x)
        x = x.reshape(batch_size, frames, height, width, factor, factor, channels)
        return x.permute(0, 6, 1, 2, 4, 3, 5).reshape(
            batch_size,
            channels,
            frames,
            self.feature_grid_size,
            self.feature_grid_size,
        )

    def forward(self, latents: Tensor) -> Tensor:
        x = self.in_proj(latents)
        x = self._add_position(x, self.latent_spatial_pos)
        x = _apply_transformer_to_video_tokens(x, self.mixer)
        x = self._expand_to_feature_grid(x)
        x = self._add_position(x, self.feature_spatial_pos)
        x = self.feature_blocks(x)
        x = self.temporal_upsample(x)
        return self.overlap_unpatchify(x)


class ViTToConvDecoderStem(nn.Module):
    """Project latent tokens to the fixed 14x14 conv-decoder grid."""

    def __init__(
        self,
        *,
        latent_channels: int,
        hidden_dim: int,
        out_channels: int,
        latent_grid_size: int,
        depth: int,
        num_heads: int,
        mlp_ratio: float,
        dropout: float,
        max_temporal_positions: int,
    ) -> None:
        super().__init__()
        self.latent_grid_size = normalize_latent_grid_size(latent_grid_size)
        if depth <= 0:
            raise ValueError("depth must be > 0")
        self.in_proj = nn.Conv3d(latent_channels, hidden_dim, kernel_size=1)
        self.token_expand = (
            nn.Linear(hidden_dim, hidden_dim * 4)
            if self.latent_grid_size == 7
            else nn.Identity()
        )
        self.mixer = _make_transformer_encoder(
            hidden_dim=hidden_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
        )
        self.out_proj = nn.Conv3d(hidden_dim, out_channels, kernel_size=1)
        self.spatial_pos = nn.Parameter(torch.zeros(1, hidden_dim, 1, 14, 14))
        self.temporal_pos = nn.Parameter(torch.zeros(1, hidden_dim, max_temporal_positions, 1, 1))
        nn.init.trunc_normal_(self.spatial_pos, std=0.02)
        nn.init.trunc_normal_(self.temporal_pos, std=0.02)

    def _add_position(self, x: Tensor) -> Tensor:
        _, _, frames, height, width = x.shape
        if frames <= self.temporal_pos.shape[2]:
            temporal_pos = self.temporal_pos[:, :, :frames]
        else:
            temporal_pos = F.interpolate(
                self.temporal_pos.squeeze(-1).squeeze(-1),
                size=frames,
                mode="linear",
                align_corners=False,
            ).unsqueeze(-1).unsqueeze(-1)
        if (height, width) == (14, 14):
            spatial_pos = self.spatial_pos
        else:
            spatial_pos = F.interpolate(
                self.spatial_pos.squeeze(2),
                size=(height, width),
                mode="bicubic",
                align_corners=False,
            ).unsqueeze(2)
        return x + temporal_pos.to(device=x.device, dtype=x.dtype) + spatial_pos.to(device=x.device, dtype=x.dtype)

    def _expand_to_14x14(self, x: Tensor) -> Tensor:
        if self.latent_grid_size == 14:
            return x
        batch_size, channels, frames, height, width = x.shape
        if (height, width) != (7, 7):
            raise ValueError(f"Expected 7x7 latents before ViT upsample, got {(height, width)}")
        x = x.permute(0, 2, 3, 4, 1)
        x = self.token_expand(x)
        x = x.reshape(batch_size, frames, height, width, 2, 2, channels)
        return x.permute(0, 6, 1, 2, 4, 3, 5).reshape(batch_size, channels, frames, 14, 14)

    def forward(self, latents: Tensor) -> Tensor:
        x = self.in_proj(latents)
        x = self._expand_to_14x14(x)
        x = self._add_position(x)
        x = _apply_transformer_to_video_tokens(x, self.mixer)
        return self.out_proj(x)


class ViTToPatchDecoderStem(nn.Module):
    def __init__(
        self,
        *,
        latent_channels: int,
        hidden_dim: int,
        latent_grid_size: int,
        patch_grid_size: int,
        depth: int,
        num_heads: int,
        mlp_ratio: float,
        dropout: float,
        max_temporal_positions: int,
    ) -> None:
        super().__init__()
        self.latent_grid_size = normalize_latent_grid_size(latent_grid_size)
        self.patch_grid_size = int(patch_grid_size)
        if self.patch_grid_size % self.latent_grid_size != 0:
            raise ValueError(
                f"patch_grid_size={self.patch_grid_size} must be divisible by latent_grid_size={self.latent_grid_size}"
            )
        if depth <= 0:
            raise ValueError("depth must be > 0")
        expand_factor = self.patch_grid_size // self.latent_grid_size
        self.in_proj = nn.Conv3d(latent_channels, hidden_dim, kernel_size=1)
        self.token_expand = (
            nn.Linear(hidden_dim, hidden_dim * expand_factor * expand_factor)
            if expand_factor > 1
            else nn.Identity()
        )
        self.expand_factor = expand_factor
        self.mixer = _make_transformer_encoder(
            hidden_dim=hidden_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
        )
        self.patch_blocks = nn.Sequential(LocalResidualBlock3D(hidden_dim), LocalResidualBlock3D(hidden_dim))
        self.spatial_pos = nn.Parameter(torch.zeros(1, hidden_dim, 1, self.patch_grid_size, self.patch_grid_size))
        self.temporal_pos = nn.Parameter(torch.zeros(1, hidden_dim, max_temporal_positions, 1, 1))
        nn.init.trunc_normal_(self.spatial_pos, std=0.02)
        nn.init.trunc_normal_(self.temporal_pos, std=0.02)

    def _add_position(self, x: Tensor) -> Tensor:
        _, _, frames, height, width = x.shape
        if frames <= self.temporal_pos.shape[2]:
            temporal_pos = self.temporal_pos[:, :, :frames]
        else:
            temporal_pos = F.interpolate(
                self.temporal_pos.squeeze(-1).squeeze(-1),
                size=frames,
                mode="linear",
                align_corners=False,
            ).unsqueeze(-1).unsqueeze(-1)
        if (height, width) == (self.patch_grid_size, self.patch_grid_size):
            spatial_pos = self.spatial_pos
        else:
            spatial_pos = F.interpolate(
                self.spatial_pos.squeeze(2),
                size=(height, width),
                mode="bicubic",
                align_corners=False,
            ).unsqueeze(2)
        return x + temporal_pos.to(device=x.device, dtype=x.dtype) + spatial_pos.to(device=x.device, dtype=x.dtype)

    def _expand_to_patch_grid(self, x: Tensor) -> Tensor:
        if self.expand_factor == 1:
            return x
        batch_size, channels, frames, height, width = x.shape
        if (height, width) != (self.latent_grid_size, self.latent_grid_size):
            raise ValueError(
                f"Expected {self.latent_grid_size}x{self.latent_grid_size} latents before ViT upsample, "
                f"got {(height, width)}"
            )
        x = x.permute(0, 2, 3, 4, 1)
        x = self.token_expand(x)
        factor = self.expand_factor
        x = x.reshape(batch_size, frames, height, width, factor, factor, channels)
        return x.permute(0, 6, 1, 2, 4, 3, 5).reshape(
            batch_size,
            channels,
            frames,
            self.patch_grid_size,
            self.patch_grid_size,
        )

    def forward(self, latents: Tensor) -> Tensor:
        x = self.in_proj(latents)
        x = self._add_position(x)
        x = _apply_transformer_to_video_tokens(x, self.mixer)
        x = self._expand_to_patch_grid(x)
        x = self._add_position(x)
        return self.patch_blocks(x)


class VideoViTVAE(nn.Module):
    """Palette-aware video VAE with transformer token mixing.

    ``base_channels`` is kept for CLI/API compatibility with ``VideoVAE``.
    By default the transformer width is ``base_channels * 8``, matching the
    deepest channel width of the convolutional model.
    """

    def __init__(
        self,
        *,
        num_colors: int,
        base_channels: int = 24,
        latent_channels: int = 16,
        temporal_downsample: int = 0,
        latent_grid_size: int = 7,
        dropout: float = 0.01,
        hidden_dim: int | None = None,
        depth: int = 6,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        max_temporal_positions: int = 512,
        architecture: str = "hybrid",
    ) -> None:
        super().__init__()
        if architecture not in ("hybrid", "pure", "original", "swin", "swin-no-conv", "overlap"):
            raise ValueError(
                "architecture must be 'hybrid', 'pure', 'original', 'swin', 'swin-no-conv', or 'overlap'"
            )
        if temporal_downsample not in (0, 1):
            raise ValueError("temporal_downsample must be 0 or 1")
        if not (0.0 <= dropout < 1.0):
            raise ValueError("dropout must be in [0, 1)")
        if max_temporal_positions <= 0:
            raise ValueError("max_temporal_positions must be > 0")
        self.num_colors = num_colors
        self.latent_channels = latent_channels
        self.temporal_downsample = temporal_downsample
        self.latent_grid_size = normalize_latent_grid_size(latent_grid_size)
        self.architecture = architecture
        self.patch_size = (
            _original_patch_size_for_latent_grid(latent_grid_size=self.latent_grid_size)
            if architecture == "original"
            else _patch_size_for_latent_grid(latent_grid_size=self.latent_grid_size)
        )
        self.decoder_patch_size = (
            _swin_decoder_patch_size()
            if architecture.startswith("swin")
            else _overlap_decoder_patch_size()
            if architecture == "overlap"
            else self.patch_size
        )
        self.latent_height = _downsampled_spatial_size(
            VIDEO_VAE_FRAME_HEIGHT,
            latent_grid_size=self.latent_grid_size,
        )
        self.latent_width = _downsampled_spatial_size(
            VIDEO_VAE_FRAME_WIDTH,
            latent_grid_size=self.latent_grid_size,
        )
        self.hidden_dim = int(hidden_dim or base_channels * 8)
        self.max_temporal_positions = max_temporal_positions
        self.patch_height = _patch_grid_size(VIDEO_VAE_FRAME_HEIGHT, patch_size=self.patch_size)
        self.patch_width = _patch_grid_size(VIDEO_VAE_FRAME_WIDTH, patch_size=self.patch_size)
        self.patch_merge_factor = _merge_factor_for_latent_grid(
            patch_grid_size=self.patch_height,
            latent_grid_size=self.latent_grid_size,
        )
        if self.patch_height != self.patch_width:
            raise ValueError(f"Expected square patch grid, got {(self.patch_height, self.patch_width)}")

        temporal_patch = 2 if temporal_downsample == 1 else 1
        self.patch_embed = nn.Conv3d(
            num_colors,
            self.hidden_dim,
            kernel_size=(temporal_patch, self.patch_size, self.patch_size),
            stride=(temporal_patch, self.patch_size, self.patch_size),
        )
        if architecture == "original":
            self.patch_mixer = nn.Identity()
            self.patch_merge = nn.Identity()
        else:
            self.patch_mixer = nn.Sequential(
                nn.GELU(),
                nn.Conv3d(self.hidden_dim, self.hidden_dim, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
                nn.GELU(),
            )
            self.patch_merge = nn.Conv3d(
                self.hidden_dim,
                self.hidden_dim,
                kernel_size=(1, self.patch_merge_factor, self.patch_merge_factor),
                stride=(1, self.patch_merge_factor, self.patch_merge_factor),
            )
        self.encoder = _make_transformer_encoder(
            hidden_dim=self.hidden_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
        )
        self.encoder_out = nn.Conv3d(self.hidden_dim, latent_channels * 2, kernel_size=1)

        self.predictive_latent_pad = nn.Parameter(torch.zeros(1, latent_channels, 1, 1, 1))
        if architecture == "original":
            self.decoder_in = nn.Conv3d(latent_channels, self.hidden_dim, kernel_size=1)
            self.decoder = _make_transformer_encoder(
                hidden_dim=self.hidden_dim,
                depth=depth,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
            )
            self.decoder_out = nn.ConvTranspose3d(
                self.hidden_dim,
                num_colors,
                kernel_size=(temporal_patch, self.patch_size, self.patch_size),
                stride=(temporal_patch, self.patch_size, self.patch_size),
            )
        elif architecture == "hybrid":
            decoder_base_channels = base_channels * 2
            decoder_hidden_4 = decoder_base_channels * 2
            decoder_hidden_8 = decoder_base_channels * 4
            decoder_hidden_16 = decoder_base_channels * 8
            self.decoder_stem = ViTToConvDecoderStem(
                latent_channels=latent_channels,
                hidden_dim=self.hidden_dim,
                out_channels=decoder_hidden_16,
                latent_grid_size=self.latent_grid_size,
                depth=1,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                max_temporal_positions=max_temporal_positions,
            )
            self.decoder_block5 = ResidualBlock3D(decoder_hidden_16, dropout=dropout)
            self.decoder_up2 = SpatialUpsample3D(
                decoder_hidden_16,
                decoder_hidden_8,
                upsample_time=temporal_downsample == 1,
            )
            self.decoder_block4 = ResidualBlock3D(decoder_hidden_8, dropout=dropout)
            self.decoder_up3 = SpatialUpsample3D(decoder_hidden_8, decoder_hidden_4)
            self.decoder_block3 = ResidualBlock3D(decoder_hidden_4, dropout=dropout)
            self.decoder_up4 = SpatialUpsample3D(decoder_hidden_4, decoder_base_channels)
            self.decoder_block2 = ResidualBlock3D(decoder_base_channels, dropout=dropout)
            self.decoder_up5 = SpatialUpsample3D(decoder_base_channels, decoder_base_channels)
            self.decoder_block1 = ResidualBlock3D(decoder_base_channels, dropout=dropout)
            self.decoder_norm = FramewiseGroupNorm(_num_groups(decoder_base_channels), decoder_base_channels)
            self.decoder_out = CausalConv3d(decoder_base_channels, num_colors, kernel_size=3)
        elif architecture == "pure":
            self.decoder_stem = ViTToPatchDecoderStem(
                latent_channels=latent_channels,
                hidden_dim=self.hidden_dim,
                latent_grid_size=self.latent_grid_size,
                patch_grid_size=self.patch_height,
                depth=depth,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                max_temporal_positions=max_temporal_positions,
            )
            self.decoder_out = DirectPatchLogitDecoder(
                hidden_dim=self.hidden_dim,
                num_colors=num_colors,
                temporal_patch=temporal_patch,
                patch_size=self.patch_size,
                refine_depth=2,
            )
        elif architecture.startswith("swin"):
            self.decoder = HierarchicalSwinPatchDecoder(
                latent_channels=latent_channels,
                hidden_dim=self.hidden_dim,
                num_colors=num_colors,
                temporal_patch=temporal_patch,
                latent_grid_size=self.latent_grid_size,
                first_grid_size=self.patch_height,
                output_patch_size=self.decoder_patch_size,
                depth=depth,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                max_temporal_positions=max_temporal_positions,
                final_refine=architecture == "swin",
            )
        else:
            self.decoder = OverlappingPatchDecoder(
                latent_channels=latent_channels,
                hidden_dim=self.hidden_dim,
                num_colors=num_colors,
                temporal_patch=temporal_patch,
                latent_grid_size=self.latent_grid_size,
                depth=depth,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                max_temporal_positions=max_temporal_positions,
            )

        self.spatial_pos = nn.Parameter(torch.zeros(1, self.hidden_dim, 1, self.latent_height, self.latent_width))
        self.temporal_pos = nn.Parameter(torch.zeros(1, self.hidden_dim, max_temporal_positions, 1, 1))
        nn.init.trunc_normal_(self.spatial_pos, std=0.02)
        nn.init.trunc_normal_(self.temporal_pos, std=0.02)

    @staticmethod
    def kl_loss(mean: Tensor, logvar: Tensor) -> Tensor:
        return -0.5 * (1.0 + logvar - mean.square() - logvar.exp()).mean()

    def _load_from_state_dict(
        self,
        state_dict: dict[str, object],
        prefix: str,
        local_metadata: dict[str, object],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        predictive_pad_key = f"{prefix}predictive_latent_pad"
        if predictive_pad_key not in state_dict:
            state_dict[predictive_pad_key] = self.predictive_latent_pad.detach().clone()
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def _add_position(self, x: Tensor) -> Tensor:
        _, _, frames, height, width = x.shape
        if frames <= self.max_temporal_positions:
            temporal_pos = self.temporal_pos[:, :, :frames]
        else:
            temporal_pos = F.interpolate(
                self.temporal_pos.squeeze(-1).squeeze(-1),
                size=frames,
                mode="linear",
                align_corners=False,
            ).unsqueeze(-1).unsqueeze(-1)
        if (height, width) == (self.latent_height, self.latent_width):
            spatial_pos = self.spatial_pos
        else:
            spatial_pos = F.interpolate(
                self.spatial_pos.squeeze(2),
                size=(height, width),
                mode="bicubic",
                align_corners=False,
            ).unsqueeze(2)
        return x + temporal_pos.to(device=x.device, dtype=x.dtype) + spatial_pos.to(device=x.device, dtype=x.dtype)

    def _encode_tokens(self, x: Tensor) -> Tensor:
        batch_size, channels, frames, height, width = x.shape
        tokens = x.permute(0, 2, 3, 4, 1).reshape(batch_size, frames * height * width, channels)
        tokens = self.encoder(tokens)
        return tokens.reshape(batch_size, frames, height, width, channels).permute(0, 4, 1, 2, 3)

    def encode(self, video: Tensor) -> tuple[Tensor, Tensor]:
        assert video.shape[-2:] == (VIDEO_VAE_FRAME_HEIGHT, VIDEO_VAE_FRAME_WIDTH), (
            f"Expected video frames {(VIDEO_VAE_FRAME_HEIGHT, VIDEO_VAE_FRAME_WIDTH)}, "
            f"got {tuple(video.shape[-2:])}"
        )
        if video.ndim != 5:
            raise ValueError(f"Expected (B, C, T, H, W), got {tuple(video.shape)}")
        if video.shape[1] != self.num_colors:
            raise ValueError(f"Expected {self.num_colors} channels, got {video.shape[1]}.")
        if self.temporal_downsample == 1 and video.shape[2] % 2 != 0:
            video = torch.cat((video, video[:, :, -1:]), dim=2)
        x = self.patch_embed(video)
        if (x.shape[3], x.shape[4]) != (self.patch_height, self.patch_width):
            raise ValueError(
                f"Patch embedding produced spatial grid {(x.shape[3], x.shape[4])}, "
                f"expected {(self.patch_height, self.patch_width)}"
            )
        if self.architecture == "original":
            x = self._add_position(x)
            x = self._encode_tokens(x)
            mean, logvar = self.encoder_out(x).chunk(2, dim=1)
            return mean, torch.clamp(logvar, min=-30.0, max=10.0)
        x = self._add_position(x)
        x = self.patch_mixer(x)
        x = self.patch_merge(x)
        if (x.shape[3], x.shape[4]) != (self.latent_height, self.latent_width):
            raise ValueError(
                f"Patch merge produced spatial grid {(x.shape[3], x.shape[4])}, "
                f"expected {(self.latent_height, self.latent_width)}"
            )
        x = self._add_position(x)
        x = self._encode_tokens(x)
        mean, logvar = self.encoder_out(x).chunk(2, dim=1)
        return mean, torch.clamp(logvar, min=-30.0, max=10.0)

    def init_encode_stream_state(self) -> dict[str, object]:
        return {"chunks": []}

    def encode_stream(
        self,
        video: Tensor,
        state: dict[str, object] | None = None,
        *,
        final: bool = False,
    ) -> tuple[Tensor, Tensor, dict[str, object]]:
        """Compatibility streaming API.

        The ViT encoder attends over the full clip, so chunks are buffered and
        encoded when ``final=True``. Earlier calls return empty latent chunks.
        """
        state = self.init_encode_stream_state() if state is None else state
        chunks = list(state.get("chunks", []))
        chunks.append(video)
        if not final:
            empty = video.new_empty((video.shape[0], self.latent_channels, 0, self.latent_height, self.latent_width))
            return empty, empty, {"chunks": chunks}
        full_video = torch.cat(chunks, dim=2)
        mean, logvar = self.encode(full_video)
        return mean, logvar, self.init_encode_stream_state()

    def reparameterize(self, mean: Tensor, logvar: Tensor, sample_posterior: bool = True) -> Tensor:
        if not sample_posterior:
            return mean
        std = torch.exp(0.5 * logvar)
        return mean + std * torch.randn_like(std)

    def _latent_time_length(self, frames: int) -> int:
        if frames <= 0:
            raise ValueError("frames must be > 0")
        if self.temporal_downsample == 1:
            return (frames + 1) // 2
        return frames

    def _frames_for_latent_time(self, latent_frames: int, *, max_frames: int) -> int:
        if latent_frames <= 0:
            raise ValueError("latent_frames must be > 0")
        if self.temporal_downsample == 1:
            return min(max_frames, latent_frames * 2)
        return min(max_frames, latent_frames)

    def decode(self, latents: Tensor, *, output_shape: tuple[int, int, int] | None = None) -> Tensor:
        if self.architecture == "original":
            x = self.decoder_in(latents)
            x = self._add_position(x)
            x = _apply_transformer_to_video_tokens(x, self.decoder)
            x = self.decoder_out(x)
        elif self.architecture.startswith("swin") or self.architecture == "overlap":
            x = self.decoder(latents)
        else:
            x = self.decoder_stem(latents)
        if self.architecture == "hybrid":
            if (x.shape[3], x.shape[4]) != (14, 14):
                raise ValueError(f"Decoder stem produced spatial grid {(x.shape[3], x.shape[4])}, expected (14, 14)")
            x = self.decoder_block5(x)
            x = self.decoder_up2(x)
            x = self.decoder_block4(x)
            x = self.decoder_up3(x)
            x = self.decoder_block3(x)
            x = self.decoder_up4(x)
            x = self.decoder_block2(x)
            x = self.decoder_up5(x)
            x = self.decoder_block1(x)
            x = self.decoder_out(F.silu(self.decoder_norm(x)))
        elif self.architecture == "pure":
            if (x.shape[3], x.shape[4]) != (self.patch_height, self.patch_width):
                raise ValueError(
                    f"Decoder stem produced spatial grid {(x.shape[3], x.shape[4])}, "
                    f"expected {(self.patch_height, self.patch_width)}"
                )
            x = self.decoder_out(x)
        if output_shape is not None:
            output_frames, output_height, output_width = output_shape
            if x.shape[2] < output_frames or x.shape[3] < output_height or x.shape[4] < output_width:
                raise ValueError(
                    f"Decoded tensor shape {tuple(x.shape)} is smaller than requested output shape {output_shape}"
                )
            x = x[:, :, :output_frames, :output_height, :output_width]
        return x

    def forward_predictive(
        self,
        video: Tensor,
        *,
        max_drop_ratio: float = 0.3,
        sample_posterior: bool = True,
    ) -> VideoVAEPredictiveOutput:
        """Encode a prefix and decode a full sequence with learned future padding."""
        if video.ndim != 5:
            raise ValueError(f"Expected (B, C, T, H, W), got {tuple(video.shape)}")
        if video.shape[1] != self.num_colors:
            raise ValueError(f"Expected {self.num_colors} channels, got {video.shape[1]}.")
        if not (0.0 <= max_drop_ratio <= 1.0):
            raise ValueError("max_drop_ratio must be in [0, 1]")

        output_shape = (video.shape[2], video.shape[3], video.shape[4])
        full_latent_frames = self._latent_time_length(video.shape[2])
        max_dropped_latents = int((full_latent_frames - 1) * max_drop_ratio)
        if max_dropped_latents > 0:
            dropped_latents = int(torch.randint(max_dropped_latents + 1, (), device=video.device).item())
        else:
            dropped_latents = 0
        observed_latents = full_latent_frames - dropped_latents
        observed_frames = self._frames_for_latent_time(observed_latents, max_frames=video.shape[2])

        mean, logvar = self.encode(video[:, :, :observed_frames])
        latents = self.reparameterize(mean, logvar, sample_posterior=sample_posterior)
        pad_latents = full_latent_frames - latents.shape[2]
        if pad_latents > 0:
            pad = self.predictive_latent_pad.to(dtype=latents.dtype)
            pad = pad.expand(latents.shape[0], -1, pad_latents, latents.shape[3], latents.shape[4])
            decoder_latents = torch.cat((latents, pad), dim=2)
        else:
            decoder_latents = latents
        logits = self.decode(decoder_latents, output_shape=output_shape)
        return VideoVAEPredictiveOutput(
            logits=logits,
            posterior_mean=mean,
            posterior_logvar=logvar,
            latents=decoder_latents,
            observed_frames=observed_frames,
            observed_latents=observed_latents,
            dropped_latents=dropped_latents,
        )

    def forward(
        self,
        video: Tensor,
        *,
        sample_posterior: bool = True,
        predictive_reconstruction: bool = False,
        predictive_max_drop_ratio: float = 0.3,
    ) -> VideoVAEOutput:
        """Accept one-hot palette frames ``(B, C, T, H, W)``."""
        if predictive_reconstruction:
            return self.forward_predictive(
                video,
                max_drop_ratio=predictive_max_drop_ratio,
                sample_posterior=sample_posterior,
            )
        if video.ndim != 5:
            raise ValueError(f"Expected (B, C, T, H, W), got {tuple(video.shape)}")
        if video.shape[1] != self.num_colors:
            raise ValueError(f"Expected {self.num_colors} channels, got {video.shape[1]}.")
        output_shape = (video.shape[2], video.shape[3], video.shape[4])
        mean, logvar = self.encode(video)
        latents = self.reparameterize(mean, logvar, sample_posterior=sample_posterior)
        logits = self.decode(latents, output_shape=output_shape)
        return VideoVAEOutput(
            logits=logits,
            posterior_mean=mean,
            posterior_logvar=logvar,
            latents=latents,
        )


@dataclass(frozen=True)
class VideoViTVAEConfig:
    architecture: str
    patch_size: int
    patch_merge_factor: int
    decoder_grid_size: int
    decoder_upsample_depth: int
    hidden_dim: int
    depth: int
    num_heads: int
    mlp_ratio: float
    max_temporal_positions: int
