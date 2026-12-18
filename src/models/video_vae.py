"""Video VAE with a fully learned asymmetric encoder/decoder.

Default spatial path: 5 learned 2x spatial downsamples for a total
compression of 32x. On 224x224 inputs this produces a 7x7 latent grid.
Optionally the deepest spatial stage can be removed, yielding a 14x14 latent
grid instead.

Temporal compression is configurable: 0 or 1 learned temporal downsamples. When
enabled, encoder downsample stage 4 packs adjacent frame pairs before a causal
conv, so the latent time length becomes ``ceil(T / 2)`` and the decoder
upsamples time back to the original length during ``forward``.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch
from einops import rearrange
from torch import Tensor, nn
from torch.nn import functional as F


def _num_groups(channels: int, preferred: int = 8) -> int:
    groups = min(preferred, channels)
    while groups > 1 and channels % groups != 0:
        groups -= 1
    return groups


def _spatial_replicate_pad3d(x: Tensor, pad_h: int, pad_w: int) -> Tensor:
    """Spatial-only replicate pad on a 5D (B, C, T, H, W) tensor.

    Implemented via a 2D reshape because ``replication_pad3d_backward`` uses
    32-bit indexing internally and overflows for large video tensors (PyTorch
    issue with large B*C*T*H*W). ``replication_pad2d`` uses 64-bit indexing.
    """
    if pad_h <= 0 and pad_w <= 0:
        return x
    batch_size, channels, frames, height, width = x.shape
    # Move T next to B so we can collapse them into the batch dim of a 2D pad.
    x2d = x.permute(0, 2, 1, 3, 4).reshape(batch_size * frames, channels, height, width)
    x2d = F.pad(x2d, (pad_w, pad_w, pad_h, pad_h), mode="replicate")
    new_h = height + 2 * pad_h
    new_w = width + 2 * pad_w
    return x2d.reshape(batch_size, frames, channels, new_h, new_w).permute(0, 2, 1, 3, 4)


LATENT_GRID_SIZE_CHOICES = (7, 14)


def normalize_latent_grid_size(latent_grid_size: int = 7) -> int:
    latent_grid_size = int(latent_grid_size)
    if latent_grid_size not in LATENT_GRID_SIZE_CHOICES:
        raise ValueError(f"latent_grid_size must be one of {LATENT_GRID_SIZE_CHOICES}")
    return latent_grid_size


def resolve_latent_grid_size(
    model_cfg: Mapping[str, object] | None = None,
    legacy_cfg: Mapping[str, object] | None = None,
    *,
    default: int = 7,
) -> int:
    for cfg in (model_cfg, legacy_cfg):
        if cfg is None:
            continue
        latent_grid_size = cfg.get("latent_grid_size")
        if latent_grid_size is not None:
            return normalize_latent_grid_size(int(latent_grid_size))
        if "remove_down5_block6" in cfg:
            return 14 if bool(cfg.get("remove_down5_block6")) else 7
    return normalize_latent_grid_size(default)


def _num_spatial_downsamples(*, latent_grid_size: int = 7) -> int:
    return 4 if normalize_latent_grid_size(latent_grid_size) == 14 else 5


def _downsampled_spatial_size(size: int, *, latent_grid_size: int = 7) -> int:
    latent_grid_size = normalize_latent_grid_size(latent_grid_size)
    for _ in range(_num_spatial_downsamples(latent_grid_size=latent_grid_size)):
        size = (size + 1) // 2
    return size


VIDEO_VAE_FRAME_HEIGHT = 224
VIDEO_VAE_FRAME_WIDTH = 224
VIDEO_VAE_LATENT_HEIGHT = _downsampled_spatial_size(VIDEO_VAE_FRAME_HEIGHT)
VIDEO_VAE_LATENT_WIDTH = _downsampled_spatial_size(VIDEO_VAE_FRAME_WIDTH)


class FramewiseGroupNorm(nn.GroupNorm):
    """GroupNorm applied independently to each timestep."""

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 5:
            raise ValueError(f"Expected video tensor with shape (B, C, T, H, W), got {tuple(x.shape)}")
        batch_size, channels, frames, height, width = x.shape
        x = rearrange(x, "b c t h w -> (b t) c h w")
        x = super().forward(x)
        return rearrange(x, "(b t) c h w -> b c t h w", b=batch_size, t=frames, c=channels, h=height, w=width)


@dataclass
class VideoVAEOutput:
    logits: Tensor
    posterior_mean: Tensor
    posterior_logvar: Tensor
    latents: Tensor


@dataclass
class VideoVAEPredictiveOutput(VideoVAEOutput):
    observed_frames: int
    observed_latents: int
    dropped_latents: int


class CausalConv3d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int, int] = 3,
        stride: int | tuple[int, int, int] = 1,
        groups: int = 1,
        bias: bool = True,
        pad_spatial: bool = True,
    ) -> None:
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size, kernel_size)
        if isinstance(stride, int):
            stride = (stride, stride, stride)
        if groups <= 0:
            raise ValueError("groups must be > 0")
        self.kernel_size = kernel_size
        self.pad_spatial = pad_spatial
        self.conv = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            groups=groups,
            bias=bias,
        )

    def forward(self, x: Tensor) -> Tensor:
        pad_t = self.kernel_size[0] - 1
        pad_h = self.kernel_size[1] // 2 if self.pad_spatial else 0
        pad_w = self.kernel_size[2] // 2 if self.pad_spatial else 0

        if pad_t > 0:
            first_frame = x[:, :, :1].expand(-1, -1, pad_t, -1, -1)
            x = torch.cat((first_frame, x), dim=2)
        if pad_h > 0 or pad_w > 0:
            x = _spatial_replicate_pad3d(x, pad_h, pad_w)
        return self.conv(x)

    def forward_stream(self, x: Tensor, state: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
        pad_t = self.kernel_size[0] - 1
        pad_h = self.kernel_size[1] // 2 if self.pad_spatial else 0
        pad_w = self.kernel_size[2] // 2 if self.pad_spatial else 0

        if pad_t > 0:
            if state is None:
                history = x[:, :, :1].expand(-1, -1, pad_t, -1, -1)
            else:
                if state.shape[2] != pad_t:
                    raise ValueError(f"Expected temporal state with {pad_t} frames, got {state.shape[2]}")
                history = state
            x = torch.cat((history, x), dim=2)
            next_state = x[:, :, -pad_t:]
        else:
            next_state = None

        if pad_h > 0 or pad_w > 0:
            x = _spatial_replicate_pad3d(x, pad_h, pad_w)
        return self.conv(x), next_state


class ResidualBlock3D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int | None = None,
        *,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        out_channels = in_channels if out_channels is None else out_channels
        if not (0.0 <= dropout < 1.0):
            raise ValueError("dropout must be in [0, 1)")
        self.norm1 = FramewiseGroupNorm(_num_groups(in_channels), in_channels)
        self.conv1 = CausalConv3d(in_channels, out_channels, kernel_size=3)
        self.norm2 = FramewiseGroupNorm(_num_groups(out_channels), out_channels)
        self.dropout = nn.Dropout3d(dropout)
        self.conv2 = CausalConv3d(out_channels, out_channels, kernel_size=3)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv3d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x: Tensor) -> Tensor:
        residual = self.skip(x)
        x = self.conv1(F.silu(self.norm1(x)))
        x = self.conv2(self.dropout(F.silu(self.norm2(x))))
        return x + residual

    def forward_stream(
        self,
        x: Tensor,
        state: dict[str, Tensor | None] | None = None,
    ) -> tuple[Tensor, dict[str, Tensor | None]]:
        state = {} if state is None else state
        residual = self.skip(x)
        x, conv1_state = self.conv1.forward_stream(F.silu(self.norm1(x)), state.get("conv1"))
        x, conv2_state = self.conv2.forward_stream(
            self.dropout(F.silu(self.norm2(x))),
            state.get("conv2"),
        )
        return x + residual, {"conv1": conv1_state, "conv2": conv2_state}


class Downsample3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, *, downsample_time: bool = False) -> None:
        super().__init__()
        self.downsample_time = downsample_time
        conv_in_channels = in_channels * (2 if downsample_time else 1)
        self.conv = CausalConv3d(conv_in_channels, out_channels, kernel_size=3, stride=(1, 2, 2))

    def forward(self, x: Tensor) -> Tensor:
        if self.downsample_time:
            if x.shape[2] % 2 != 0:
                x = torch.cat((x, x[:, :, -1:]), dim=2)
            x = rearrange(x, "b c (t pair) h w -> b (c pair) t h w", pair=2)
        return self.conv(x)

    def forward_stream(
        self,
        x: Tensor,
        state: dict[str, Tensor | None] | None = None,
        *,
        final: bool = False,
    ) -> tuple[Tensor, dict[str, Tensor | None]]:
        state = {} if state is None else state
        pending = state.get("pending")
        conv_state = state.get("conv")

        if self.downsample_time:
            if pending is not None:
                x = torch.cat((pending, x), dim=2)
            if x.shape[2] % 2 != 0:
                if final:
                    x = torch.cat((x, x[:, :, -1:]), dim=2)
                    pending = None
                else:
                    pending = x[:, :, -1:]
                    x = x[:, :, :-1]
            else:
                pending = None
            if x.shape[2] == 0:
                out_h = (x.shape[3] + 2 * (self.conv.kernel_size[1] // 2) - self.conv.kernel_size[1]) // self.conv.conv.stride[1] + 1
                out_w = (x.shape[4] + 2 * (self.conv.kernel_size[2] // 2) - self.conv.kernel_size[2]) // self.conv.conv.stride[2] + 1
                empty = x.new_empty((x.shape[0], self.conv.conv.out_channels, 0, out_h, out_w))
                return empty, {"conv": conv_state, "pending": pending}
            x = rearrange(x, "b c (t pair) h w -> b (c pair) t h w", pair=2)

        x, conv_state = self.conv.forward_stream(x, conv_state)
        return x, {"conv": conv_state, "pending": pending}


class SpatialUpsample3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, *, upsample_time: bool = False) -> None:
        super().__init__()
        stride_t = 2 if upsample_time else 1
        self.time_scale = stride_t
        # Fuse nearest-neighbor upsample + conv into one transposed-conv op.
        # Temporal padding stays left-aligned (no symmetric padding), then we trim
        # any extra tail frames so each stage matches the expected scale exactly.
        self.deconv = nn.ConvTranspose3d(
            in_channels,
            out_channels,
            kernel_size=(3, 4, 4),
            stride=(stride_t, 2, 2),
            padding=(0, 1, 1),
            output_padding=(0, 0, 0),
            bias=True,
        )

    def forward(self, x: Tensor) -> Tensor:
        target_t = x.shape[2] * self.time_scale
        x = self.deconv(x)
        if x.shape[2] < target_t:
            raise ValueError(
                f"Upsample produced too few frames: got {x.shape[2]}, expected >= {target_t}"
            )
        if x.shape[2] > target_t:
            x = x[:, :, :target_t]
        return x


class VideoVAE(nn.Module):
    """Palette-aware 3D convolutional VAE with a wider decoder hierarchy.

    Encoder: learned stem -> 5 learned spatial downsamples -> latent
    Decoder: latent -> 5 learned upsamples -> full resolution logits

    Spatial compression: 32x by default, or 16x with ``latent_grid_size=14``.
    Temporal compression: 1x or 2x depending on ``temporal_downsample``.
    Decoder width mirrors the encoder width at each stage.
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
    ) -> None:
        super().__init__()
        if temporal_downsample not in (0, 1):
            raise ValueError("temporal_downsample must be 0 or 1")
        if not (0.0 <= dropout < 1.0):
            raise ValueError("dropout must be in [0, 1)")
        self.num_colors = num_colors
        self.latent_channels = latent_channels
        self.temporal_downsample = temporal_downsample
        self.latent_grid_size = normalize_latent_grid_size(latent_grid_size)
        wide_latent_grid = self.latent_grid_size == 14

        hidden_2 = base_channels * 2
        hidden_4 = base_channels * 4
        hidden_8 = base_channels * 8
        encoder_projection_channels = latent_channels * 2
        decoder_base_channels = base_channels
        decoder_hidden_4 = decoder_base_channels * 2
        decoder_hidden_8 = decoder_base_channels * 4
        decoder_hidden_16 = decoder_base_channels * 8
        decoder_input_channels = latent_channels

        self.encoder_in = CausalConv3d(num_colors, base_channels, kernel_size=3)
        self.encoder_block1 = ResidualBlock3D(base_channels, dropout=dropout)
        self.encoder_down1 = Downsample3D(base_channels, base_channels)
        self.encoder_block2 = ResidualBlock3D(base_channels, dropout=dropout)
        self.encoder_down2 = Downsample3D(base_channels, hidden_2)
        self.encoder_block3 = ResidualBlock3D(hidden_2, dropout=dropout)
        self.encoder_down3 = Downsample3D(hidden_2, hidden_4)
        self.encoder_block4 = ResidualBlock3D(hidden_4, dropout=dropout)
        self.encoder_down4 = Downsample3D(hidden_4, hidden_8, downsample_time=temporal_downsample == 1)
        self.encoder_block5 = ResidualBlock3D(hidden_8, dropout=dropout)
        if wide_latent_grid:
            self.encoder_down5 = nn.Identity()
            self.encoder_block6 = nn.Identity()
        else:
            self.encoder_down5 = Downsample3D(hidden_8, hidden_8)
            self.encoder_block6 = ResidualBlock3D(hidden_8, dropout=dropout)
        self.encoder_mid = ResidualBlock3D(hidden_8, dropout=dropout)
        self.encoder_out = nn.Conv3d(hidden_8, encoder_projection_channels, kernel_size=1)
        self.predictive_latent_pad = nn.Parameter(torch.zeros(1, latent_channels, 1, 1, 1))
        self.decoder_in = nn.Conv3d(decoder_input_channels, decoder_hidden_16, kernel_size=1)
        self.decoder_mid = ResidualBlock3D(decoder_hidden_16, dropout=dropout)
        if wide_latent_grid:
            self.decoder_block6 = nn.Identity()
            self.decoder_up1 = nn.Identity()
        else:
            self.decoder_block6 = ResidualBlock3D(decoder_hidden_16, dropout=dropout)
            self.decoder_up1 = SpatialUpsample3D(
                decoder_hidden_16,
                decoder_hidden_16,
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
        for legacy_prefix in (f"{prefix}encoder_global_attn.", f"{prefix}decoder_global_attn."):
            legacy_keys = [key for key in state_dict if key.startswith(legacy_prefix)]
            for key in legacy_keys:
                state_dict.pop(key)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def encode(self, video: Tensor) -> tuple[Tensor, Tensor]:
        assert video.shape[-2:] == (VIDEO_VAE_FRAME_HEIGHT, VIDEO_VAE_FRAME_WIDTH), (
            f"Expected video frames {(VIDEO_VAE_FRAME_HEIGHT, VIDEO_VAE_FRAME_WIDTH)}, "
            f"got {tuple(video.shape[-2:])}"
        )
        x = self.encoder_in(video)
        x = self.encoder_block1(x)
        x = self.encoder_down1(x)
        x = self.encoder_block2(x)
        x = self.encoder_down2(x)
        x = self.encoder_block3(x)
        x = self.encoder_down3(x)
        x = self.encoder_block4(x)
        x = self.encoder_down4(x)
        x = self.encoder_block5(x)
        if self.latent_grid_size != 14:
            x = self.encoder_down5(x)
            x = self.encoder_block6(x)
        x = self.encoder_mid(x)
        mean, logvar = self.encoder_out(x).chunk(2, dim=1)
        return mean, torch.clamp(logvar, min=-30.0, max=10.0)

    def init_encode_stream_state(self) -> dict[str, object]:
        return {}

    def encode_stream(
        self,
        video: Tensor,
        state: dict[str, object] | None = None,
        *,
        final: bool = False,
    ) -> tuple[Tensor, Tensor, dict[str, object]]:
        """Stream encoder chunks with temporal carry between calls.

        This preserves causal convolution and temporal-packing state across
        chunk boundaries for the dense encoder path.
        """
        assert video.shape[-2:] == (VIDEO_VAE_FRAME_HEIGHT, VIDEO_VAE_FRAME_WIDTH), (
            f"Expected video frames {(VIDEO_VAE_FRAME_HEIGHT, VIDEO_VAE_FRAME_WIDTH)}, "
            f"got {tuple(video.shape[-2:])}"
        )
        state = {} if state is None else state
        x, encoder_in_state = self.encoder_in.forward_stream(video, state.get("encoder_in"))

        x, encoder_block1_state = self.encoder_block1.forward_stream(x, state.get("encoder_block1"))
        x, encoder_down1_state = self.encoder_down1.forward_stream(x, state.get("encoder_down1"), final=final)
        x, encoder_block2_state = self.encoder_block2.forward_stream(x, state.get("encoder_block2"))
        x, encoder_down2_state = self.encoder_down2.forward_stream(x, state.get("encoder_down2"), final=final)
        x, encoder_block3_state = self.encoder_block3.forward_stream(x, state.get("encoder_block3"))
        x, encoder_down3_state = self.encoder_down3.forward_stream(x, state.get("encoder_down3"), final=final)
        x, encoder_block4_state = self.encoder_block4.forward_stream(x, state.get("encoder_block4"))
        x, encoder_down4_state = self.encoder_down4.forward_stream(x, state.get("encoder_down4"), final=final)
        x, encoder_block5_state = self.encoder_block5.forward_stream(x, state.get("encoder_block5"))
        if self.latent_grid_size != 14:
            x, encoder_down5_state = self.encoder_down5.forward_stream(x, state.get("encoder_down5"), final=final)
        else:
            encoder_down5_state = state.get("encoder_down5")

        next_state: dict[str, object] = {
            "encoder_in": encoder_in_state,
            "encoder_block1": encoder_block1_state,
            "encoder_down1": encoder_down1_state,
            "encoder_block2": encoder_block2_state,
            "encoder_down2": encoder_down2_state,
            "encoder_block3": encoder_block3_state,
            "encoder_down3": encoder_down3_state,
            "encoder_block4": encoder_block4_state,
            "encoder_down4": encoder_down4_state,
            "encoder_block5": encoder_block5_state,
            "encoder_down5": encoder_down5_state,
            "encoder_block6": state.get("encoder_block6"),
            "encoder_mid": state.get("encoder_mid"),
        }
        if x.shape[2] == 0:
            empty = x.new_empty((x.shape[0], self.latent_channels, 0, x.shape[3], x.shape[4]))
            return empty, empty, next_state

        if self.latent_grid_size != 14:
            x, encoder_block6_state = self.encoder_block6.forward_stream(x, state.get("encoder_block6"))
        else:
            encoder_block6_state = state.get("encoder_block6")
        x, encoder_mid_state = self.encoder_mid.forward_stream(x, state.get("encoder_mid"))
        mean, logvar = self.encoder_out(x).chunk(2, dim=1)
        next_state["encoder_block6"] = encoder_block6_state
        next_state["encoder_mid"] = encoder_mid_state
        return mean, torch.clamp(logvar, min=-30.0, max=10.0), next_state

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
        x = self.decoder_in(latents)
        x = self.decoder_mid(x)
        if self.latent_grid_size != 14:
            x = self.decoder_block6(x)
            x = self.decoder_up1(x)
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
        if output_shape is not None:
            output_frames, output_height, output_width = output_shape
            if (
                x.shape[2] < output_frames
                or x.shape[3] < output_height
                or x.shape[4] < output_width
            ):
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
        decoder_latent_noise_std: float = 0.0,
        decoder_latent_noise_prob: float = 1.0,
    ) -> VideoVAEPredictiveOutput:
        """Encode a prefix and decode a full sequence with learned future padding."""
        if video.ndim != 5:
            raise ValueError(f"Expected (B, C, T, H, W), got {tuple(video.shape)}")
        if video.shape[1] != self.num_colors:
            raise ValueError(
                f"Expected {self.num_colors} channels, got {video.shape[1]}."
            )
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
        if (isinstance(decoder_latent_noise_std, Tensor) or decoder_latent_noise_std > 0.0) and decoder_latent_noise_prob > 0.0:
            shape = (decoder_latents.shape[0], 1, decoder_latents.shape[2], 1, 1)
            scale = (
                decoder_latent_noise_std.to(device=decoder_latents.device, dtype=torch.float32)
                if isinstance(decoder_latent_noise_std, Tensor)
                else decoder_latents.new_tensor(float(decoder_latent_noise_std), dtype=torch.float32)
            )
            sigma = torch.rand(shape, device=decoder_latents.device, dtype=torch.float32) * scale
            if decoder_latent_noise_prob < 1.0:
                sigma = sigma * (torch.rand(shape, device=decoder_latents.device) < float(decoder_latent_noise_prob)).float()
            decoder_latents = decoder_latents + torch.randn_like(decoder_latents) * sigma.to(dtype=decoder_latents.dtype)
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
        decoder_latent_noise_std: float = 0.0,
        decoder_latent_noise_prob: float = 1.0,
    ) -> VideoVAEOutput:
        """Accept one-hot palette frames ``(B, C, T, H, W)``."""
        if predictive_reconstruction:
            return self.forward_predictive(
                video,
                max_drop_ratio=predictive_max_drop_ratio,
                sample_posterior=sample_posterior,
                decoder_latent_noise_std=decoder_latent_noise_std,
                decoder_latent_noise_prob=decoder_latent_noise_prob,
            )
        if video.ndim != 5:
            raise ValueError(f"Expected (B, C, T, H, W), got {tuple(video.shape)}")
        if video.shape[1] != self.num_colors:
            raise ValueError(
                f"Expected {self.num_colors} channels, got {video.shape[1]}."
            )
        output_shape = (video.shape[2], video.shape[3], video.shape[4])
        mean, logvar = self.encode(video)
        latents = self.reparameterize(mean, logvar, sample_posterior=sample_posterior)
        decoder_latents = latents
        if (isinstance(decoder_latent_noise_std, Tensor) or decoder_latent_noise_std > 0.0) and decoder_latent_noise_prob > 0.0:
            shape = (latents.shape[0], 1, latents.shape[2], 1, 1)
            scale = (
                decoder_latent_noise_std.to(device=latents.device, dtype=torch.float32)
                if isinstance(decoder_latent_noise_std, Tensor)
                else latents.new_tensor(float(decoder_latent_noise_std), dtype=torch.float32)
            )
            sigma = torch.rand(shape, device=latents.device, dtype=torch.float32) * scale
            if decoder_latent_noise_prob < 1.0:
                sigma = sigma * (torch.rand(shape, device=latents.device) < float(decoder_latent_noise_prob)).float()
            decoder_latents = latents + torch.randn_like(latents) * sigma.to(dtype=latents.dtype)
        logits = self.decode(decoder_latents, output_shape=output_shape)
        return VideoVAEOutput(
            logits=logits,
            posterior_mean=mean,
            posterior_logvar=logvar,
            latents=latents,
        )
