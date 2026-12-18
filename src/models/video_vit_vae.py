"""ViT-backed palette Video VAE.

The public tensor contract mirrors :mod:`src.models.video_vae`: inputs are
one-hot palette videos with shape ``(B, C, T, 224, 224)``, outputs expose
``logits``, ``posterior_mean``, ``posterior_logvar``, and ``latents``, and
the temporal bottleneck can be either full-rate or 2x downsampled.
"""
from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

try:
    from torch.nn.attention.flex_attention import (
        create_block_mask as _create_flex_block_mask,
        flex_attention as _flex_attention,
    )
    _HAS_FLEX_ATTENTION = True
except Exception:  # pragma: no cover - fallback for older PyTorch
    _create_flex_block_mask = None
    _flex_attention = None
    _HAS_FLEX_ATTENTION = False

_SLIDING_WINDOW_BLOCK_MASK_CACHE: dict[tuple[int, int, int, str, int | None], Any] = {}
_COMPILED_FLEX_ATTENTION: Any = None


def _get_compiled_flex_attention() -> Any:
    global _COMPILED_FLEX_ATTENTION
    if _COMPILED_FLEX_ATTENTION is None and _flex_attention is not None:
        _COMPILED_FLEX_ATTENTION = torch.compile(_flex_attention)
    return _COMPILED_FLEX_ATTENTION


def _get_sliding_window_block_mask(
    *,
    frames: int,
    tokens_per_frame: int,
    window_size: int,
    device: torch.device,
) -> Any | None:
    if not _HAS_FLEX_ATTENTION or _create_flex_block_mask is None:
        return None
    if device.type != "cuda" or frames <= 1:
        return None
    seq_len = int(frames) * int(tokens_per_frame)
    if seq_len < 128:
        return None
    key = (int(frames), int(tokens_per_frame), int(window_size), device.type, device.index)
    cached = _SLIDING_WINDOW_BLOCK_MASK_CACHE.get(key)
    if cached is not None:
        return cached
    tpf = int(tokens_per_frame)
    win_minus_1 = int(window_size) - 1

    def _mask_mod(b: Tensor, h: Tensor, q_idx: Tensor, kv_idx: Tensor) -> Tensor:
        q_f = q_idx // tpf
        kv_f = kv_idx // tpf
        return (kv_f <= q_f) & (kv_f >= q_f - win_minus_1)

    with torch.inference_mode(False), torch.no_grad():
        block_mask = _create_flex_block_mask(
            _mask_mod,
            B=None,
            H=None,
            Q_LEN=seq_len,
            KV_LEN=seq_len,
            device=device,
        )
    _SLIDING_WINDOW_BLOCK_MASK_CACHE[key] = block_mask
    return block_mask

from src.models.video_vae import (
    VIDEO_VAE_FRAME_HEIGHT,
    VIDEO_VAE_FRAME_WIDTH,
    VideoVAEOutput,
    VideoVAEPredictiveOutput,
    _downsampled_spatial_size,
    normalize_latent_grid_size,
)


_HIERARCHICAL_PATCH_SIZE = 8
_OVERLAP_DECODER_PATCH_SIZE = 8
_OVERLAP_DECODER_STRIDE = 4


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


def _make_temporal_causal_window_mask_from_positions(
    *,
    query_frame_positions: Tensor,
    key_frame_positions: Tensor,
    window_size: int,
) -> Tensor:
    if window_size <= 0:
        raise ValueError("window_size must be > 0")
    query_frames = query_frame_positions.unsqueeze(1)
    key_frames = key_frame_positions.unsqueeze(0)
    return (key_frames > query_frames) | (key_frames < query_frames - (window_size - 1))


def _temporal_context_frames(*, depth: int, window_size: int) -> int:
    if depth <= 0:
        raise ValueError("depth must be > 0")
    if window_size <= 0:
        raise ValueError("window_size must be > 0")
    return depth * (window_size - 1)


def _latent_time_length_for_frames(frames: int, *, temporal_downsample: int) -> int:
    if frames <= 0:
        raise ValueError("frames must be > 0")
    if temporal_downsample == 1:
        return (frames + 1) // 2
    return frames


def _validate_temporal_position_encoding(value: str) -> str:
    if value not in {"learned", "rope"}:
        raise ValueError("temporal_position_encoding must be 'learned' or 'rope'")
    return value


_LATENT_BOUND_CHOICES = ("none", "tanh", "rmsnorm")


def _validate_latent_bound(value: str) -> str:
    if value not in _LATENT_BOUND_CHOICES:
        raise ValueError(f"latent_bound must be one of {_LATENT_BOUND_CHOICES}, got {value!r}")
    return value


def add_decoder_latent_noise(
    latents: Tensor,
    *,
    noise_std: float | Tensor,
    noise_prob: float = 1.0,
) -> Tensor:
    """Inject per-frame uniform Gaussian noise ``σ ~ U(0, noise_std)`` before decoding.

    A fraction ``(1 - noise_prob)`` of frames remain clean (``σ = 0``) so the
    decoder preserves exact oracle fidelity while hardening against diffusion drift.
    Accepts a 0-D Tensor for ``noise_std`` to avoid ``torch.compile`` recompilations
    when ramping noise magnitude across training steps.
    """
    if noise_prob <= 0.0:
        return latents
    if not isinstance(noise_std, Tensor):
        if noise_std <= 0.0:
            return latents
        scale = latents.new_tensor(float(noise_std), dtype=torch.float32)
    else:
        scale = noise_std.to(device=latents.device, dtype=torch.float32)
    shape = (latents.shape[0], 1, latents.shape[2], 1, 1)
    sigma = torch.rand(shape, device=latents.device, dtype=torch.float32) * scale
    if noise_prob < 1.0:
        mask = (torch.rand(shape, device=latents.device) < float(noise_prob)).to(dtype=torch.float32)
        sigma = sigma * mask
    noise = torch.randn_like(latents) * sigma.to(dtype=latents.dtype)
    return latents + noise


def _validate_attention_backend(value: str) -> str:
    if value not in {"sdpa", "manual"}:
        raise ValueError("attention_backend must be 'sdpa' or 'manual'")
    return value


def _compute_temporal_rope_cos_sin(
    *,
    head_dim: int,
    frame_positions: Tensor,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor] | None:
    rope_dim = head_dim - (head_dim % 2)
    if rope_dim == 0:
        return None
    inv_freq = 1.0 / (
        10000.0
        ** (torch.arange(0, rope_dim, 2, device=device, dtype=torch.float32) / rope_dim)
    )
    angles = frame_positions.to(device=device, dtype=torch.float32).unsqueeze(1) * inv_freq.unsqueeze(0)
    cos = angles.cos().repeat_interleave(2, dim=-1).to(dtype=dtype).unsqueeze(0).unsqueeze(0)
    sin = angles.sin().repeat_interleave(2, dim=-1).to(dtype=dtype).unsqueeze(0).unsqueeze(0)
    return cos, sin


def _apply_temporal_rope(
    x: Tensor,
    frame_positions: Tensor,
    *,
    rope_cos_sin: tuple[Tensor, Tensor] | None = None,
) -> Tensor:
    rope_dim = x.shape[-1] - (x.shape[-1] % 2)
    if rope_dim == 0:
        return x
    if rope_cos_sin is None:
        rope_cos_sin = _compute_temporal_rope_cos_sin(
            head_dim=x.shape[-1],
            frame_positions=frame_positions,
            device=x.device,
            dtype=x.dtype,
        )
    assert rope_cos_sin is not None
    cos, sin = rope_cos_sin
    x_rope = x[..., :rope_dim]
    x_pass = x[..., rope_dim:]
    x_even = x_rope[..., 0::2]
    x_odd = x_rope[..., 1::2]
    x_rotated = torch.stack((-x_odd, x_even), dim=-1).flatten(-2)
    x_rope = (x_rope * cos) + (x_rotated * sin)
    if x_pass.numel() == 0:
        return x_rope
    return torch.cat((x_rope, x_pass), dim=-1)


class TemporalCausalSelfAttention(nn.Module):
    def __init__(
        self,
        *,
        hidden_dim: int,
        num_heads: int,
        dropout: float,
        temporal_position_encoding: str,
        attention_backend: str,
    ) -> None:
        super().__init__()
        if num_heads <= 0:
            raise ValueError("num_heads must be > 0")
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim={hidden_dim} must be divisible by num_heads={num_heads}")
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim**-0.5
        self.temporal_position_encoding = _validate_temporal_position_encoding(temporal_position_encoding)
        self.attention_backend = _validate_attention_backend(attention_backend)
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3)
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.proj_drop = nn.Dropout(dropout)

    def forward(
        self,
        x: Tensor,
        *,
        frame_positions: Tensor | None,
        attn_mask: Tensor | None,
        block_mask: Any | None = None,
        rope_cos_sin: tuple[Tensor, Tensor] | None = None,
        past_key_value: tuple[Tensor, Tensor] | None = None,
        max_cache_tokens: int = 0,
        use_cache: bool = False,
    ) -> Tensor | tuple[Tensor, tuple[Tensor, Tensor] | None]:
        batch_size, tokens, channels = x.shape
        qkv = self.qkv(x).reshape(batch_size, tokens, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        query, key, value = qkv.unbind(0)
        if self.temporal_position_encoding == "rope" and frame_positions is not None:
            query = _apply_temporal_rope(query, frame_positions, rope_cos_sin=rope_cos_sin)
            key = _apply_temporal_rope(key, frame_positions, rope_cos_sin=rope_cos_sin)
        if past_key_value is not None:
            past_k, past_v = past_key_value
            key = torch.cat((past_k.to(device=key.device, dtype=key.dtype), key), dim=2)
            value = torch.cat((past_v.to(device=value.device, dtype=value.dtype), value), dim=2)

        next_kv: tuple[Tensor, Tensor] | None = None
        if use_cache and max_cache_tokens > 0:
            next_kv = (
                key[:, :, -max_cache_tokens:].detach(),
                value[:, :, -max_cache_tokens:].detach(),
            )

        use_flex = (
            self.attention_backend == "sdpa"
            and block_mask is not None
            and past_key_value is None
            and _HAS_FLEX_ATTENTION
            and _flex_attention is not None
            and query.is_cuda
            and (not self.training or self.attn_drop.p == 0.0)
            and self.head_dim >= 16
            and (self.head_dim & (self.head_dim - 1)) == 0
        )
        if use_flex:
            if torch.compiler.is_compiling():
                x = _flex_attention(query, key, value, block_mask=block_mask)
            else:
                x = _get_compiled_flex_attention()(query, key, value, block_mask=block_mask)
        elif self.attention_backend == "sdpa":
            sdpa_mask = (~attn_mask).unsqueeze(0).unsqueeze(0) if attn_mask is not None else None
            x = F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=sdpa_mask,
                dropout_p=self.attn_drop.p if self.training else 0.0,
                is_causal=False,
            )
        else:
            attn = (query * self.scale) @ key.transpose(-2, -1)
            if attn_mask is not None:
                attn = attn.masked_fill(attn_mask.unsqueeze(0).unsqueeze(0), torch.finfo(attn.dtype).min)
            attn = self.attn_drop(attn.softmax(dim=-1))
            x = attn @ value
        x = x.transpose(1, 2).reshape(batch_size, tokens, channels)
        out = self.proj_drop(self.proj(x))
        if use_cache:
            return out, next_kv
        return out


class TemporalCausalTransformerLayer(nn.Module):
    def __init__(
        self,
        *,
        hidden_dim: int,
        num_heads: int,
        mlp_ratio: float,
        dropout: float,
        temporal_position_encoding: str,
        attention_backend: str,
    ) -> None:
        super().__init__()
        if mlp_ratio <= 0.0:
            raise ValueError("mlp_ratio must be > 0")
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.attn = TemporalCausalSelfAttention(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            temporal_position_encoding=temporal_position_encoding,
            attention_backend=attention_backend,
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

    def forward(
        self,
        x: Tensor,
        *,
        frame_positions: Tensor | None,
        attn_mask: Tensor | None,
        block_mask: Any | None = None,
        rope_cos_sin: tuple[Tensor, Tensor] | None = None,
        past_key_value: tuple[Tensor, Tensor] | None = None,
        max_cache_tokens: int = 0,
        use_cache: bool = False,
    ) -> Tensor | tuple[Tensor, tuple[Tensor, Tensor] | None]:
        attn_res = self.attn(
            self.norm1(x),
            frame_positions=frame_positions,
            attn_mask=attn_mask,
            block_mask=block_mask,
            rope_cos_sin=rope_cos_sin,
            past_key_value=past_key_value,
            max_cache_tokens=max_cache_tokens,
            use_cache=use_cache,
        )
        if use_cache:
            attn_out, next_kv = attn_res
            x = x + attn_out
            return x + self.mlp(self.norm2(x)), next_kv
        x = x + attn_res
        return x + self.mlp(self.norm2(x))


class TemporalCausalTransformer(nn.Module):
    def __init__(
        self,
        *,
        hidden_dim: int,
        depth: int,
        num_heads: int,
        mlp_ratio: float,
        dropout: float,
        window_size: int,
        temporal_position_encoding: str,
        max_temporal_positions: int,
        attention_backend: str,
    ) -> None:
        super().__init__()
        if depth <= 0:
            raise ValueError("depth must be > 0")
        if window_size <= 0:
            raise ValueError("window_size must be > 0")
        if max_temporal_positions <= 0:
            raise ValueError("max_temporal_positions must be > 0")
        self.hidden_dim = hidden_dim
        self.window_size = int(window_size)
        self.context_frames = _temporal_context_frames(depth=depth, window_size=window_size)
        self.temporal_position_encoding = _validate_temporal_position_encoding(temporal_position_encoding)
        self.attention_backend = _validate_attention_backend(attention_backend)
        self.max_temporal_positions = int(max_temporal_positions)
        self.temporal_pos = (
            nn.Parameter(torch.zeros(1, hidden_dim, self.max_temporal_positions, 1, 1))
            if (self.temporal_position_encoding == "learned" and self.window_size > 1)
            else None
        )
        self.layers = nn.ModuleList(
            [
                TemporalCausalTransformerLayer(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    temporal_position_encoding=self.temporal_position_encoding,
                    attention_backend=self.attention_backend,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(hidden_dim)
        if self.temporal_pos is not None:
            nn.init.trunc_normal_(self.temporal_pos, std=0.02)

    def _add_learned_temporal_position(self, x: Tensor, *, start_frame: int) -> Tensor:
        if self.temporal_pos is None:
            return x
        frames = x.shape[2]
        end_frame = start_frame + frames
        if start_frame < 0 or end_frame > self.max_temporal_positions:
            raise ValueError(
                f"learned temporal position table has length {self.max_temporal_positions}, "
                f"but positions {start_frame}..{end_frame - 1} were requested"
            )
        temporal_pos = self.temporal_pos[:, :, start_frame:end_frame]
        return x + temporal_pos.to(device=x.device, dtype=x.dtype)

    def init_stream_state(self) -> dict[str, object]:
        return {"kv": [None] * len(self.layers), "next_frame": 0}

    def _forward_frame_local(self, x: Tensor) -> Tensor:
        """Pure 2D per-frame spatial attention fast path when window_size == 1."""
        batch_size, channels, frames, height, width = x.shape
        tokens = x.permute(0, 2, 3, 4, 1).reshape(batch_size * frames, height * width, channels)
        for layer in self.layers:
            tokens = layer(
                tokens,
                frame_positions=None,
                attn_mask=None,
                block_mask=None,
                rope_cos_sin=None,
            )
        tokens = self.norm(tokens)
        return tokens.reshape(batch_size, frames, height, width, channels).permute(0, 4, 1, 2, 3)

    def forward(self, x: Tensor, *, start_frame: int = 0) -> Tensor:
        batch_size, channels, frames, height, width = x.shape
        if frames <= 0:
            return x
        if self.window_size == 1:
            return self._forward_frame_local(x)
        frame_positions = torch.arange(start_frame, start_frame + frames, device=x.device)
        x = self._add_learned_temporal_position(x, start_frame=start_frame)
        token_frame_positions = frame_positions.repeat_interleave(height * width)
        head_dim = self.layers[0].attn.head_dim
        rope_cos_sin = (
            _compute_temporal_rope_cos_sin(
                head_dim=head_dim,
                frame_positions=token_frame_positions,
                device=x.device,
                dtype=x.dtype,
            )
            if self.temporal_position_encoding == "rope"
            else None
        )
        can_use_flex = (
            self.attention_backend == "sdpa"
            and x.is_cuda
            and _HAS_FLEX_ATTENTION
            and (not self.training or self.layers[0].attn.attn_drop.p == 0.0)
            and head_dim >= 16
            and (head_dim & (head_dim - 1)) == 0
        )
        block_mask = (
            _get_sliding_window_block_mask(
                frames=frames,
                tokens_per_frame=height * width,
                window_size=self.window_size,
                device=x.device,
            )
            if can_use_flex
            else None
        )
        attn_mask = (
            None
            if block_mask is not None
            else _make_temporal_causal_window_mask_from_positions(
                query_frame_positions=token_frame_positions,
                key_frame_positions=token_frame_positions,
                window_size=self.window_size,
            )
        )
        tokens = x.permute(0, 2, 3, 4, 1).reshape(batch_size, frames * height * width, channels)
        for layer in self.layers:
            tokens = layer(
                tokens,
                frame_positions=token_frame_positions,
                attn_mask=attn_mask,
                block_mask=block_mask,
                rope_cos_sin=rope_cos_sin,
            )
        tokens = self.norm(tokens)
        return tokens.reshape(batch_size, frames, height, width, channels).permute(0, 4, 1, 2, 3)

    def forward_stream(
        self,
        x_new: Tensor,
        state: dict[str, object] | None = None,
    ) -> tuple[Tensor, dict[str, object]]:
        """Exact per-layer sliding-window KV-cached streaming forward pass."""
        state = self.init_stream_state() if state is None else state
        batch_size, channels, new_frames, height, width = x_new.shape
        next_frame = int(state.get("next_frame", 0))
        if new_frames <= 0:
            return x_new, state
        if self.window_size == 1:
            out = self._forward_frame_local(x_new)
            return out, {"kv": [None] * len(self.layers), "next_frame": next_frame + new_frames}

        kv_list = state.get("kv")
        if not isinstance(kv_list, list) or len(kv_list) != len(self.layers):
            kv_list = [None] * len(self.layers)

        tokens_per_frame = height * width
        max_cache_tokens = max(self.window_size - 1, 0) * tokens_per_frame

        x_new = self._add_learned_temporal_position(x_new, start_frame=next_frame)
        query_frames = torch.arange(next_frame, next_frame + new_frames, device=x_new.device)
        query_positions = query_frames.repeat_interleave(tokens_per_frame)
        rope_cos_sin = (
            _compute_temporal_rope_cos_sin(
                head_dim=self.layers[0].attn.head_dim,
                frame_positions=query_positions,
                device=x_new.device,
                dtype=x_new.dtype,
            )
            if self.temporal_position_encoding == "rope"
            else None
        )

        # When streaming 1 new frame, every cached KV token is already within
        # [next_frame - (window_size - 1), next_frame], so zero mask is needed!
        attn_mask: Tensor | None = None
        if new_frames > 1:
            first_kv = kv_list[0]
            past_tokens = int(first_kv[0].shape[2]) if first_kv is not None else 0
            past_frames = past_tokens // tokens_per_frame
            key_frames = torch.arange(next_frame - past_frames, next_frame + new_frames, device=x_new.device)
            key_positions = key_frames.repeat_interleave(tokens_per_frame)
            attn_mask = _make_temporal_causal_window_mask_from_positions(
                query_frame_positions=query_positions,
                key_frame_positions=key_positions,
                window_size=self.window_size,
            )

        tokens = x_new.permute(0, 2, 3, 4, 1).reshape(batch_size, new_frames * tokens_per_frame, channels)
        next_kv_list: list[tuple[Tensor, Tensor] | None] = []
        for idx, layer in enumerate(self.layers):
            tokens, next_kv = layer(
                tokens,
                frame_positions=query_positions,
                attn_mask=attn_mask,
                rope_cos_sin=rope_cos_sin,
                past_key_value=kv_list[idx],
                max_cache_tokens=max_cache_tokens,
                use_cache=True,
            )
            next_kv_list.append(next_kv)
        tokens = self.norm(tokens)
        out = tokens.reshape(batch_size, new_frames, height, width, channels).permute(0, 4, 1, 2, 3)
        return out, {"kv": next_kv_list, "next_frame": next_frame + new_frames}


class LocalResidualBlock3D(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.conv2(F.gelu(self.conv1(F.gelu(x))))


class StreamingCausalOverlappingPatchDecoder(nn.Module):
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
        attention_window: int,
        temporal_position_encoding: str,
        max_temporal_positions: int,
        attention_backend: str,
    ) -> None:
        super().__init__()
        self.num_colors = num_colors
        self.latent_grid_size = normalize_latent_grid_size(latent_grid_size)
        self.feature_grid_size = _patch_grid_size(
            VIDEO_VAE_FRAME_HEIGHT,
            patch_size=_OVERLAP_DECODER_STRIDE,
        )
        if self.feature_grid_size % self.latent_grid_size != 0:
            raise ValueError(
                f"feature_grid_size={self.feature_grid_size} must be divisible by "
                f"latent_grid_size={self.latent_grid_size}"
            )
        expand_factor = self.feature_grid_size // self.latent_grid_size
        self.expand_factor = expand_factor
        self.context_frames = _temporal_context_frames(depth=depth, window_size=attention_window)
        self.in_proj = nn.Conv3d(latent_channels, hidden_dim, kernel_size=1)
        self.mixer = TemporalCausalTransformer(
            hidden_dim=hidden_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            window_size=attention_window,
            temporal_position_encoding=temporal_position_encoding,
            max_temporal_positions=max_temporal_positions,
            attention_backend=attention_backend,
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
            kernel_size=(1, _OVERLAP_DECODER_PATCH_SIZE, _OVERLAP_DECODER_PATCH_SIZE),
            stride=(1, _OVERLAP_DECODER_STRIDE, _OVERLAP_DECODER_STRIDE),
            padding=(0, 2, 2),
        )
        self.latent_spatial_pos = nn.Parameter(torch.zeros(1, hidden_dim, 1, self.latent_grid_size, self.latent_grid_size))
        self.feature_spatial_pos = nn.Parameter(torch.zeros(1, hidden_dim, 1, self.feature_grid_size, self.feature_grid_size))
        nn.init.trunc_normal_(self.latent_spatial_pos, std=0.02)
        nn.init.trunc_normal_(self.feature_spatial_pos, std=0.02)

    def _add_spatial_position(self, x: Tensor, spatial_pos: Tensor) -> Tensor:
        _, _, _, height, width = x.shape
        if (height, width) != (spatial_pos.shape[3], spatial_pos.shape[4]):
            spatial_pos = F.interpolate(
                spatial_pos.squeeze(2),
                size=(height, width),
                mode="bicubic",
                align_corners=False,
            ).unsqueeze(2)
        return x + spatial_pos.to(device=x.device, dtype=x.dtype)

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

    def _decode_features(self, x: Tensor) -> Tensor:
        x = self._expand_to_feature_grid(x)
        x = self._add_spatial_position(x, self.feature_spatial_pos)
        x = self.feature_blocks(x)
        x = self.temporal_upsample(x)
        return self.overlap_unpatchify(x)

    def _prepare_latents(self, latents: Tensor) -> Tensor:
        x = self.in_proj(latents)
        return self._add_spatial_position(x, self.latent_spatial_pos)

    def forward(self, latents: Tensor) -> Tensor:
        x = self._prepare_latents(latents)
        x = self.mixer(x, start_frame=0)
        return self._decode_features(x)

    def init_stream_state(self) -> dict[str, object]:
        return self.mixer.init_stream_state()

    def forward_stream(
        self,
        latents: Tensor,
        state: dict[str, object] | None = None,
    ) -> tuple[Tensor, dict[str, object]]:
        state = self.init_stream_state() if state is None else state
        if latents.shape[2] == 0:
            empty = latents.new_empty((latents.shape[0], self.num_colors, 0, VIDEO_VAE_FRAME_HEIGHT, VIDEO_VAE_FRAME_WIDTH))
            return empty, state
        x_new = self._prepare_latents(latents)
        mixed_new, next_state = self.mixer.forward_stream(x_new, state)
        logits = self._decode_features(mixed_new)
        return logits, next_state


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
        encoder_attention_window: int = 16,
        decoder_attention_window: int | None = None,
        temporal_position_encoding: str = "learned",
        max_temporal_positions: int = 512,
        attention_backend: str = "sdpa",
        latent_bound: str = "none",
        latent_bound_scale: float = 4.0,
        latent_min_logvar: float = -30.0,
        latent_max_logvar: float = 10.0,
    ) -> None:
        super().__init__()
        if temporal_downsample not in (0, 1):
            raise ValueError("temporal_downsample must be 0 or 1")
        if not (0.0 <= dropout < 1.0):
            raise ValueError("dropout must be in [0, 1)")
        if encoder_attention_window <= 0:
            raise ValueError("encoder_attention_window must be > 0")
        decoder_attention_window = int(decoder_attention_window or encoder_attention_window)
        if decoder_attention_window <= 0:
            raise ValueError("decoder_attention_window must be > 0")
        if max_temporal_positions <= 0:
            raise ValueError("max_temporal_positions must be > 0")
        latent_bound = _validate_latent_bound(latent_bound)
        if latent_bound_scale <= 0.0:
            raise ValueError("latent_bound_scale must be > 0")
        if latent_min_logvar > latent_max_logvar:
            raise ValueError("latent_min_logvar must be <= latent_max_logvar")
        self.num_colors = num_colors
        self.latent_channels = latent_channels
        self.temporal_downsample = temporal_downsample
        self.latent_grid_size = normalize_latent_grid_size(latent_grid_size)
        self.architecture = "overlap-causal-stream"
        self.temporal_position_encoding = _validate_temporal_position_encoding(temporal_position_encoding)
        self.attention_backend = _validate_attention_backend(attention_backend)
        self.latent_bound = latent_bound
        self.latent_bound_scale = float(latent_bound_scale)
        self.latent_min_logvar = float(latent_min_logvar)
        self.latent_max_logvar = float(latent_max_logvar)
        self.patch_size = _HIERARCHICAL_PATCH_SIZE
        self.decoder_patch_size = _OVERLAP_DECODER_PATCH_SIZE
        self.latent_height = _downsampled_spatial_size(
            VIDEO_VAE_FRAME_HEIGHT,
            latent_grid_size=self.latent_grid_size,
        )
        self.latent_width = _downsampled_spatial_size(
            VIDEO_VAE_FRAME_WIDTH,
            latent_grid_size=self.latent_grid_size,
        )
        self.hidden_dim = int(hidden_dim or base_channels * 8)
        self.depth = int(depth)
        self.max_temporal_positions = int(max_temporal_positions)
        self.encoder_attention_window = int(encoder_attention_window)
        self.decoder_attention_window = int(decoder_attention_window)
        self.encoder_context_frames = _temporal_context_frames(
            depth=self.depth,
            window_size=self.encoder_attention_window,
        )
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
        self.encoder = TemporalCausalTransformer(
            hidden_dim=self.hidden_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            window_size=self.encoder_attention_window,
            temporal_position_encoding=self.temporal_position_encoding,
            max_temporal_positions=self.max_temporal_positions,
            attention_backend=self.attention_backend,
        )
        self.encoder_out = nn.Conv3d(self.hidden_dim, latent_channels * 2, kernel_size=1)

        self.predictive_latent_pad = nn.Parameter(torch.zeros(1, latent_channels, 1, 1, 1))
        self.decoder = StreamingCausalOverlappingPatchDecoder(
            latent_channels=latent_channels,
            hidden_dim=self.hidden_dim,
            num_colors=num_colors,
            temporal_patch=temporal_patch,
            latent_grid_size=self.latent_grid_size,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            attention_window=self.decoder_attention_window,
            temporal_position_encoding=self.temporal_position_encoding,
            max_temporal_positions=self.max_temporal_positions,
            attention_backend=self.attention_backend,
        )

        self.spatial_pos = nn.Parameter(torch.zeros(1, self.hidden_dim, 1, self.latent_height, self.latent_width))
        nn.init.trunc_normal_(self.spatial_pos, std=0.02)

    @property
    def is_frame_local(self) -> bool:
        return (
            self.temporal_downsample == 0
            and self.encoder_attention_window == 1
            and self.decoder_attention_window == 1
        )

    def _project_posterior(self, encoded: Tensor) -> tuple[Tensor, Tensor]:
        mean, logvar = self.encoder_out(encoded).chunk(2, dim=1)
        if self.latent_bound == "tanh":
            scale = self.latent_bound_scale
            mean = scale * torch.tanh(mean / scale)
        elif self.latent_bound == "rmsnorm":
            rms = mean.float().pow(2).mean(dim=1, keepdim=True).add(1e-6).sqrt().to(dtype=mean.dtype)
            mean = (mean / rms) * self.latent_bound_scale
        logvar = torch.clamp(logvar, min=self.latent_min_logvar, max=self.latent_max_logvar)
        return mean, logvar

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
        state_dict.pop(f"{prefix}temporal_pos", None)
        if self.temporal_position_encoding == "rope" or self.encoder_attention_window == 1:
            state_dict.pop(f"{prefix}encoder.temporal_pos", None)
        if self.temporal_position_encoding == "rope" or self.decoder_attention_window == 1:
            state_dict.pop(f"{prefix}decoder.mixer.temporal_pos", None)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def _add_spatial_position(self, x: Tensor) -> Tensor:
        _, _, _, height, width = x.shape
        if (height, width) == (self.latent_height, self.latent_width):
            spatial_pos = self.spatial_pos
        else:
            spatial_pos = F.interpolate(
                self.spatial_pos.squeeze(2),
                size=(height, width),
                mode="bicubic",
                align_corners=False,
            ).unsqueeze(2)
        return x + spatial_pos.to(device=x.device, dtype=x.dtype)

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
        x = self._add_spatial_position(x)
        x = self.patch_mixer(x)
        x = self.patch_merge(x)
        if (x.shape[3], x.shape[4]) != (self.latent_height, self.latent_width):
            raise ValueError(
                f"Patch merge produced spatial grid {(x.shape[3], x.shape[4])}, "
                f"expected {(self.latent_height, self.latent_width)}"
            )
        x = self._add_spatial_position(x)
        x = self.encoder(x, start_frame=0)
        return self._project_posterior(x)

    def init_encode_stream_state(self) -> dict[str, object]:
        return {"mixer_state": self.encoder.init_stream_state(), "pending_video": None}

    def encode_stream(
        self,
        video: Tensor,
        state: dict[str, object] | None = None,
        *,
        final: bool = False,
    ) -> tuple[Tensor, Tensor, dict[str, object]]:
        """Stream encoder chunks with bounded temporal state when supported."""
        state = self.init_encode_stream_state() if state is None else state
        return self._encode_stream_online(video, state, final=final)

    def _encode_stream_online(
        self,
        video: Tensor,
        state: dict[str, object],
        *,
        final: bool,
    ) -> tuple[Tensor, Tensor, dict[str, object]]:
        if video.ndim != 5:
            raise ValueError(f"Expected (B, C, T, H, W), got {tuple(video.shape)}")
        if video.shape[1] != self.num_colors:
            raise ValueError(f"Expected {self.num_colors} channels, got {video.shape[1]}.")
        assert video.shape[-2:] == (VIDEO_VAE_FRAME_HEIGHT, VIDEO_VAE_FRAME_WIDTH), (
            f"Expected video frames {(VIDEO_VAE_FRAME_HEIGHT, VIDEO_VAE_FRAME_WIDTH)}, "
            f"got {tuple(video.shape[-2:])}"
        )

        pending_video = state.get("pending_video")
        if pending_video is not None:
            if not isinstance(pending_video, Tensor):
                raise TypeError("encoder stream state pending_video must be a tensor or None")
            video = torch.cat((pending_video.to(device=video.device, dtype=video.dtype), video), dim=2)
        mixer_state = state.get("mixer_state")
        if not isinstance(mixer_state, dict):
            mixer_state = self.encoder.init_stream_state()

        if self.temporal_downsample == 1:
            if video.shape[2] % 2 != 0:
                if final:
                    video = torch.cat((video, video[:, :, -1:]), dim=2)
                    pending_video = None
                else:
                    pending_video = video[:, :, -1:].detach()
                    video = video[:, :, :-1]
            else:
                pending_video = None
        else:
            pending_video = None

        if video.shape[2] == 0:
            empty = video.new_empty((video.shape[0], self.latent_channels, 0, self.latent_height, self.latent_width))
            next_state = {
                "mixer_state": mixer_state,
                "pending_video": pending_video,
            }
            return empty, empty, next_state

        x_new = self.patch_embed(video)
        if (x_new.shape[3], x_new.shape[4]) != (self.patch_height, self.patch_width):
            raise ValueError(
                f"Patch embedding produced spatial grid {(x_new.shape[3], x_new.shape[4])}, "
                f"expected {(self.patch_height, self.patch_width)}"
            )
        x_new = self._add_spatial_position(x_new)
        x_new = self.patch_mixer(x_new)
        x_new = self.patch_merge(x_new)
        if (x_new.shape[3], x_new.shape[4]) != (self.latent_height, self.latent_width):
            raise ValueError(
                f"Patch merge produced spatial grid {(x_new.shape[3], x_new.shape[4])}, "
                f"expected {(self.latent_height, self.latent_width)}"
            )
        x_new = self._add_spatial_position(x_new)

        encoded_new, next_mixer_state = self.encoder.forward_stream(x_new, mixer_state)
        mean, logvar = self._project_posterior(encoded_new)

        next_state = {
            "mixer_state": next_mixer_state,
            "pending_video": pending_video,
        }
        return mean, logvar, next_state

    def reparameterize(self, mean: Tensor, logvar: Tensor, sample_posterior: bool = True) -> Tensor:
        if not sample_posterior:
            return mean
        std = torch.exp(0.5 * logvar)
        return mean + std * torch.randn_like(std)

    def _latent_time_length(self, frames: int) -> int:
        return _latent_time_length_for_frames(frames, temporal_downsample=self.temporal_downsample)

    def _frames_for_latent_time(self, latent_frames: int, *, max_frames: int) -> int:
        if latent_frames <= 0:
            raise ValueError("latent_frames must be > 0")
        if self.temporal_downsample == 1:
            return min(max_frames, latent_frames * 2)
        return min(max_frames, latent_frames)

    def init_decode_stream_state(self) -> dict[str, object]:
        return self.decoder.init_stream_state()

    def decode(self, latents: Tensor, *, output_shape: tuple[int, int, int] | None = None) -> Tensor:
        x = self.decoder(latents)
        if output_shape is not None:
            output_frames, output_height, output_width = output_shape
            if x.shape[2] < output_frames or x.shape[3] < output_height or x.shape[4] < output_width:
                raise ValueError(
                    f"Decoded tensor shape {tuple(x.shape)} is smaller than requested output shape {output_shape}"
                )
            x = x[:, :, :output_frames, :output_height, :output_width]
        return x

    def decode_stream(
        self,
        latents: Tensor,
        state: dict[str, object] | None = None,
        *,
        output_shape: tuple[int, int, int] | None = None,
        final: bool = False,
    ) -> tuple[Tensor, dict[str, object]]:
        logits, next_state = self.decoder.forward_stream(
            latents,
            self.decoder.init_stream_state() if state is None else state,
        )
        if output_shape is not None:
            output_frames, output_height, output_width = output_shape
            if logits.shape[2] < output_frames or logits.shape[3] < output_height or logits.shape[4] < output_width:
                raise ValueError(
                    f"Decoded tensor shape {tuple(logits.shape)} is smaller than requested output shape {output_shape}"
                )
            logits = logits[:, :, :output_frames, :output_height, :output_width]
        return logits, next_state

    def forward_predictive(
        self,
        video: Tensor,
        *,
        max_drop_ratio: float = 0.3,
        sample_posterior: bool = True,
        decoder_latent_noise_std: float | Tensor = 0.0,
        decoder_latent_noise_prob: float = 1.0,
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
        if isinstance(decoder_latent_noise_std, Tensor) or decoder_latent_noise_std > 0.0:
            decoder_latents = add_decoder_latent_noise(
                decoder_latents,
                noise_std=decoder_latent_noise_std,
                noise_prob=decoder_latent_noise_prob,
            )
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
        decoder_latent_noise_std: float | Tensor = 0.0,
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
            raise ValueError(f"Expected {self.num_colors} channels, got {video.shape[1]}.")
        output_shape = (video.shape[2], video.shape[3], video.shape[4])
        mean, logvar = self.encode(video)
        latents = self.reparameterize(mean, logvar, sample_posterior=sample_posterior)
        decoder_latents = (
            add_decoder_latent_noise(
                latents,
                noise_std=decoder_latent_noise_std,
                noise_prob=decoder_latent_noise_prob,
            )
            if (isinstance(decoder_latent_noise_std, Tensor) or decoder_latent_noise_std > 0.0)
            else latents
        )
        logits = self.decode(decoder_latents, output_shape=output_shape)
        return VideoVAEOutput(
            logits=logits,
            posterior_mean=mean,
            posterior_logvar=logvar,
            latents=latents,
        )
