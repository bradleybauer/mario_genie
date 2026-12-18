from __future__ import annotations

import torch
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.attention import FeedForward
from diffusers.models.normalization import RMSNorm
from diffusers.models.attention_processor import Attention
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from diffusers.models.modeling_utils import ModelMixin
from einops import rearrange
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint


DIFFUSERS_TIMESTEP_SCALE = 1000.0
POSITION_ENCODINGS = ("learned", "temporal_rope")
SPATIAL_POSITION_ENCODINGS = ("learned", "rope")
TEMPORAL_ROPE_THETA = 10000.0
SPATIAL_ROPE_THETA = 32.0


HistoryCrossAttentionCache = tuple[Tensor, ...]


def _is_history_cross_attention_cache(value: object) -> bool:
    return isinstance(value, tuple)


def _validate_position_encoding(value: str, *, name: str = "position_encoding") -> str:
    if value not in POSITION_ENCODINGS:
        choices = ", ".join(POSITION_ENCODINGS)
        raise ValueError(f"{name} must be one of: {choices}")
    return value


def _validate_spatial_position_encoding(value: str) -> str:
    if value not in SPATIAL_POSITION_ENCODINGS:
        choices = ", ".join(SPATIAL_POSITION_ENCODINGS)
        raise ValueError(f"spatial_position_encoding must be one of: {choices}")
    return value


def _apply_temporal_rope(x: Tensor, temporal_positions: Tensor) -> Tensor:
    rope_dim = x.shape[-1] - (x.shape[-1] % 2)
    if rope_dim == 0:
        return x
    x_rope = x[..., :rope_dim]
    x_pass = x[..., rope_dim:]
    inv_freq = 1.0 / (
        TEMPORAL_ROPE_THETA
        ** (torch.arange(0, rope_dim, 2, device=x.device, dtype=torch.float32) / rope_dim)
    )
    angles = temporal_positions.to(device=x.device, dtype=torch.float32).unsqueeze(1) * inv_freq.unsqueeze(0)
    cos = angles.cos().repeat_interleave(2, dim=-1).to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)
    sin = angles.sin().repeat_interleave(2, dim=-1).to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)
    x_even = x_rope[..., 0::2]
    x_odd = x_rope[..., 1::2]
    x_rotated = torch.stack((-x_odd, x_even), dim=-1).flatten(-2)
    x_rope = (x_rope * cos) + (x_rotated * sin)
    if x_pass.numel() == 0:
        return x_rope
    return torch.cat((x_rope, x_pass), dim=-1)


def _apply_rope_slice(
    x: Tensor,
    positions: Tensor,
    *,
    start: int,
    rope_dim: int,
    theta: float,
) -> Tensor:
    if rope_dim == 0:
        return x
    x_before = x[..., :start]
    x_rope = x[..., start : start + rope_dim]
    x_after = x[..., start + rope_dim:]
    inv_freq = 1.0 / (
        theta
        ** (torch.arange(0, rope_dim, 2, device=x.device, dtype=torch.float32) / rope_dim)
    )
    angles = positions.to(device=x.device, dtype=torch.float32).unsqueeze(1) * inv_freq.unsqueeze(0)
    cos = angles.cos().repeat_interleave(2, dim=-1).to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)
    sin = angles.sin().repeat_interleave(2, dim=-1).to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)
    x_even = x_rope[..., 0::2]
    x_odd = x_rope[..., 1::2]
    x_rotated = torch.stack((-x_odd, x_even), dim=-1).flatten(-2)
    x_rope = (x_rope * cos) + (x_rotated * sin)
    if x_before.numel() == 0 and x_after.numel() == 0:
        return x_rope
    return torch.cat((x_before, x_rope, x_after), dim=-1)


def _apply_spatiotemporal_rope(
    x: Tensor,
    *,
    temporal_positions: Tensor | None = None,
    spatial_positions: Tensor | None = None,
) -> Tensor:
    if temporal_positions is not None and spatial_positions is None:
        return _apply_temporal_rope(x, temporal_positions)

    axes: list[tuple[Tensor, float]] = []
    if temporal_positions is not None:
        axes.append((temporal_positions, TEMPORAL_ROPE_THETA))
    if spatial_positions is not None:
        axes.extend(
            (
                (spatial_positions[:, 0], SPATIAL_ROPE_THETA),
                (spatial_positions[:, 1], SPATIAL_ROPE_THETA),
            )
        )
    if not axes:
        return x

    rope_dim = (x.shape[-1] // len(axes)) & ~1
    if rope_dim == 0:
        return x

    start = 0
    for positions, theta in axes:
        x = _apply_rope_slice(x, positions, start=start, rope_dim=rope_dim, theta=theta)
        start += rope_dim
    return x


class AdaLayerNorm(nn.Module):
    """LayerNorm with FiLM-style modulation from a conditioning vector."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.mod = nn.Linear(d_model, 2 * d_model)
        nn.init.zeros_(self.mod.weight)
        nn.init.zeros_(self.mod.bias)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        if cond.ndim != 2:
            raise ValueError(f"Expected cond with shape (B, D), got {tuple(cond.shape)}")
        shift_scale = self.mod(cond).unsqueeze(1)
        shift, scale = shift_scale.chunk(2, dim=-1)
        return self.norm(x) * (1.0 + scale) + shift


class DiffusersEncoderBlock(nn.Module):
    """History encoder block built from Diffusers attention/MLP layers."""

    def __init__(
        self,
        *,
        d_model: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        position_encoding: str = "learned",
        spatial_position_encoding: str = "learned",
        action_position_encoding: str | None = None,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")

        head_dim = d_model // num_heads
        hidden_dim = int(d_model * mlp_ratio)
        self.position_encoding = _validate_position_encoding(position_encoding)
        self.spatial_position_encoding = _validate_spatial_position_encoding(spatial_position_encoding)
        if action_position_encoding is None:
            action_position_encoding = self.position_encoding
        self.action_position_encoding = _validate_position_encoding(
            action_position_encoding,
            name="action_position_encoding",
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = (
            Attention(
                query_dim=d_model,
                heads=num_heads,
                dim_head=head_dim,
                dropout=dropout,
                bias=True,
                out_bias=True,
                qk_norm="rms_norm",
            )
            if self.position_encoding == "learned" and self.spatial_position_encoding == "learned"
            else CachedHistoryCrossAttention(
                d_model=d_model,
                num_heads=num_heads,
                dropout=dropout,
                position_encoding=self.position_encoding,
                spatial_position_encoding=self.spatial_position_encoding,
            )
        )

        self.norm2 = nn.LayerNorm(d_model)
        self.action_cross_attn = (
            Attention(
                query_dim=d_model,
                cross_attention_dim=d_model,
                heads=num_heads,
                dim_head=head_dim,
                dropout=dropout,
                bias=True,
                out_bias=True,
                qk_norm="rms_norm",
            )
            if self.action_position_encoding == "learned"
            else CachedHistoryCrossAttention(
                d_model=d_model,
                num_heads=num_heads,
                dropout=dropout,
                position_encoding=self.action_position_encoding,
                qk_norm=True,
            )
        )

        self.norm3 = nn.LayerNorm(d_model)
        self.mlp = FeedForward(d_model, inner_dim=hidden_dim, dropout=dropout)

    def forward(
        self,
        tokens: Tensor,
        *,
        action_tokens: Tensor,
        token_temporal_positions: Tensor,
        token_spatial_positions: Tensor | None,
        action_temporal_positions: Tensor,
    ) -> Tensor:
        h = self.norm1(tokens)
        if self.position_encoding == "learned" and self.spatial_position_encoding == "learned":
            tokens = tokens + self.self_attn(h)
        else:
            tokens = tokens + self.self_attn(
                h,
                encoder_hidden_states=h,
                query_temporal_positions=token_temporal_positions,
                key_temporal_positions=token_temporal_positions,
                query_spatial_positions=token_spatial_positions,
                key_spatial_positions=token_spatial_positions,
            )

        q = self.norm2(tokens)
        if self.action_position_encoding == "learned":
            action_update = self.action_cross_attn(
                q,
                encoder_hidden_states=action_tokens,
            )
        else:
            action_update = self.action_cross_attn(
                q,
                encoder_hidden_states=action_tokens,
                query_temporal_positions=token_temporal_positions,
                key_temporal_positions=action_temporal_positions,
            )
        tokens = tokens + action_update

        tokens = tokens + self.mlp(self.norm3(tokens))
        return tokens


class CachedHistoryCrossAttention(nn.Module):
    """Diffusers-compatible cross-attention with reusable projected history K/V."""

    def __init__(
        self,
        *,
        d_model: int,
        num_heads: int,
        dropout: float = 0.0,
        position_encoding: str = "learned",
        spatial_position_encoding: str = "learned",
        qk_norm: bool = True,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.heads = num_heads
        self.head_dim = d_model // num_heads
        self.inner_dim = d_model
        self.dropout = float(dropout)
        self.position_encoding = _validate_position_encoding(position_encoding)
        self.spatial_position_encoding = _validate_spatial_position_encoding(spatial_position_encoding)
        rope_axes = (1 if self.position_encoding == "temporal_rope" else 0) + (
            2 if self.spatial_position_encoding == "rope" else 0
        )
        if rope_axes > 0 and self.head_dim < 2 * rope_axes:
            raise ValueError(
                f"head_dim ({self.head_dim}) must be at least {2 * rope_axes} "
                "for the selected RoPE axes"
            )

        self.norm_q = RMSNorm(self.head_dim, eps=1e-5) if qk_norm else nn.Identity()
        self.norm_k = RMSNorm(self.head_dim, eps=1e-5) if qk_norm else nn.Identity()
        self.to_q = nn.Linear(d_model, d_model, bias=True)
        self.to_k = nn.Linear(d_model, d_model, bias=True)
        self.to_v = nn.Linear(d_model, d_model, bias=True)
        self.q_spatial_abs = (
            nn.Linear(2, d_model, bias=False) if self.spatial_position_encoding == "rope" else None
        )
        self.k_spatial_abs = (
            nn.Linear(2, d_model, bias=False) if self.spatial_position_encoding == "rope" else None
        )
        if self.q_spatial_abs is not None:
            nn.init.zeros_(self.q_spatial_abs.weight)
        if self.k_spatial_abs is not None:
            nn.init.zeros_(self.k_spatial_abs.weight)
        self.to_out = nn.ModuleList([nn.Linear(d_model, d_model, bias=True), nn.Dropout(dropout)])

    def _split_heads(self, x: Tensor) -> Tensor:
        batch, tokens, _ = x.shape
        return x.reshape(batch, tokens, self.heads, self.head_dim).transpose(1, 2)

    @staticmethod
    def _normalize_spatial_positions(spatial_positions: Tensor) -> Tensor:
        positions = spatial_positions.to(dtype=torch.float32)
        max_position = positions.amax(dim=0, keepdim=True)
        normalized = torch.where(
            max_position > 0,
            (2.0 * positions / max_position.clamp_min(1.0)) - 1.0,
            torch.zeros_like(positions),
        )
        return normalized

    def _add_spatial_abs(
        self,
        x: Tensor,
        *,
        spatial_positions: Tensor | None,
        projection: nn.Linear | None,
    ) -> Tensor:
        if projection is None:
            return x
        if spatial_positions is None:
            raise ValueError("spatial_positions are required for learned absolute spatial Q/K embeddings")
        coords = self._normalize_spatial_positions(spatial_positions).to(device=x.device)
        embedding = projection(coords).unsqueeze(0).to(dtype=x.dtype)
        return x + self._split_heads(embedding)

    def prepare_kv(
        self,
        encoder_hidden_states: Tensor,
        *,
        key_temporal_positions: Tensor | None = None,
        key_spatial_positions: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        key = self._split_heads(self.to_k(encoder_hidden_states))
        key = self._add_spatial_abs(
            key,
            spatial_positions=key_spatial_positions,
            projection=self.k_spatial_abs,
        )
        key = self.norm_k(key)
        key = self._apply_positions(
            key,
            temporal_positions=key_temporal_positions,
            spatial_positions=key_spatial_positions,
            position_name="key",
        )
        value = self._split_heads(self.to_v(encoder_hidden_states))
        return key, value

    def _apply_positions(
        self,
        x: Tensor,
        *,
        temporal_positions: Tensor | None,
        spatial_positions: Tensor | None,
        position_name: str,
    ) -> Tensor:
        use_temporal = self.position_encoding == "temporal_rope"
        use_spatial = self.spatial_position_encoding == "rope"
        if not use_temporal and not use_spatial:
            return x
        if use_temporal and temporal_positions is None:
            raise ValueError(f"{position_name}_temporal_positions are required for temporal_rope attention")
        if use_spatial and spatial_positions is None:
            raise ValueError(f"{position_name}_spatial_positions are required for spatial RoPE attention")
        return _apply_spatiotemporal_rope(
            x,
            temporal_positions=temporal_positions if use_temporal else None,
            spatial_positions=spatial_positions if use_spatial else None,
        )

    def forward(
        self,
        hidden_states: Tensor,
        *,
        encoder_hidden_states: Tensor | tuple[Tensor, Tensor],
        query_temporal_positions: Tensor | None = None,
        key_temporal_positions: Tensor | None = None,
        query_spatial_positions: Tensor | None = None,
        key_spatial_positions: Tensor | None = None,
    ) -> Tensor:
        query = self._split_heads(self.to_q(hidden_states))
        query = self._add_spatial_abs(
            query,
            spatial_positions=query_spatial_positions,
            projection=self.q_spatial_abs,
        )
        query = self.norm_q(query)
        query = self._apply_positions(
            query,
            temporal_positions=query_temporal_positions,
            spatial_positions=query_spatial_positions,
            position_name="query",
        )
        if isinstance(encoder_hidden_states, tuple):
            key, value = encoder_hidden_states
        else:
            key, value = self.prepare_kv(
                encoder_hidden_states,
                key_temporal_positions=key_temporal_positions,
                key_spatial_positions=key_spatial_positions,
            )
        hidden_states = F.scaled_dot_product_attention(
            query,
            key,
            value,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        batch = hidden_states.shape[0]
        hidden_states = hidden_states.transpose(1, 2).reshape(batch, -1, self.inner_dim)
        hidden_states = self.to_out[0](hidden_states)
        hidden_states = self.to_out[1](hidden_states)
        return hidden_states


class DiffusersDecoderBlock(nn.Module):
    """Future decoder block built from Diffusers attention/MLP layers."""

    def __init__(
        self,
        *,
        d_model: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        position_encoding: str = "learned",
        spatial_position_encoding: str = "learned",
        action_position_encoding: str | None = None,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")

        head_dim = d_model // num_heads
        hidden_dim = int(d_model * mlp_ratio)
        self.position_encoding = _validate_position_encoding(position_encoding)
        self.spatial_position_encoding = _validate_spatial_position_encoding(spatial_position_encoding)
        if action_position_encoding is None:
            action_position_encoding = self.position_encoding
        self.action_position_encoding = _validate_position_encoding(
            action_position_encoding,
            name="action_position_encoding",
        )

        self.norm1 = AdaLayerNorm(d_model)
        self.self_attn = (
            Attention(
                query_dim=d_model,
                heads=num_heads,
                dim_head=head_dim,
                dropout=dropout,
                bias=True,
                out_bias=True,
            )
            if self.spatial_position_encoding == "learned"
            else CachedHistoryCrossAttention(
                d_model=d_model,
                num_heads=num_heads,
                dropout=dropout,
                position_encoding="learned",
                spatial_position_encoding=self.spatial_position_encoding,
                qk_norm=False,
            )
        )

        self.norm2 = nn.LayerNorm(d_model)
        self.history_cross_attn = CachedHistoryCrossAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            position_encoding=self.position_encoding,
            spatial_position_encoding=self.spatial_position_encoding,
        )

        self.norm3 = nn.LayerNorm(d_model)
        self.action_cross_attn = (
            Attention(
                query_dim=d_model,
                cross_attention_dim=d_model,
                heads=num_heads,
                dim_head=head_dim,
                dropout=dropout,
                bias=True,
                out_bias=True,
            )
            if self.action_position_encoding == "learned"
            else CachedHistoryCrossAttention(
                d_model=d_model,
                num_heads=num_heads,
                dropout=dropout,
                position_encoding=self.action_position_encoding,
                qk_norm=False,
            )
        )

        self.norm4 = AdaLayerNorm(d_model)
        self.mlp = FeedForward(d_model, inner_dim=hidden_dim, dropout=dropout)

    def forward(
        self,
        tokens: Tensor,
        *,
        encoded_history: Tensor | tuple[Tensor, Tensor],
        action_tokens: Tensor,
        cond: Tensor,
        query_temporal_positions: Tensor,
        query_spatial_positions: Tensor | None,
        action_temporal_positions: Tensor,
        history_temporal_positions: Tensor | None = None,
        history_spatial_positions: Tensor | None = None,
    ) -> Tensor:
        h = self.norm1(tokens, cond)
        if self.spatial_position_encoding == "learned":
            tokens = tokens + self.self_attn(h)
        else:
            tokens = tokens + self.self_attn(
                h,
                encoder_hidden_states=h,
                query_spatial_positions=query_spatial_positions,
                key_spatial_positions=query_spatial_positions,
            )

        q = self.norm2(tokens)
        tokens = tokens + self.history_cross_attn(
            q,
            encoder_hidden_states=encoded_history,
            query_temporal_positions=query_temporal_positions,
            key_temporal_positions=history_temporal_positions,
            query_spatial_positions=query_spatial_positions,
            key_spatial_positions=history_spatial_positions,
        )

        q = self.norm3(tokens)
        if self.action_position_encoding == "learned":
            action_update = self.action_cross_attn(
                q,
                encoder_hidden_states=action_tokens,
            )
        else:
            action_update = self.action_cross_attn(
                q,
                encoder_hidden_states=action_tokens,
                query_temporal_positions=query_temporal_positions,
                key_temporal_positions=action_temporal_positions,
            )
        tokens = tokens + action_update

        tokens = tokens + self.mlp(self.norm4(tokens, cond))
        return tokens

    def prepare_history_cache(
        self,
        encoded_history: Tensor,
        *,
        history_temporal_positions: Tensor | None = None,
        history_spatial_positions: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        return self.history_cross_attn.prepare_kv(
            encoded_history,
            key_temporal_positions=history_temporal_positions,
            key_spatial_positions=history_spatial_positions,
        )


class VideoLatentDiTDiffusers(ModelMixin, ConfigMixin):
    """Diffusers-native video-latent DiT for flow-matching future prediction."""

    @register_to_config
    def __init__(
        self,
        *,
        latent_channels: int,
        num_actions: int,
        action_frame_count: int,
        action_dim: int = 32,
        action_values: list[int] | None = None,
        d_model: int = 512,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        max_latents: int = 64,
        position_encoding: str = "learned",
        spatial_position_encoding: str = "learned",
        action_position_encoding: str | None = None,
    ) -> None:
        super().__init__()
        if latent_channels <= 0:
            raise ValueError("latent_channels must be positive")
        if num_actions <= 0:
            raise ValueError("num_actions must be positive")
        if action_frame_count <= 0:
            raise ValueError("action_frame_count must be positive")
        if action_dim <= 0:
            raise ValueError("action_dim must be positive")
        if max_latents <= 0:
            raise ValueError("max_latents must be positive")

        self.latent_channels = latent_channels
        self.num_actions = num_actions
        self.action_frame_count = action_frame_count
        self.max_latents = max_latents
        self.d_model = d_model
        self.num_heads = num_heads
        self.position_encoding = _validate_position_encoding(position_encoding)
        self.spatial_position_encoding = _validate_spatial_position_encoding(spatial_position_encoding)
        if action_position_encoding is None:
            action_position_encoding = self.position_encoding
        self.action_position_encoding = _validate_position_encoding(
            action_position_encoding,
            name="action_position_encoding",
        )
        self.register_to_config(action_position_encoding=self.action_position_encoding)

        self.input_proj = nn.Linear(latent_channels, d_model)
        self.output_proj = nn.Linear(d_model, latent_channels)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

        if action_values is None:
            action_values = list(range(num_actions))
        if len(action_values) != num_actions:
            raise ValueError(
                f"action_values must contain exactly num_actions={num_actions} entries, "
                f"got {len(action_values)}"
            )

        action_bit_lut = torch.empty((num_actions, 8), dtype=torch.float32)
        for idx, value in enumerate(action_values):
            packed = int(value) & 0xFF
            for bit in range(8):
                action_bit_lut[idx, bit] = float((packed >> bit) & 1)
        self.register_buffer("action_bit_lut", action_bit_lut, persistent=False)

        self.action_mlp = nn.Sequential(
            nn.Linear(8, action_dim),
            nn.SiLU(),
            nn.Linear(action_dim, action_dim),
            nn.SiLU(),
        )
        self.action_frame_pos = nn.Parameter(torch.zeros(1, 1, action_frame_count, action_dim))
        self.action_to_model = nn.Linear(action_dim * action_frame_count, d_model)

        self.spatial_coord_proj = (
            nn.Linear(2, d_model) if self.spatial_position_encoding == "learned" else None
        )
        self.temporal_pos: nn.Parameter | None = (
            nn.Parameter(torch.zeros(1, max_latents, d_model))
            if (self.position_encoding == "learned" or self.action_position_encoding == "learned")
            else None
        )

        self.time_proj = Timesteps(
            num_channels=d_model,
            flip_sin_to_cos=False,
            downscale_freq_shift=0.0,
            scale=DIFFUSERS_TIMESTEP_SCALE,
        )
        self.time_embedding = TimestepEmbedding(
            in_channels=d_model,
            time_embed_dim=d_model,
            act_fn="silu",
        )

        self.encoder_blocks = nn.ModuleList(
            [
                DiffusersEncoderBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    position_encoding=self.position_encoding,
                    spatial_position_encoding=self.spatial_position_encoding,
                    action_position_encoding=self.action_position_encoding,
                )
                for _ in range(num_encoder_layers)
            ]
        )

        self.decoder_blocks = nn.ModuleList(
            [
                DiffusersDecoderBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    position_encoding=self.position_encoding,
                    spatial_position_encoding=self.spatial_position_encoding,
                    action_position_encoding=self.action_position_encoding,
                )
                for _ in range(num_decoder_layers)
            ]
        )

        self.final_norm = nn.LayerNorm(d_model)
        self.final_mod = nn.Linear(d_model, 2 * d_model)
        nn.init.zeros_(self.final_mod.weight)
        nn.init.zeros_(self.final_mod.bias)
        self.gradient_checkpointing = False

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
        if self.temporal_pos is None:
            state_dict.pop(f"{prefix}temporal_pos", None)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def set_gradient_checkpointing(self, enabled: bool = True) -> None:
        self.gradient_checkpointing = bool(enabled)

    @staticmethod
    def _spatial_coords(height: int, width: int, *, device: torch.device, dtype: torch.dtype) -> Tensor:
        ys = torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype)
        xs = torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        return torch.stack((grid_x, grid_y), dim=-1).reshape(height * width, 2)

    def _token_temporal_positions(
        self,
        height: int,
        width: int,
        *,
        start_latent: int,
        num_latents: int,
        device: torch.device,
    ) -> Tensor:
        frame_positions = torch.arange(start_latent, start_latent + num_latents, device=device)
        return frame_positions.repeat(height * width)

    def _token_spatial_positions(
        self,
        height: int,
        width: int,
        *,
        num_latents: int,
        device: torch.device,
    ) -> Tensor:
        ys = torch.arange(height, device=device, dtype=torch.float32)
        xs = torch.arange(width, device=device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        spatial_positions = torch.stack((grid_x, grid_y), dim=-1).reshape(height * width, 2)
        return spatial_positions.repeat_interleave(num_latents, dim=0)

    def _action_temporal_positions(
        self,
        *,
        start_latent: int,
        num_latents: int,
        device: torch.device,
    ) -> Tensor:
        return torch.arange(start_latent, start_latent + num_latents, device=device)

    def _positional_encoding(
        self,
        height: int,
        width: int,
        *,
        start_latent: int,
        num_latents: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        spatial: Tensor | None = None
        if self.spatial_position_encoding == "learned":
            if self.spatial_coord_proj is None:
                raise RuntimeError("spatial_coord_proj is required for learned spatial positions")
            spatial_coords = self._spatial_coords(height, width, device=device, dtype=dtype)
            spatial = self.spatial_coord_proj(spatial_coords)
        temporal: Tensor | None = None
        if self.position_encoding == "learned":
            assert self.temporal_pos is not None
            temporal = self.temporal_pos[:, start_latent : start_latent + num_latents].to(dtype=dtype)

        if spatial is None and temporal is None:
            return torch.zeros(
                1,
                height * width * num_latents,
                self.d_model,
                device=device,
                dtype=dtype,
            )
        if spatial is None:
            assert temporal is not None
            positional = temporal.unsqueeze(1).expand(-1, height * width, -1, -1)
        elif temporal is None:
            positional = spatial.unsqueeze(0).unsqueeze(2).expand(-1, -1, num_latents, -1)
        else:
            positional = spatial.unsqueeze(0).unsqueeze(2) + temporal.unsqueeze(1)
        return rearrange(positional, "b n t d -> b (n t) d")

    def _encode_actions(self, actions: Tensor, *, start_latent: int, dtype: torch.dtype) -> Tensor:
        if actions.dtype != torch.long:
            actions = actions.long()
        bits = self.action_bit_lut[actions].to(dtype=dtype)
        action_emb = self.action_mlp(bits)
        action_emb = action_emb + self.action_frame_pos.to(dtype=dtype)
        action_emb = rearrange(action_emb, "b t f d -> b t (f d)")
        action_tokens = self.action_to_model(action_emb)
        if self.action_position_encoding == "temporal_rope":
            return action_tokens
        assert self.temporal_pos is not None
        temporal = self.temporal_pos[:, start_latent : start_latent + actions.shape[1]].to(dtype=dtype)
        return action_tokens + temporal

    def _validate_actions(self, actions: Tensor) -> None:
        if torch.compiler.is_compiling():
            return
        if torch.any(actions < 0) or torch.any(actions >= self.num_actions):
            raise ValueError(
                f"Action IDs must be in [0, {self.num_actions - 1}] "
                f"but got min={int(actions.min())}, max={int(actions.max())}"
            )

    def _infer_context_latents_from_history(
        self,
        encoded_history: Tensor,
        *,
        batch_size: int,
        height: int,
        width: int,
    ) -> int:
        if encoded_history.ndim != 3:
            raise ValueError(
                f"Expected encoded_history (B, tokens, D), got {tuple(encoded_history.shape)}"
            )
        if encoded_history.shape[0] != batch_size:
            raise ValueError(f"Expected encoded_history batch size {batch_size}, got {encoded_history.shape[0]}")
        if encoded_history.shape[2] != self.d_model:
            raise ValueError(f"Expected encoded_history width {self.d_model}, got {encoded_history.shape[2]}")

        tokens_per_latent = height * width
        history_tokens = encoded_history.shape[1]
        if history_tokens % tokens_per_latent != 0:
            raise ValueError(
                f"encoded_history token count {history_tokens} is not divisible by spatial size {tokens_per_latent}"
            )
        context_latents = history_tokens // tokens_per_latent
        if context_latents < 1:
            raise ValueError("encoded_history must contain at least one history latent")
        return context_latents

    def encode_history(
        self,
        history_latents: Tensor,
        history_actions: Tensor,
    ) -> Tensor:
        if history_latents.ndim != 5:
            raise ValueError(
                f"Expected history_latents (B, C, T, H, W), got {tuple(history_latents.shape)}"
            )
        batch, channels, context_latents, height, width = history_latents.shape
        if channels != self.latent_channels:
            raise ValueError(f"Expected {self.latent_channels} latent channels, got {channels}")
        if history_actions.shape != (batch, context_latents, self.action_frame_count):
            raise ValueError(
                f"history_actions must be (B={batch}, context_latents={context_latents}, "
                f"action_frame_count={self.action_frame_count}), "
                f"got {tuple(history_actions.shape)}"
            )
        if context_latents > self.max_latents:
            raise ValueError(f"context_latents ({context_latents}) exceeds max_latents ({self.max_latents})")

        self._validate_actions(history_actions)

        tokens = rearrange(history_latents, "b c t h w -> b (h w t) c")
        tokens = self.input_proj(tokens)
        tokens = tokens + self._positional_encoding(
            height,
            width,
            start_latent=0,
            num_latents=context_latents,
            device=history_latents.device,
            dtype=tokens.dtype,
        )

        action_tokens = self._encode_actions(history_actions, start_latent=0, dtype=tokens.dtype)
        history_temporal_positions = self._token_temporal_positions(
            height,
            width,
            start_latent=0,
            num_latents=context_latents,
            device=history_latents.device,
        )
        history_spatial_positions = (
            self._token_spatial_positions(
                height,
                width,
                num_latents=context_latents,
                device=history_latents.device,
            )
            if self.spatial_position_encoding == "rope"
            else None
        )
        history_action_temporal_positions = self._action_temporal_positions(
            start_latent=0,
            num_latents=context_latents,
            device=history_latents.device,
        )

        for block in self.encoder_blocks:
            if self.gradient_checkpointing and self.training:
                tokens = _grad_checkpoint(
                    block,
                    tokens,
                    action_tokens=action_tokens,
                    token_temporal_positions=history_temporal_positions,
                    token_spatial_positions=history_spatial_positions,
                    action_temporal_positions=history_action_temporal_positions,
                    use_reentrant=False,
                )
            else:
                tokens = block(
                    tokens,
                    action_tokens=action_tokens,
                    token_temporal_positions=history_temporal_positions,
                    token_spatial_positions=history_spatial_positions,
                    action_temporal_positions=history_action_temporal_positions,
                )

        return tokens

    def prepare_decode_cache(
        self,
        encoded_history: Tensor,
        *,
        height: int | None = None,
        width: int | None = None,
    ) -> HistoryCrossAttentionCache:
        if self.position_encoding == "temporal_rope" or self.spatial_position_encoding == "rope":
            if height is None or width is None:
                raise ValueError("height and width are required to prepare a RoPE decode cache")
            context_latents = self._infer_context_latents_from_history(
                encoded_history,
                batch_size=encoded_history.shape[0],
                height=height,
                width=width,
            )
        else:
            context_latents = 0

        if self.position_encoding == "temporal_rope":
            history_temporal_positions = self._token_temporal_positions(
                height,
                width,
                start_latent=0,
                num_latents=context_latents,
                device=encoded_history.device,
            )
        else:
            history_temporal_positions = None
        if self.spatial_position_encoding == "rope":
            if height is None or width is None:
                raise ValueError("height and width are required to prepare a RoPE decode cache")
            history_spatial_positions = self._token_spatial_positions(
                height,
                width,
                num_latents=context_latents,
                device=encoded_history.device,
            )
        else:
            history_spatial_positions = None
        block_cache: list[Tensor] = [encoded_history]
        for block in self.decoder_blocks:
            key, value = block.prepare_history_cache(
                encoded_history,
                history_temporal_positions=history_temporal_positions,
                history_spatial_positions=history_spatial_positions,
            )
            block_cache.extend((key, value))
        return tuple(block_cache)

    def decode_future(
        self,
        noisy_future: Tensor,
        actions: Tensor,
        timesteps: Tensor,
        encoded_history: Tensor | HistoryCrossAttentionCache,
    ) -> Tensor:
        if noisy_future.ndim != 5:
            raise ValueError(
                f"Expected noisy_future (B, C, future_latents, H, W), got {tuple(noisy_future.shape)}"
            )
        batch, channels, future_latents, height, width = noisy_future.shape

        if channels != self.latent_channels:
            raise ValueError(f"Expected {self.latent_channels} latent channels, got {channels}")
        if future_latents != 1:
            raise ValueError(
                f"Diffusers DiT expects exactly one future latent per decode: got {future_latents}"
            )
        if _is_history_cross_attention_cache(encoded_history):
            expected_cache_tensors = 1 + 2 * len(self.decoder_blocks)
            if len(encoded_history) != expected_cache_tensors:
                raise ValueError(
                    f"Expected decode cache with {expected_cache_tensors} tensors, "
                    f"got {len(encoded_history)}"
                )
            encoded_history_tokens = encoded_history[0]
        else:
            encoded_history_tokens = encoded_history

        context_latents = self._infer_context_latents_from_history(
            encoded_history_tokens,
            batch_size=batch,
            height=height,
            width=width,
        )
        total_latents = context_latents + 1
        if actions.shape != (batch, total_latents, self.action_frame_count):
            raise ValueError(
                f"actions must be (B={batch}, context+future={total_latents}, "
                f"action_frame_count={self.action_frame_count}), "
                f"got {tuple(actions.shape)}"
            )
        if total_latents > self.max_latents:
            raise ValueError(f"total_latents ({total_latents}) exceeds max_latents ({self.max_latents})")

        if timesteps.ndim == 0:
            timesteps = timesteps.unsqueeze(0)
        if timesteps.ndim != 1:
            raise ValueError(f"Expected timesteps (B,), got {tuple(timesteps.shape)}")
        if timesteps.shape[0] == 1 and batch > 1:
            timesteps = timesteps.expand(batch)
        if timesteps.shape[0] != batch:
            raise ValueError(f"Expected {batch} timesteps, got {timesteps.shape[0]}")

        self._validate_actions(actions)

        tokens = rearrange(noisy_future, "b c t h w -> b (h w t) c")
        tokens = self.input_proj(tokens)
        tokens = tokens + self._positional_encoding(
            height,
            width,
            start_latent=context_latents,
            num_latents=future_latents,
            device=noisy_future.device,
            dtype=tokens.dtype,
        )

        action_tokens = self._encode_actions(actions, start_latent=0, dtype=tokens.dtype)
        future_temporal_positions = self._token_temporal_positions(
            height,
            width,
            start_latent=context_latents,
            num_latents=future_latents,
            device=noisy_future.device,
        )
        future_spatial_positions = (
            self._token_spatial_positions(
                height,
                width,
                num_latents=future_latents,
                device=noisy_future.device,
            )
            if self.spatial_position_encoding == "rope"
            else None
        )
        action_temporal_positions = self._action_temporal_positions(
            start_latent=0,
            num_latents=total_latents,
            device=noisy_future.device,
        )
        history_temporal_positions = (
            None
            if _is_history_cross_attention_cache(encoded_history)
            else self._token_temporal_positions(
                height,
                width,
                start_latent=0,
                num_latents=context_latents,
                device=noisy_future.device,
            )
        )
        history_spatial_positions = (
            None
            if _is_history_cross_attention_cache(encoded_history) or self.spatial_position_encoding != "rope"
            else self._token_spatial_positions(
                height,
                width,
                num_latents=context_latents,
                device=noisy_future.device,
            )
        )

        t_proj = self.time_proj(timesteps.float()).to(device=noisy_future.device, dtype=tokens.dtype)
        cond = self.time_embedding(t_proj).to(dtype=tokens.dtype)

        for block_idx, block in enumerate(self.decoder_blocks):
            block_history: Tensor | tuple[Tensor, Tensor]
            if _is_history_cross_attention_cache(encoded_history):
                cache_offset = 1 + 2 * block_idx
                block_history = (encoded_history[cache_offset], encoded_history[cache_offset + 1])
            else:
                block_history = encoded_history_tokens
            if self.gradient_checkpointing and self.training:
                tokens = _grad_checkpoint(
                    block,
                    tokens,
                    encoded_history=block_history,
                    action_tokens=action_tokens,
                    cond=cond,
                    query_temporal_positions=future_temporal_positions,
                    query_spatial_positions=future_spatial_positions,
                    action_temporal_positions=action_temporal_positions,
                    history_temporal_positions=history_temporal_positions,
                    history_spatial_positions=history_spatial_positions,
                    use_reentrant=False,
                )
            else:
                tokens = block(
                    tokens,
                    encoded_history=block_history,
                    action_tokens=action_tokens,
                    cond=cond,
                    query_temporal_positions=future_temporal_positions,
                    query_spatial_positions=future_spatial_positions,
                    action_temporal_positions=action_temporal_positions,
                    history_temporal_positions=history_temporal_positions,
                    history_spatial_positions=history_spatial_positions,
                )

        tokens = self.final_norm(tokens)
        shift_scale = self.final_mod(cond).unsqueeze(1)
        shift, scale = shift_scale.chunk(2, dim=-1)
        tokens = tokens * (1.0 + scale) + shift

        pred = self.output_proj(tokens)
        return rearrange(pred, "b (h w t) c -> b c t h w", h=height, w=width, t=future_latents)

    def forward(
        self,
        latents: Tensor,
        actions: Tensor,
        timesteps: Tensor,
    ) -> Tensor:
        if latents.ndim != 5:
            raise ValueError(f"Expected latents (B, C, T, H, W), got {tuple(latents.shape)}")
        if actions.ndim != 3:
            raise ValueError(f"Expected actions (B, T, action_frame_count), got {tuple(actions.shape)}")
        batch, channels, total_latents, _, _ = latents.shape
        if channels != self.latent_channels:
            raise ValueError(f"Expected {self.latent_channels} latent channels, got {channels}")
        if total_latents < 2:
            raise ValueError(
                f"Diffusers DiT expects at least one history latent and one future latent, got {total_latents}"
            )
        if total_latents > self.max_latents:
            raise ValueError(f"total_latents ({total_latents}) exceeds max_latents ({self.max_latents})")
        if actions.shape != (batch, total_latents, self.action_frame_count):
            raise ValueError(
                f"actions must be (B={batch}, T={total_latents}, "
                f"action_frame_count={self.action_frame_count}), got {tuple(actions.shape)}"
            )

        clean_history = latents[:, :, :-1]
        noisy_future = latents[:, :, -1:]

        encoded_history = self.encode_history(
            clean_history,
            actions[:, :-1],
        )
        return self.decode_future(
            noisy_future,
            actions,
            timesteps,
            encoded_history,
        )
