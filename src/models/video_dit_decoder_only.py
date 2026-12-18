"""Causal decoder-only flow-matching DiT with Diffusion Forcing & rolling KV cache.

Combines three properties for fast, sharp autoregressive world modeling:
1. **Diffusion Forcing training**: every frame ``t`` in a clip carries its own
   independent diffusion timestep ``timesteps[:, t]`` via per-frame AdaLN-Zero,
   supervising all noisy frames in a single block-causal FlexAttention pass.
2. **Block-causal FlexAttention**: frame-major ``(t h w)`` layout with
   49-token bidirectional intra-frame blocks and strict causal inter-frame
   masking, avoiding dense ``attn_mask`` slowdowns on CUDA.
3. **Rolling KV-cache inference**: clean history frames ``[0 .. t-1]`` are
   encoded once at ``timestep = 0`` and cached. Each ODE step runs only the
   ``chunk_latents * H * W`` noisy new-frame tokens against the cached K/V,
   followed by a single clean ``timestep = 0`` commit pass to append and evict.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import torch
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.attention import FeedForward
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.normalization import RMSNorm
from einops import rearrange
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

from src.models.latent_utils import integrate_flow_ode
from src.models.video_dit import (
    DIFFUSERS_TIMESTEP_SCALE,
    POSITION_ENCODINGS,
    SPATIAL_POSITION_ENCODINGS,
    _apply_spatiotemporal_rope,
    _validate_position_encoding,
    _validate_spatial_position_encoding,
)
from src.models.video_world_model import (
    _HAS_FLEX_ATTENTION,
    _flex_attention,
    _get_block_causal_mask,
    _get_compiled_flex_attention,
)


DecoderOnlyDiTHistoryCache = tuple[Tensor, ...]


@dataclass(frozen=True)
class DecoderOnlyDiTRollingCache:
    """Persistent sliding-window KV cache for causal decoder-only DiT rollout."""

    kv: DecoderOnlyDiTHistoryCache
    next_position: int
    cached_latents: int
    max_cache_latents: int
    height: int
    width: int


class DecoderOnlyDiTCausalSelfAttention(nn.Module):
    """Causal self-attention with 3D RoPE, QK RMSNorm, FlexAttention, and KV cache."""

    def __init__(
        self,
        *,
        d_model: int,
        num_heads: int,
        dropout: float = 0.0,
        position_encoding: str = "temporal_rope",
        spatial_position_encoding: str = "rope",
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

        self.norm_q = RMSNorm(self.head_dim, eps=1e-5)
        self.norm_k = RMSNorm(self.head_dim, eps=1e-5)
        self.to_q = nn.Linear(d_model, d_model, bias=True)
        self.to_k = nn.Linear(d_model, d_model, bias=True)
        self.to_v = nn.Linear(d_model, d_model, bias=True)
        self.to_out = nn.ModuleList([nn.Linear(d_model, d_model, bias=True), nn.Dropout(dropout)])

    def _split_heads(self, x: Tensor) -> Tensor:
        batch, tokens, _ = x.shape
        return x.reshape(batch, tokens, self.heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        hidden_states: Tensor,
        *,
        temporal_positions: Tensor | None = None,
        spatial_positions: Tensor | None = None,
        attention_mask: Tensor | None = None,
        block_mask: Any | None = None,
        past_key_value: tuple[Tensor, Tensor] | None = None,
        use_cache: bool = False,
    ) -> Tensor | tuple[Tensor, tuple[Tensor, Tensor]]:
        query = self.norm_q(self._split_heads(self.to_q(hidden_states)))
        key = self.norm_k(self._split_heads(self.to_k(hidden_states)))
        value = self._split_heads(self.to_v(hidden_states))

        rope_temporal = temporal_positions if self.position_encoding == "temporal_rope" else None
        rope_spatial = spatial_positions if self.spatial_position_encoding == "rope" else None
        if rope_temporal is not None or rope_spatial is not None:
            query = _apply_spatiotemporal_rope(
                query,
                temporal_positions=rope_temporal,
                spatial_positions=rope_spatial,
            )
            key = _apply_spatiotemporal_rope(
                key,
                temporal_positions=rope_temporal,
                spatial_positions=rope_spatial,
            )

        if past_key_value is not None:
            past_key, past_value = past_key_value
            key = torch.cat((past_key, key), dim=2)
            value = torch.cat((past_value, value), dim=2)
        present = (key, value)

        use_flex = (
            block_mask is not None
            and past_key_value is None
            and _HAS_FLEX_ATTENTION
            and _flex_attention is not None
            and query.is_cuda
            and (not self.training or self.dropout == 0.0)
            and self.head_dim >= 16
            and (self.head_dim & (self.head_dim - 1)) == 0
        )
        if use_flex:
            if torch.compiler.is_compiling():
                out = _flex_attention(query, key, value, block_mask=block_mask)
            else:
                out = _get_compiled_flex_attention()(query, key, value, block_mask=block_mask)
        else:
            out = F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=attention_mask,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=False,
            )

        batch = out.shape[0]
        out = out.transpose(1, 2).reshape(batch, -1, self.inner_dim)
        out = self.to_out[0](out)
        out = self.to_out[1](out)
        if use_cache:
            return out, present
        return out


class DecoderOnlyDiTBlock(nn.Module):
    """Causal DiT block with per-frame AdaLN-Zero conditioning."""

    def __init__(
        self,
        *,
        d_model: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        position_encoding: str = "temporal_rope",
        spatial_position_encoding: str = "rope",
    ) -> None:
        super().__init__()
        hidden_dim = int(d_model * mlp_ratio)
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.self_attn = DecoderOnlyDiTCausalSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            position_encoding=position_encoding,
            spatial_position_encoding=spatial_position_encoding,
        )
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.mlp = FeedForward(d_model, inner_dim=hidden_dim, dropout=dropout)

        # AdaLN-Zero: (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 6 * d_model, bias=True),
        )
        nn.init.zeros_(self.adaLN_modulation[1].weight)
        nn.init.zeros_(self.adaLN_modulation[1].bias)

    def forward(
        self,
        tokens: Tensor,
        *,
        cond: Tensor,
        tokens_per_latent: int,
        temporal_positions: Tensor | None = None,
        spatial_positions: Tensor | None = None,
        attention_mask: Tensor | None = None,
        block_mask: Any | None = None,
        past_key_value: tuple[Tensor, Tensor] | None = None,
        use_cache: bool = False,
    ) -> Tensor | tuple[Tensor, tuple[Tensor, Tensor]]:
        # cond: (B, T, D) -> mod: (B, T, 6*D) -> expand to (B, T*HW, D)
        mod = self.adaLN_modulation(cond)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.chunk(6, dim=-1)

        def _expand(v: Tensor) -> Tensor:
            return v.unsqueeze(2).expand(-1, -1, tokens_per_latent, -1).reshape(
                tokens.shape[0], tokens.shape[1], tokens.shape[2]
            )

        h = self.norm1(tokens) * (1.0 + _expand(scale_msa)) + _expand(shift_msa)
        attn_out = self.self_attn(
            h,
            temporal_positions=temporal_positions,
            spatial_positions=spatial_positions,
            attention_mask=attention_mask,
            block_mask=block_mask,
            past_key_value=past_key_value,
            use_cache=use_cache,
        )
        present: tuple[Tensor, Tensor] | None = None
        if use_cache:
            attn_update, present = attn_out
        else:
            attn_update = attn_out
        tokens = tokens + _expand(gate_msa) * attn_update

        mlp_in = self.norm2(tokens) * (1.0 + _expand(scale_mlp)) + _expand(shift_mlp)
        tokens = tokens + _expand(gate_mlp) * self.mlp(mlp_in)
        if use_cache:
            return tokens, present
        return tokens


class VideoLatentDiTDecoderOnly(ModelMixin, ConfigMixin):
    """Causal decoder-only flow-matching DiT (Diffusion Forcing + rolling KV cache)."""

    @register_to_config
    def __init__(
        self,
        *,
        latent_channels: int,
        num_actions: int,
        action_frame_count: int,
        action_dim: int = 40,
        action_values: list[int] | None = None,
        d_model: int = 512,
        num_layers: int = 12,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        max_latents: int = 91,
        position_encoding: str = "temporal_rope",
        spatial_position_encoding: str = "rope",
        num_ram_tokens: int = 0,
        ram_state_dim: int = 0,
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
        if max_latents <= 1:
            raise ValueError("max_latents must be greater than 1")
        if num_layers <= 0:
            raise ValueError("num_layers must be positive")
        if num_ram_tokens < 0 or ram_state_dim < 0:
            raise ValueError("num_ram_tokens and ram_state_dim must be non-negative")
        if (num_ram_tokens > 0) != (ram_state_dim > 0):
            raise ValueError("num_ram_tokens and ram_state_dim must both be > 0 or both be 0")

        self.latent_channels = latent_channels
        self.num_actions = num_actions
        self.action_frame_count = action_frame_count
        self.max_latents = max_latents
        self.d_model = d_model
        self.num_heads = num_heads
        self.position_encoding = _validate_position_encoding(position_encoding)
        self.spatial_position_encoding = _validate_spatial_position_encoding(spatial_position_encoding)
        self.num_ram_tokens = int(num_ram_tokens)
        self.ram_state_dim = int(ram_state_dim)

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

        self.ram_proj: nn.Linear | None = (
            nn.Linear(self.ram_state_dim, d_model) if self.num_ram_tokens > 0 else None
        )
        self.ram_token_pos: nn.Parameter | None = (
            nn.Parameter(torch.zeros(1, 1, self.num_ram_tokens, d_model))
            if self.num_ram_tokens > 0
            else None
        )
        if self.ram_token_pos is not None:
            nn.init.trunc_normal_(self.ram_token_pos, std=0.02)

        self.spatial_coord_proj = (
            nn.Linear(2, d_model) if self.spatial_position_encoding == "learned" else None
        )
        self.temporal_pos: nn.Parameter | None = (
            nn.Parameter(torch.zeros(1, max_latents, d_model))
            if self.position_encoding == "learned"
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

        self.blocks = nn.ModuleList(
            [
                DecoderOnlyDiTBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    position_encoding=self.position_encoding,
                    spatial_position_encoding=self.spatial_position_encoding,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.final_mod = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 2 * d_model, bias=True),
        )
        nn.init.zeros_(self.final_mod[1].weight)
        nn.init.zeros_(self.final_mod[1].bias)
        self.gradient_checkpointing = False

    def set_gradient_checkpointing(self, enabled: bool = True) -> None:
        self.gradient_checkpointing = bool(enabled)

    @staticmethod
    def _spatial_coords(height: int, width: int, *, device: torch.device, dtype: torch.dtype) -> Tensor:
        ys = torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype)
        xs = torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        return torch.stack((grid_x, grid_y), dim=-1).reshape(height * width, 2)

    def _positional_encoding(
        self,
        height: int,
        width: int,
        *,
        start_latent: int | Tensor,
        num_latents: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor | None:
        if not isinstance(start_latent, Tensor) and start_latent < 0:
            raise ValueError(f"start_latent must be non-negative, got {start_latent}")
        spatial: Tensor | None = None
        if self.spatial_position_encoding == "learned":
            assert self.spatial_coord_proj is not None
            spatial = self.spatial_coord_proj(self._spatial_coords(height, width, device=device, dtype=dtype))

        temporal: Tensor | None = None
        if self.position_encoding == "learned":
            start_int = int(start_latent.item()) if isinstance(start_latent, Tensor) else int(start_latent)
            if start_int < 0 or start_int + num_latents > self.max_latents:
                raise ValueError(
                    f"Requested temporal positions [{start_int}:{start_int + num_latents}) "
                    f"but max_latents={self.max_latents}"
                )
            assert self.temporal_pos is not None
            temporal = self.temporal_pos[:, start_int : start_int + num_latents].to(dtype=dtype)

        if spatial is None and temporal is None:
            return None
        if spatial is None:
            assert temporal is not None
            positional = temporal.unsqueeze(2).expand(-1, -1, height * width, -1)
        elif temporal is None:
            positional = spatial.unsqueeze(0).unsqueeze(1).expand(-1, num_latents, -1, -1)
        else:
            positional = temporal.unsqueeze(2) + spatial.unsqueeze(0).unsqueeze(1)
        return rearrange(positional, "b t n d -> b (t n) d")

    def _tokens_per_frame(self, height: int, width: int) -> int:
        return self.num_ram_tokens + height * width

    def _token_temporal_positions(
        self,
        height: int,
        width: int,
        *,
        start_latent: int | Tensor,
        num_latents: int,
        device: torch.device,
    ) -> Tensor:
        if isinstance(start_latent, Tensor):
            frame_positions = torch.arange(num_latents, device=device, dtype=torch.long) + start_latent.to(
                device=device, dtype=torch.long
            )
        else:
            frame_positions = torch.arange(start_latent, start_latent + num_latents, device=device)
        return frame_positions.repeat_interleave(self._tokens_per_frame(height, width))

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
        spatial = torch.stack((grid_x, grid_y), dim=-1).reshape(height * width, 2)
        if self.num_ram_tokens > 0:
            ram_coords = torch.zeros((self.num_ram_tokens, 2), device=device, dtype=torch.float32)
            spatial = torch.cat((ram_coords, spatial), dim=0)
        return spatial.repeat(num_latents, 1)

    def _temporal_causal_mask(self, temporal_positions: Tensor, *, dtype: torch.dtype) -> Tensor:
        query_positions = temporal_positions.unsqueeze(1)
        key_positions = temporal_positions.unsqueeze(0)
        blocked = key_positions > query_positions
        mask = torch.zeros(
            temporal_positions.shape[0],
            temporal_positions.shape[0],
            device=temporal_positions.device,
            dtype=dtype,
        )
        mask = mask.masked_fill(blocked, torch.finfo(dtype).min)
        return mask.unsqueeze(0).unsqueeze(0)

    def _causal_attention_masks(
        self,
        *,
        num_latents: int,
        height: int,
        width: int,
        temporal_positions: Tensor,
        dtype: torch.dtype,
    ) -> tuple[Tensor | None, Any | None]:
        if num_latents <= 1:
            return None, None
        head_dim = self.d_model // self.num_heads
        can_use_flex = (
            temporal_positions.is_cuda
            and _HAS_FLEX_ATTENTION
            and (not self.training or self.blocks[0].self_attn.dropout == 0.0)
            and head_dim >= 16
            and (head_dim & (head_dim - 1)) == 0
        )
        if can_use_flex:
            block_mask = _get_block_causal_mask(
                num_latents=num_latents,
                tokens_per_latent=self._tokens_per_frame(height, width),
                device=temporal_positions.device,
            )
            if block_mask is not None:
                return None, block_mask
        return self._temporal_causal_mask(temporal_positions, dtype=dtype), None

    def _validate_actions(self, actions: Tensor) -> None:
        if torch.compiler.is_compiling():
            return
        if torch.any(actions < 0) or torch.any(actions >= self.num_actions):
            raise ValueError(
                f"Action IDs must be in [0, {self.num_actions - 1}] "
                f"but got min={int(actions.min())}, max={int(actions.max())}"
            )

    def _encode_actions(
        self,
        actions: Tensor,
        *,
        dtype: torch.dtype,
        action_mask: Tensor | None = None,
    ) -> Tensor:
        if actions.dtype != torch.long:
            actions = actions.long()
        bits = self.action_bit_lut[actions].to(dtype=dtype)
        action_emb = self.action_mlp(bits)
        action_emb = action_emb + self.action_frame_pos.to(dtype=dtype)
        action_emb = rearrange(action_emb, "b t f d -> b t (f d)")
        action_tokens = self.action_to_model(action_emb)
        if action_mask is not None:
            action_tokens = action_tokens * action_mask.to(device=action_tokens.device, dtype=dtype).unsqueeze(-1)
        return action_tokens

    def _encode_timesteps(
        self,
        timesteps: Tensor,
        *,
        batch_size: int,
        num_latents: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        """Normalize ``timesteps`` to ``(B, T)`` and return ``(B, T, D)`` conditioning."""
        if timesteps.ndim == 0:
            timesteps = timesteps.view(1, 1).expand(batch_size, num_latents)
        elif timesteps.ndim == 1:
            if timesteps.shape[0] == 1 and batch_size > 1:
                timesteps = timesteps.expand(batch_size)
            if timesteps.shape[0] != batch_size:
                raise ValueError(f"Expected {batch_size} timesteps, got {timesteps.shape[0]}")
            timesteps = timesteps.unsqueeze(1).expand(batch_size, num_latents)
        elif timesteps.ndim == 2:
            if timesteps.shape == (1, num_latents) and batch_size > 1:
                timesteps = timesteps.expand(batch_size, num_latents)
            elif timesteps.shape == (batch_size, 1) and num_latents > 1:
                timesteps = timesteps.expand(batch_size, num_latents)
            if timesteps.shape != (batch_size, num_latents):
                raise ValueError(
                    f"Expected timesteps shape ({batch_size}, {num_latents}), got {tuple(timesteps.shape)}"
                )
        else:
            raise ValueError(f"Expected 0D/1D/2D timesteps, got {tuple(timesteps.shape)}")

        flat_t = timesteps.reshape(batch_size * num_latents).float()
        t_proj = self.time_proj(flat_t).to(device=device, dtype=dtype)
        cond = self.time_embedding(t_proj).to(dtype=dtype)
        return cond.reshape(batch_size, num_latents, self.d_model)

    def _tokens_from_latents(
        self,
        latents: Tensor,
        actions: Tensor,
        *,
        start_latent: int | Tensor,
        action_mask: Tensor | None = None,
        ram_tokens: Tensor | None = None,
        ram_mask: Tensor | None = None,
    ) -> Tensor:
        batch, _, num_latents, height, width = latents.shape
        tokens = rearrange(latents, "b c t h w -> b (t h w) c")
        tokens = self.input_proj(tokens)
        pos = self._positional_encoding(
            height,
            width,
            start_latent=start_latent,
            num_latents=num_latents,
            device=latents.device,
            dtype=tokens.dtype,
        )
        if pos is not None:
            tokens = tokens + pos
        action_tokens = self._encode_actions(actions, dtype=tokens.dtype, action_mask=action_mask)
        action_grid = action_tokens.unsqueeze(2).expand(-1, -1, height * width, -1)
        video_tokens = tokens + rearrange(action_grid, "b t n d -> b (t n) d")

        if self.num_ram_tokens == 0:
            return video_tokens

        assert self.ram_proj is not None and self.ram_token_pos is not None
        if ram_tokens is None:
            ram_proj = torch.zeros(
                (batch, num_latents, self.num_ram_tokens, self.d_model),
                device=latents.device,
                dtype=video_tokens.dtype,
            )
        else:
            if ram_tokens.shape != (batch, num_latents, self.num_ram_tokens, self.ram_state_dim):
                raise ValueError(
                    f"Expected ram_tokens shape {(batch, num_latents, self.num_ram_tokens, self.ram_state_dim)}, "
                    f"got {tuple(ram_tokens.shape)}"
                )
            ram_proj = self.ram_proj(ram_tokens.to(dtype=video_tokens.dtype))
            if ram_mask is not None:
                ram_proj = ram_proj * ram_mask.to(device=latents.device, dtype=video_tokens.dtype).view(
                    batch, num_latents, 1, 1
                )
        ram_proj = ram_proj + self.ram_token_pos.to(dtype=video_tokens.dtype)
        video_grid = video_tokens.reshape(batch, num_latents, height * width, self.d_model)
        combined = torch.cat((ram_proj, video_grid), dim=2)  # (B, T, R + HW, D)
        return combined.reshape(batch, num_latents * (self.num_ram_tokens + height * width), self.d_model)

    def _project_output(
        self,
        tokens: Tensor,
        *,
        cond: Tensor,
        num_latents: int,
        height: int,
        width: int,
    ) -> Tensor:
        batch = tokens.shape[0]
        video_tokens_per_latent = height * width
        if self.num_ram_tokens > 0:
            tokens = tokens.reshape(batch, num_latents, self.num_ram_tokens + video_tokens_per_latent, self.d_model)
            tokens = tokens[:, :, self.num_ram_tokens :, :].reshape(
                batch, num_latents * video_tokens_per_latent, self.d_model
            )
        shift, scale = self.final_mod(cond).chunk(2, dim=-1)
        shift_exp = shift.unsqueeze(2).expand(-1, -1, video_tokens_per_latent, -1).reshape(tokens.shape)
        scale_exp = scale.unsqueeze(2).expand(-1, -1, video_tokens_per_latent, -1).reshape(tokens.shape)
        tokens = self.final_norm(tokens) * (1.0 + scale_exp) + shift_exp
        out = self.output_proj(tokens)
        return rearrange(out, "b (t h w) c -> b c t h w", t=num_latents, h=height, w=width).contiguous()

    def forward(
        self,
        latents: Tensor,
        actions: Tensor,
        timesteps: Tensor,
        *,
        action_mask: Tensor | None = None,
        ram_tokens: Tensor | None = None,
        ram_mask: Tensor | None = None,
    ) -> Tensor:
        """Predict per-frame flow velocities ``(B, C, T, H, W)`` for all ``T`` frames.

        Parameters
        ----------
        latents:
            ``(B, C, T, H, W)`` — causal sequence where frame ``t`` is noised at
            ``timesteps[:, t]`` (clean history frames use ``timesteps[:, t] = 0``).
        actions:
            ``(B, T, action_frame_count)`` — frame-aligned action indices.
        timesteps:
            ``(B, T)`` per-frame diffusion timesteps in ``[0, 1]`` (or ``(B,)``
            broadcast across ``T``).
        action_mask:
            Optional ``(B, T)`` float/bool mask for CFG action dropout (``1`` keeps
            action conditioning, ``0`` drops it).
        """
        if latents.ndim != 5:
            raise ValueError(f"Expected latents (B, C, T, H, W), got {tuple(latents.shape)}")
        if actions.ndim != 3:
            raise ValueError(f"Expected actions (B, T, action_frame_count), got {tuple(actions.shape)}")
        batch, channels, total_latents, height, width = latents.shape
        if channels != self.latent_channels:
            raise ValueError(f"Expected {self.latent_channels} latent channels, got {channels}")
        if total_latents < 1:
            raise ValueError("latents must contain at least one frame")
        if total_latents > self.max_latents and self.position_encoding == "learned":
            raise ValueError(f"total_latents ({total_latents}) exceeds max_latents ({self.max_latents})")
        if actions.shape != (batch, total_latents, self.action_frame_count):
            raise ValueError(
                f"actions must be (B={batch}, T={total_latents}, "
                f"action_frame_count={self.action_frame_count}), got {tuple(actions.shape)}"
            )
        self._validate_actions(actions)

        tokens = self._tokens_from_latents(
            latents,
            actions,
            start_latent=0,
            action_mask=action_mask,
            ram_tokens=ram_tokens,
            ram_mask=ram_mask,
        )
        cond = self._encode_timesteps(
            timesteps,
            batch_size=batch,
            num_latents=total_latents,
            device=latents.device,
            dtype=tokens.dtype,
        )
        temporal_positions = self._token_temporal_positions(
            height,
            width,
            start_latent=0,
            num_latents=total_latents,
            device=latents.device,
        )
        spatial_positions = (
            self._token_spatial_positions(height, width, num_latents=total_latents, device=latents.device)
            if self.spatial_position_encoding == "rope"
            else None
        )
        attention_mask, block_mask = self._causal_attention_masks(
            num_latents=total_latents,
            height=height,
            width=width,
            temporal_positions=temporal_positions,
            dtype=tokens.dtype,
        )
        tokens_per_latent = self._tokens_per_frame(height, width)
        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                tokens = _grad_checkpoint(
                    block,
                    tokens,
                    cond=cond,
                    tokens_per_latent=tokens_per_latent,
                    temporal_positions=temporal_positions,
                    spatial_positions=spatial_positions,
                    attention_mask=attention_mask,
                    block_mask=block_mask,
                    use_reentrant=False,
                )
            else:
                tokens = block(
                    tokens,
                    cond=cond,
                    tokens_per_latent=tokens_per_latent,
                    temporal_positions=temporal_positions,
                    spatial_positions=spatial_positions,
                    attention_mask=attention_mask,
                    block_mask=block_mask,
                )

        return self._project_output(tokens, cond=cond, num_latents=total_latents, height=height, width=width)

    # ------------------------------------------------------------------
    # Rolling KV-cache inference API
    # ------------------------------------------------------------------

    def encode_history(
        self,
        history_latents: Tensor,
        history_actions: Tensor,
        *,
        history_timestep: float = 0.0,
        history_ram_tokens: Tensor | None = None,
    ) -> DecoderOnlyDiTHistoryCache:
        """Encode clean history frames into per-layer K/V cache at ``history_timestep``."""
        if history_latents.ndim != 5:
            raise ValueError(f"Expected history_latents (B, C, T, H, W), got {tuple(history_latents.shape)}")
        batch, channels, context_latents, height, width = history_latents.shape
        if channels != self.latent_channels:
            raise ValueError(f"Expected {self.latent_channels} latent channels, got {channels}")
        if context_latents < 1:
            raise ValueError("history_latents must contain at least one frame")
        if history_actions.shape != (batch, context_latents, self.action_frame_count):
            raise ValueError(
                f"history_actions must be (B={batch}, T={context_latents}, "
                f"action_frame_count={self.action_frame_count}), got {tuple(history_actions.shape)}"
            )
        self._validate_actions(history_actions)

        tokens = self._tokens_from_latents(
            history_latents,
            history_actions,
            start_latent=0,
            ram_tokens=history_ram_tokens,
        )
        timesteps = torch.full(
            (batch, context_latents),
            float(history_timestep),
            device=history_latents.device,
            dtype=history_latents.dtype,
        )
        cond = self._encode_timesteps(
            timesteps,
            batch_size=batch,
            num_latents=context_latents,
            device=history_latents.device,
            dtype=tokens.dtype,
        )
        temporal_positions = self._token_temporal_positions(
            height,
            width,
            start_latent=0,
            num_latents=context_latents,
            device=history_latents.device,
        )
        spatial_positions = (
            self._token_spatial_positions(height, width, num_latents=context_latents, device=history_latents.device)
            if self.spatial_position_encoding == "rope"
            else None
        )
        attention_mask, block_mask = self._causal_attention_masks(
            num_latents=context_latents,
            height=height,
            width=width,
            temporal_positions=temporal_positions,
            dtype=tokens.dtype,
        )
        tokens_per_latent = self._tokens_per_frame(height, width)
        cache: list[Tensor] = []
        for block in self.blocks:
            tokens, present = block(
                tokens,
                cond=cond,
                tokens_per_latent=tokens_per_latent,
                temporal_positions=temporal_positions,
                spatial_positions=spatial_positions,
                attention_mask=attention_mask,
                block_mask=block_mask,
                use_cache=True,
            )
            cache.extend(present)
        return tuple(cache)

    def predict_velocity_cached(
        self,
        noisy_future: Tensor,
        future_actions: Tensor,
        timesteps: Tensor,
        history_cache: DecoderOnlyDiTHistoryCache,
        *,
        position: int | Tensor,
        action_mask: Tensor | None = None,
        ram_tokens: Tensor | None = None,
    ) -> Tensor:
        """Evaluate velocity field for ``chunk_latents`` noisy frames using cached K/V."""
        if noisy_future.ndim != 5 or noisy_future.shape[2] < 1:
            raise ValueError(f"Expected noisy_future (B, C, K>=1, H, W), got {tuple(noisy_future.shape)}")
        batch, channels, chunk_latents, height, width = noisy_future.shape
        if channels != self.latent_channels:
            raise ValueError(f"Expected {self.latent_channels} latent channels, got {channels}")
        if future_actions.shape != (batch, chunk_latents, self.action_frame_count):
            raise ValueError(
                f"future_actions must be (B={batch}, K={chunk_latents}, "
                f"action_frame_count={self.action_frame_count}), got {tuple(future_actions.shape)}"
            )
        expected_cache = 2 * len(self.blocks)
        if len(history_cache) != expected_cache:
            raise ValueError(f"Expected history cache with {expected_cache} tensors, got {len(history_cache)}")
        self._validate_actions(future_actions)

        tokens = self._tokens_from_latents(
            noisy_future,
            future_actions,
            start_latent=position,
            action_mask=action_mask,
            ram_tokens=ram_tokens,
        )
        cond = self._encode_timesteps(
            timesteps,
            batch_size=batch,
            num_latents=chunk_latents,
            device=noisy_future.device,
            dtype=tokens.dtype,
        )
        temporal_positions = self._token_temporal_positions(
            height,
            width,
            start_latent=position,
            num_latents=chunk_latents,
            device=noisy_future.device,
        )
        spatial_positions = (
            self._token_spatial_positions(height, width, num_latents=chunk_latents, device=noisy_future.device)
            if self.spatial_position_encoding == "rope"
            else None
        )

        attention_mask: Tensor | None = None
        if chunk_latents > 1:
            # Causal within the new chunk while allowing full attendance to cached past frames.
            past_tokens = int(history_cache[0].shape[2])
            q_pos = temporal_positions.unsqueeze(1)
            k_pos_new = temporal_positions.unsqueeze(0)
            blocked_new = k_pos_new > q_pos
            blocked_past = torch.zeros((temporal_positions.shape[0], past_tokens), device=noisy_future.device, dtype=torch.bool)
            blocked = torch.cat((blocked_past, blocked_new), dim=1)
            attention_mask = torch.zeros(blocked.shape, device=noisy_future.device, dtype=tokens.dtype)
            attention_mask = attention_mask.masked_fill(blocked, torch.finfo(tokens.dtype).min).unsqueeze(0).unsqueeze(0)

        tokens_per_latent = self._tokens_per_frame(height, width)
        for block_idx, block in enumerate(self.blocks):
            offset = 2 * block_idx
            past = (history_cache[offset], history_cache[offset + 1])
            tokens = block(
                tokens,
                cond=cond,
                tokens_per_latent=tokens_per_latent,
                temporal_positions=temporal_positions,
                spatial_positions=spatial_positions,
                attention_mask=attention_mask,
                past_key_value=past,
            )

        return self._project_output(tokens, cond=cond, num_latents=chunk_latents, height=height, width=width)

    def append_history_cached(
        self,
        new_latents: Tensor,
        new_actions: Tensor,
        history_cache: DecoderOnlyDiTHistoryCache,
        *,
        position: int | Tensor,
        max_cache_latents: int,
        history_timestep: float = 0.0,
        ram_tokens: Tensor | None = None,
    ) -> DecoderOnlyDiTHistoryCache:
        """Commit one or more clean denoised latents into the rolling K/V cache."""
        if new_latents.ndim != 5 or new_latents.shape[2] < 1:
            raise ValueError(f"Expected new_latents (B, C, K>=1, H, W), got {tuple(new_latents.shape)}")
        batch, channels, chunk_latents, height, width = new_latents.shape
        if channels != self.latent_channels:
            raise ValueError(f"Expected {self.latent_channels} latent channels, got {channels}")
        if new_actions.shape != (batch, chunk_latents, self.action_frame_count):
            raise ValueError(
                f"new_actions must be (B={batch}, K={chunk_latents}, "
                f"action_frame_count={self.action_frame_count}), got {tuple(new_actions.shape)}"
            )
        if max_cache_latents < 1:
            raise ValueError("max_cache_latents must be >= 1")
        self._validate_actions(new_actions)

        tokens = self._tokens_from_latents(
            new_latents,
            new_actions,
            start_latent=position,
            ram_tokens=ram_tokens,
        )
        timesteps = torch.full(
            (batch, chunk_latents),
            float(history_timestep),
            device=new_latents.device,
            dtype=new_latents.dtype,
        )
        cond = self._encode_timesteps(
            timesteps,
            batch_size=batch,
            num_latents=chunk_latents,
            device=new_latents.device,
            dtype=tokens.dtype,
        )
        temporal_positions = self._token_temporal_positions(
            height,
            width,
            start_latent=position,
            num_latents=chunk_latents,
            device=new_latents.device,
        )
        spatial_positions = (
            self._token_spatial_positions(height, width, num_latents=chunk_latents, device=new_latents.device)
            if self.spatial_position_encoding == "rope"
            else None
        )

        attention_mask: Tensor | None = None
        if chunk_latents > 1:
            past_tokens = int(history_cache[0].shape[2])
            q_pos = temporal_positions.unsqueeze(1)
            k_pos_new = temporal_positions.unsqueeze(0)
            blocked_new = k_pos_new > q_pos
            blocked_past = torch.zeros((temporal_positions.shape[0], past_tokens), device=new_latents.device, dtype=torch.bool)
            blocked = torch.cat((blocked_past, blocked_new), dim=1)
            attention_mask = torch.zeros(blocked.shape, device=new_latents.device, dtype=tokens.dtype)
            attention_mask = attention_mask.masked_fill(blocked, torch.finfo(tokens.dtype).min).unsqueeze(0).unsqueeze(0)

        tokens_per_latent = self._tokens_per_frame(height, width)
        max_tokens = max_cache_latents * tokens_per_latent
        next_cache: list[Tensor] = []
        for block_idx, block in enumerate(self.blocks):
            offset = 2 * block_idx
            past = (history_cache[offset], history_cache[offset + 1])
            tokens, (present_k, present_v) = block(
                tokens,
                cond=cond,
                tokens_per_latent=tokens_per_latent,
                temporal_positions=temporal_positions,
                spatial_positions=spatial_positions,
                attention_mask=attention_mask,
                past_key_value=past,
                use_cache=True,
            )
            if present_k.shape[2] > max_tokens:
                present_k = present_k[:, :, -max_tokens:]
                present_v = present_v[:, :, -max_tokens:]
            next_cache.extend((present_k.contiguous(), present_v.contiguous()))
        return tuple(next_cache)

    def init_rolling_cache(
        self,
        history_latents: Tensor,
        history_actions: Tensor,
        *,
        max_cache_latents: int | None = None,
        history_timestep: float = 0.0,
        history_ram_tokens: Tensor | None = None,
    ) -> DecoderOnlyDiTRollingCache:
        """Prefill a persistent rolling KV cache from a clean seed window."""
        if self.position_encoding != "temporal_rope":
            raise ValueError(
                "Rolling KV cache requires position_encoding='temporal_rope'; "
                f"got position_encoding={self.position_encoding!r}."
            )
        context_latents = int(history_latents.shape[2])
        height = int(history_latents.shape[3])
        width = int(history_latents.shape[4])
        cap = context_latents if max_cache_latents is None else int(max_cache_latents)
        if cap < 1:
            raise ValueError("max_cache_latents must be >= 1")
        kv = self.encode_history(
            history_latents,
            history_actions,
            history_timestep=history_timestep,
            history_ram_tokens=history_ram_tokens,
        )
        tpf = self._tokens_per_frame(height, width)
        max_tokens = cap * tpf
        if kv[0].shape[2] > max_tokens:
            kv = tuple(tensor[:, :, -max_tokens:].contiguous() for tensor in kv)
        else:
            kv = tuple(tensor.contiguous() for tensor in kv)
        cached_latents = kv[0].shape[2] // tpf
        return DecoderOnlyDiTRollingCache(
            kv=kv,
            next_position=context_latents,
            cached_latents=cached_latents,
            max_cache_latents=cap,
            height=height,
            width=width,
        )

    @torch.no_grad()
    def step_rolling_cache(
        self,
        next_actions: Tensor,
        cache: DecoderOnlyDiTRollingCache,
        *,
        ode_steps: int = 8,
        ode_sampler: str = "heun",
        cfg_scale: float = 1.0,
        history_timestep: float = 0.0,
        autocast_ctx=nullcontext,
        initial_noise: Tensor | None = None,
        next_ram_tokens: Tensor | None = None,
    ) -> tuple[Tensor, DecoderOnlyDiTRollingCache]:
        """Denoise ``K`` future frames (``next_actions.shape[1]``) and commit to cache."""
        if self.position_encoding != "temporal_rope":
            raise ValueError(
                "Rolling KV cache requires position_encoding='temporal_rope'; "
                f"got position_encoding={self.position_encoding!r}."
            )
        batch, chunk_latents, _ = next_actions.shape
        device = next_actions.device
        dtype = cache.kv[0].dtype
        if initial_noise is not None:
            future = initial_noise.to(device=device, dtype=torch.float32)
        else:
            future = torch.randn(
                (batch, self.latent_channels, chunk_latents, cache.height, cache.width),
                device=device,
                dtype=torch.float32,
            )

        use_cfg = float(cfg_scale) != 1.0
        zero_mask = (
            torch.zeros((batch, chunk_latents), device=device, dtype=torch.float32)
            if use_cfg
            else None
        )
        pos_tensor = torch.tensor(cache.next_position, device=device, dtype=torch.long)
        ram_c = next_ram_tokens.contiguous() if next_ram_tokens is not None else None

        def velocity_fn(current_future: Tensor, t: Tensor) -> Tensor:
            current_future_c = current_future.contiguous()
            with autocast_ctx():
                v_cond = self.predict_velocity_cached(
                    current_future_c,
                    next_actions,
                    t,
                    cache.kv,
                    position=pos_tensor,
                    ram_tokens=ram_c,
                )
                if use_cfg:
                    v_uncond = self.predict_velocity_cached(
                        current_future_c,
                        next_actions,
                        t,
                        cache.kv,
                        position=pos_tensor,
                        action_mask=zero_mask,
                        ram_tokens=ram_c,
                    )
                    return (v_uncond + float(cfg_scale) * (v_cond - v_uncond)).to(dtype=current_future.dtype)
                return v_cond.to(dtype=current_future.dtype)

        pred = integrate_flow_ode(
            future,
            ode_steps=ode_steps,
            velocity_fn=velocity_fn,
            sampler=ode_sampler,
        )
        with autocast_ctx():
            next_kv = self.append_history_cached(
                pred.to(dtype=dtype).contiguous(),
                next_actions,
                cache.kv,
                position=pos_tensor,
                max_cache_latents=cache.max_cache_latents,
                history_timestep=history_timestep,
                ram_tokens=ram_c,
            )
        tpf = self._tokens_per_frame(cache.height, cache.width)
        cached_latents = next_kv[0].shape[2] // tpf
        return pred, DecoderOnlyDiTRollingCache(
            kv=next_kv,
            next_position=cache.next_position + chunk_latents,
            cached_latents=cached_latents,
            max_cache_latents=cache.max_cache_latents,
            height=cache.height,
            width=cache.width,
        )
