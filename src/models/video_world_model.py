"""Deterministic video-latent world model.

The model predicts the next latent directly from a latent history window and
the corresponding controller actions.  It removes timestep/noise conditioning
and makes the decoder residual around the last context latent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.attention import FeedForward
from diffusers.models.normalization import RMSNorm
from diffusers.models.attention_processor import Attention
from diffusers.models.modeling_utils import ModelMixin
from einops import rearrange
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

try:
    from torch.nn.attention.flex_attention import (
        BlockMask as _FlexBlockMask,
        create_block_mask as _create_flex_block_mask,
        flex_attention as _flex_attention,
    )
    _HAS_FLEX_ATTENTION = True
except Exception:  # pragma: no cover - fallback for older PyTorch
    _FlexBlockMask = Any  # type: ignore[misc, assignment]
    _create_flex_block_mask = None
    _flex_attention = None
    _HAS_FLEX_ATTENTION = False

_BLOCK_CAUSAL_MASK_CACHE: dict[tuple[int, int, str, int | None], Any] = {}
_COMPILED_FLEX_ATTENTION: Any = None


def _get_compiled_flex_attention() -> Any:
    global _COMPILED_FLEX_ATTENTION
    if _COMPILED_FLEX_ATTENTION is None and _flex_attention is not None:
        _COMPILED_FLEX_ATTENTION = torch.compile(_flex_attention)
    return _COMPILED_FLEX_ATTENTION


def _get_block_causal_mask(
    *,
    num_latents: int,
    tokens_per_latent: int,
    device: torch.device,
) -> Any | None:
    """Return a cached FlexAttention BlockMask for frame-level block-causal attention."""
    if not _HAS_FLEX_ATTENTION or _create_flex_block_mask is None:
        return None
    if device.type != "cuda" or num_latents <= 1:
        return None
    seq_len = int(num_latents) * int(tokens_per_latent)
    if seq_len < 128:
        return None
    key = (int(num_latents), int(tokens_per_latent), device.type, device.index)
    cached = _BLOCK_CAUSAL_MASK_CACHE.get(key)
    if cached is not None:
        return cached
    tpl = int(tokens_per_latent)

    def _mask_mod(b: Tensor, h: Tensor, q_idx: Tensor, kv_idx: Tensor) -> Tensor:
        return (kv_idx // tpl) <= (q_idx // tpl)

    with torch.inference_mode(False), torch.no_grad():
        block_mask = _create_flex_block_mask(
            _mask_mod,
            B=None,
            H=None,
            Q_LEN=seq_len,
            KV_LEN=seq_len,
            device=device,
        )
    _BLOCK_CAUSAL_MASK_CACHE[key] = block_mask
    return block_mask


POSITION_ENCODINGS = ("learned", "temporal_rope")
DeterministicHistoryCache = tuple[Tensor, ...]
DecoderOnlyHistoryCache = tuple[Tensor, ...]


@dataclass(frozen=True)
class DecoderOnlyRollingCache:
    """Persistent sliding-window KV cache for causal decoder-only rollout."""

    kv: DecoderOnlyHistoryCache
    next_position: int
    cached_latents: int
    max_cache_latents: int
    height: int
    width: int
    last_latent: Tensor


def _is_deterministic_history_cache(value: object) -> bool:
    return isinstance(value, tuple)


def _validate_position_encoding(value: str) -> str:
    if value not in POSITION_ENCODINGS:
        choices = ", ".join(POSITION_ENCODINGS)
        raise ValueError(f"position_encoding must be one of: {choices}")
    return value


def _compute_temporal_rope_cos_sin(
    *,
    head_dim: int,
    temporal_positions: Tensor,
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
    angles = temporal_positions.to(device=device, dtype=torch.float32).unsqueeze(1) * inv_freq.unsqueeze(0)
    cos = angles.cos().repeat_interleave(2, dim=-1).to(dtype=dtype).unsqueeze(0).unsqueeze(0)
    sin = angles.sin().repeat_interleave(2, dim=-1).to(dtype=dtype).unsqueeze(0).unsqueeze(0)
    return cos, sin


def _apply_temporal_rope(
    x: Tensor,
    temporal_positions: Tensor,
    *,
    rope_cos_sin: tuple[Tensor, Tensor] | None = None,
) -> Tensor:
    rope_dim = x.shape[-1] - (x.shape[-1] % 2)
    if rope_dim == 0:
        return x
    if rope_cos_sin is None:
        rope_cos_sin = _compute_temporal_rope_cos_sin(
            head_dim=x.shape[-1],
            temporal_positions=temporal_positions,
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


class TemporalRopeSelfAttention(nn.Module):
    """Self-attention with temporal RoPE applied to projected queries and keys."""

    def __init__(
        self,
        *,
        d_model: int,
        num_heads: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.heads = num_heads
        self.head_dim = d_model // num_heads
        self.inner_dim = d_model
        self.dropout = float(dropout)

        self.norm_q = RMSNorm(self.head_dim, eps=1e-5)
        self.norm_k = RMSNorm(self.head_dim, eps=1e-5)
        self.to_q = nn.Linear(d_model, d_model, bias=True)
        self.to_k = nn.Linear(d_model, d_model, bias=True)
        self.to_v = nn.Linear(d_model, d_model, bias=True)
        self.to_out = nn.ModuleList([nn.Linear(d_model, d_model, bias=True), nn.Dropout(dropout)])

    def _split_heads(self, x: Tensor) -> Tensor:
        batch, tokens, _ = x.shape
        return x.reshape(batch, tokens, self.heads, self.head_dim).transpose(1, 2)

    def forward(self, hidden_states: Tensor, *, temporal_positions: Tensor) -> Tensor:
        query = self.norm_q(self._split_heads(self.to_q(hidden_states)))
        key = self.norm_k(self._split_heads(self.to_k(hidden_states)))
        value = self._split_heads(self.to_v(hidden_states))
        query = _apply_temporal_rope(query, temporal_positions)
        key = _apply_temporal_rope(key, temporal_positions)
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


class DeterministicCachedCrossAttention(nn.Module):
    """Cross-attention with reusable projected history K/V."""

    def __init__(
        self,
        *,
        d_model: int,
        num_heads: int,
        dropout: float = 0.0,
        position_encoding: str = "learned",
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.heads = num_heads
        self.head_dim = d_model // num_heads
        self.inner_dim = d_model
        self.dropout = float(dropout)
        self.position_encoding = _validate_position_encoding(position_encoding)

        self.norm_q = RMSNorm(self.head_dim, eps=1e-5)
        self.norm_k = RMSNorm(self.head_dim, eps=1e-5)
        self.to_q = nn.Linear(d_model, d_model, bias=True)
        self.to_k = nn.Linear(d_model, d_model, bias=True)
        self.to_v = nn.Linear(d_model, d_model, bias=True)
        self.to_out = nn.ModuleList([nn.Linear(d_model, d_model, bias=True), nn.Dropout(dropout)])

    def _split_heads(self, x: Tensor) -> Tensor:
        batch, tokens, _ = x.shape
        return x.reshape(batch, tokens, self.heads, self.head_dim).transpose(1, 2)

    def prepare_kv(
        self,
        encoder_hidden_states: Tensor,
        *,
        key_temporal_positions: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        key = self.norm_k(self._split_heads(self.to_k(encoder_hidden_states)))
        if self.position_encoding == "temporal_rope":
            if key_temporal_positions is None:
                raise ValueError("key_temporal_positions are required for temporal_rope attention")
            key = _apply_temporal_rope(key, key_temporal_positions)
        value = self._split_heads(self.to_v(encoder_hidden_states))
        return key, value

    def forward(
        self,
        hidden_states: Tensor,
        *,
        encoder_hidden_states: Tensor | tuple[Tensor, Tensor],
        query_temporal_positions: Tensor | None = None,
        key_temporal_positions: Tensor | None = None,
    ) -> Tensor:
        query = self.norm_q(self._split_heads(self.to_q(hidden_states)))
        if self.position_encoding == "temporal_rope":
            if query_temporal_positions is None:
                raise ValueError("query_temporal_positions are required for temporal_rope attention")
            query = _apply_temporal_rope(query, query_temporal_positions)
        if isinstance(encoder_hidden_states, tuple):
            key, value = encoder_hidden_states
        else:
            key, value = self.prepare_kv(
                encoder_hidden_states,
                key_temporal_positions=key_temporal_positions,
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


class DeterministicCachedEncoderBlock(nn.Module):
    """History encoder block whose outputs are independent of the query latent."""

    def __init__(
        self,
        *,
        d_model: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        position_encoding: str = "learned",
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")

        head_dim = d_model // num_heads
        hidden_dim = int(d_model * mlp_ratio)
        self.position_encoding = _validate_position_encoding(position_encoding)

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
            if self.position_encoding == "learned"
            else DeterministicCachedCrossAttention(
                d_model=d_model,
                num_heads=num_heads,
                dropout=dropout,
                position_encoding=self.position_encoding,
            )
        )

        self.norm2 = nn.LayerNorm(d_model)
        self.action_cross_attn = Attention(
            query_dim=d_model,
            cross_attention_dim=d_model,
            heads=num_heads,
            dim_head=head_dim,
            dropout=dropout,
            bias=True,
            out_bias=True,
            qk_norm="rms_norm",
        )

        self.norm3 = nn.LayerNorm(d_model)
        self.mlp = FeedForward(d_model, inner_dim=hidden_dim, dropout=dropout)

    def forward(
        self,
        tokens: Tensor,
        *,
        action_tokens: Tensor,
        token_temporal_positions: Tensor,
    ) -> Tensor:
        h = self.norm1(tokens)
        if self.position_encoding == "temporal_rope":
            tokens = tokens + self.self_attn(
                h,
                encoder_hidden_states=h,
                query_temporal_positions=token_temporal_positions,
                key_temporal_positions=token_temporal_positions,
            )
        else:
            tokens = tokens + self.self_attn(h)

        tokens = tokens + self.action_cross_attn(
            self.norm2(tokens),
            encoder_hidden_states=action_tokens,
        )
        tokens = tokens + self.mlp(self.norm3(tokens))
        return tokens


class DeterministicCachedDecoderBlock(nn.Module):
    """Single-latent decoder block that can read cached history K/V."""

    def __init__(
        self,
        *,
        d_model: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        position_encoding: str = "learned",
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")

        head_dim = d_model // num_heads
        hidden_dim = int(d_model * mlp_ratio)
        self.position_encoding = _validate_position_encoding(position_encoding)

        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = Attention(
            query_dim=d_model,
            heads=num_heads,
            dim_head=head_dim,
            dropout=dropout,
            bias=True,
            out_bias=True,
            qk_norm="rms_norm",
        )

        self.norm2 = nn.LayerNorm(d_model)
        self.history_cross_attn = DeterministicCachedCrossAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            position_encoding=self.position_encoding,
        )

        self.norm3 = nn.LayerNorm(d_model)
        self.action_cross_attn = Attention(
            query_dim=d_model,
            cross_attention_dim=d_model,
            heads=num_heads,
            dim_head=head_dim,
            dropout=dropout,
            bias=True,
            out_bias=True,
            qk_norm="rms_norm",
        )

        self.norm4 = nn.LayerNorm(d_model)
        self.mlp = FeedForward(d_model, inner_dim=hidden_dim, dropout=dropout)

    def forward(
        self,
        tokens: Tensor,
        *,
        encoded_history: Tensor | tuple[Tensor, Tensor],
        action_tokens: Tensor,
        query_temporal_positions: Tensor,
        history_temporal_positions: Tensor | None = None,
    ) -> Tensor:
        tokens = tokens + self.self_attn(self.norm1(tokens))
        tokens = tokens + self.history_cross_attn(
            self.norm2(tokens),
            encoder_hidden_states=encoded_history,
            query_temporal_positions=query_temporal_positions,
            key_temporal_positions=history_temporal_positions,
        )
        tokens = tokens + self.action_cross_attn(
            self.norm3(tokens),
            encoder_hidden_states=action_tokens,
        )
        tokens = tokens + self.mlp(self.norm4(tokens))
        return tokens

    def prepare_history_cache(
        self,
        encoded_history: Tensor,
        *,
        history_temporal_positions: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        return self.history_cross_attn.prepare_kv(
            encoded_history,
            key_temporal_positions=history_temporal_positions,
        )


class DecoderOnlyCausalSelfAttention(nn.Module):
    """Causal self-attention with optional reusable past K/V."""

    def __init__(
        self,
        *,
        d_model: int,
        num_heads: int,
        dropout: float = 0.0,
        position_encoding: str = "learned",
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.heads = num_heads
        self.head_dim = d_model // num_heads
        self.inner_dim = d_model
        self.dropout = float(dropout)
        self.position_encoding = _validate_position_encoding(position_encoding)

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
        temporal_positions: Tensor,
        attention_mask: Tensor | None = None,
        block_mask: Any | None = None,
        rope_cos_sin: tuple[Tensor, Tensor] | None = None,
        past_key_value: tuple[Tensor, Tensor] | None = None,
        use_cache: bool = False,
    ) -> Tensor | tuple[Tensor, tuple[Tensor, Tensor]]:
        query = self.norm_q(self._split_heads(self.to_q(hidden_states)))
        key = self.norm_k(self._split_heads(self.to_k(hidden_states)))
        value = self._split_heads(self.to_v(hidden_states))
        if self.position_encoding == "temporal_rope":
            query = _apply_temporal_rope(query, temporal_positions, rope_cos_sin=rope_cos_sin)
            key = _apply_temporal_rope(key, temporal_positions, rope_cos_sin=rope_cos_sin)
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
                hidden_states = _flex_attention(query, key, value, block_mask=block_mask)
            else:
                hidden_states = _get_compiled_flex_attention()(query, key, value, block_mask=block_mask)
        else:
            hidden_states = F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=attention_mask,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=False,
            )
        batch = hidden_states.shape[0]
        hidden_states = hidden_states.transpose(1, 2).reshape(batch, -1, self.inner_dim)
        hidden_states = self.to_out[0](hidden_states)
        hidden_states = self.to_out[1](hidden_states)
        if use_cache:
            return hidden_states, present
        return hidden_states


class DecoderOnlyBlock(nn.Module):
    """Causal decoder-only block for deterministic latent prediction."""

    def __init__(
        self,
        *,
        d_model: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        position_encoding: str = "learned",
    ) -> None:
        super().__init__()
        hidden_dim = int(d_model * mlp_ratio)
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = DecoderOnlyCausalSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            position_encoding=position_encoding,
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = FeedForward(d_model, inner_dim=hidden_dim, dropout=dropout)

    def forward(
        self,
        tokens: Tensor,
        *,
        temporal_positions: Tensor,
        attention_mask: Tensor | None = None,
        block_mask: Any | None = None,
        rope_cos_sin: tuple[Tensor, Tensor] | None = None,
        past_key_value: tuple[Tensor, Tensor] | None = None,
        use_cache: bool = False,
    ) -> Tensor | tuple[Tensor, tuple[Tensor, Tensor]]:
        attn_out = self.self_attn(
            self.norm1(tokens),
            temporal_positions=temporal_positions,
            attention_mask=attention_mask,
            block_mask=block_mask,
            rope_cos_sin=rope_cos_sin,
            past_key_value=past_key_value,
            use_cache=use_cache,
        )
        present: tuple[Tensor, Tensor] | None = None
        if use_cache:
            attn_update, present = attn_out
        else:
            attn_update = attn_out
        tokens = tokens + attn_update
        tokens = tokens + self.mlp(self.norm2(tokens))
        if use_cache:
            return tokens, present
        return tokens


class DeterministicUnifiedBlock(nn.Module):
    """Full-attention block over history tokens plus the next-latent query."""

    def __init__(
        self,
        *,
        d_model: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        position_encoding: str = "learned",
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")

        head_dim = d_model // num_heads
        hidden_dim = int(d_model * mlp_ratio)
        self.position_encoding = _validate_position_encoding(position_encoding)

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
            if self.position_encoding == "learned"
            else TemporalRopeSelfAttention(
                d_model=d_model,
                num_heads=num_heads,
                dropout=dropout,
            )
        )

        self.norm2 = nn.LayerNorm(d_model)
        self.action_cross_attn = Attention(
            query_dim=d_model,
            cross_attention_dim=d_model,
            heads=num_heads,
            dim_head=head_dim,
            dropout=dropout,
            bias=True,
            out_bias=True,
            qk_norm="rms_norm",
        )

        self.norm3 = nn.LayerNorm(d_model)
        self.mlp = FeedForward(d_model, inner_dim=hidden_dim, dropout=dropout)

    def forward(
        self,
        tokens: Tensor,
        *,
        action_tokens: Tensor,
        token_temporal_positions: Tensor | None = None,
    ) -> Tensor:
        h = self.norm1(tokens)
        if self.position_encoding == "temporal_rope":
            if token_temporal_positions is None:
                raise ValueError("token_temporal_positions are required for temporal_rope attention")
            tokens = tokens + self.self_attn(
                h,
                temporal_positions=token_temporal_positions,
            )
        else:
            tokens = tokens + self.self_attn(h)

        action_update = self.action_cross_attn(
            self.norm2(tokens),
            encoder_hidden_states=action_tokens,
        )
        tokens = tokens + action_update

        tokens = tokens + self.mlp(self.norm3(tokens))
        return tokens


class VideoLatentDeterministicWorldModel(ModelMixin, ConfigMixin):
    """Deterministic full-attention next-latent predictor.

    This model concatenates clean history tokens with a one-latent query
    initialized from the last context latent, then processes all tokens through
    a unified self-attention stack.  It is conceptually simple but has quadratic
    attention cost in ``context_latents * latent_height * latent_width``.
    """

    @register_to_config
    def __init__(
        self,
        *,
        latent_channels: int,
        num_actions: int,
        action_frame_count: int,
        action_dim: int = 32,
        action_values: list[int] | None = None,
        d_model: int = 384,
        num_layers: int = 8,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        max_latents: int = 256,
        residual_prediction: bool = True,
        position_encoding: str = "learned",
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

        self.latent_channels = latent_channels
        self.num_actions = num_actions
        self.action_frame_count = action_frame_count
        self.max_latents = max_latents
        self.d_model = d_model
        self.num_heads = num_heads
        self.residual_prediction = bool(residual_prediction)
        self.position_encoding = _validate_position_encoding(position_encoding)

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

        self.spatial_coord_proj = nn.Linear(2, d_model)
        self.temporal_pos = nn.Parameter(torch.zeros(1, max_latents, d_model))
        self.blocks = nn.ModuleList(
            [
                DeterministicUnifiedBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    position_encoding=self.position_encoding,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)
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
        start_latent: int,
        num_latents: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        if start_latent < 0 or start_latent + num_latents > self.max_latents:
            raise ValueError(
                f"Requested temporal positions [{start_latent}:{start_latent + num_latents}) "
                f"but max_latents={self.max_latents}"
            )
        spatial_coords = self._spatial_coords(height, width, device=device, dtype=dtype)
        spatial = self.spatial_coord_proj(spatial_coords)
        if self.position_encoding == "temporal_rope":
            return spatial.unsqueeze(0).unsqueeze(2).expand(-1, -1, num_latents, -1).reshape(
                1,
                height * width * num_latents,
                self.d_model,
            )
        temporal = self.temporal_pos[:, start_latent : start_latent + num_latents].to(dtype=dtype)
        positional = spatial.unsqueeze(0).unsqueeze(2) + temporal.unsqueeze(1)
        return rearrange(positional, "b n t d -> b (n t) d")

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

    def _encode_actions(self, actions: Tensor, *, start_latent: int, dtype: torch.dtype) -> Tensor:
        if actions.dtype != torch.long:
            actions = actions.long()
        bits = self.action_bit_lut[actions].to(dtype=dtype)
        action_emb = self.action_mlp(bits)
        action_emb = action_emb + self.action_frame_pos.to(dtype=dtype)
        action_emb = rearrange(action_emb, "b t f d -> b t (f d)")
        action_tokens = self.action_to_model(action_emb)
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

    def forward(
        self,
        latents: Tensor,
        actions: Tensor,
    ) -> Tensor:
        if latents.ndim != 5:
            raise ValueError(f"Expected latents (B, C, T, H, W), got {tuple(latents.shape)}")
        if actions.ndim != 3:
            raise ValueError(f"Expected actions (B, T, action_frame_count), got {tuple(actions.shape)}")
        batch, channels, total_latents, height, width = latents.shape
        if channels != self.latent_channels:
            raise ValueError(f"Expected {self.latent_channels} latent channels, got {channels}")
        if total_latents < 2:
            raise ValueError(
                f"Unified deterministic world model expects at least one history latent and one future latent, got {total_latents}"
            )
        if total_latents > self.max_latents:
            raise ValueError(f"total_latents ({total_latents}) exceeds max_latents ({self.max_latents})")
        if actions.shape != (batch, total_latents, self.action_frame_count):
            raise ValueError(
                f"actions must be (B={batch}, T={total_latents}, "
                f"action_frame_count={self.action_frame_count}), got {tuple(actions.shape)}"
            )

        self._validate_actions(actions)

        tokens = rearrange(latents, "b c t h w -> b (h w t) c")
        tokens = self.input_proj(tokens)
        tokens = tokens + self._positional_encoding(
            height,
            width,
            start_latent=0,
            num_latents=total_latents,
            device=latents.device,
            dtype=tokens.dtype,
        )
        action_tokens = self._encode_actions(actions, start_latent=0, dtype=tokens.dtype)
        token_temporal_positions = self._token_temporal_positions(
            height,
            width,
            start_latent=0,
            num_latents=total_latents,
            device=latents.device,
        )
        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                tokens = _grad_checkpoint(
                    block,
                    tokens,
                    action_tokens=action_tokens,
                    token_temporal_positions=token_temporal_positions,
                    use_reentrant=False,
                )
            else:
                tokens = block(
                    tokens,
                    action_tokens=action_tokens,
                    token_temporal_positions=token_temporal_positions,
                )

        delta = self.output_proj(self.final_norm(tokens))
        delta = rearrange(delta, "b (h w t) c -> b c t h w", h=height, w=width, t=total_latents)
        delta = delta[:, :, -1:]
        previous_latent = latents[:, :, -2:-1]
        if self.residual_prediction:
            return previous_latent + delta
        return delta


class VideoLatentDeterministicWorldModelCached(ModelMixin, ConfigMixin):
    """Deterministic encoder-decoder next-latent predictor with cached history K/V."""

    @register_to_config
    def __init__(
        self,
        *,
        latent_channels: int,
        num_actions: int,
        action_frame_count: int,
        action_dim: int = 32,
        action_values: list[int] | None = None,
        d_model: int = 384,
        num_encoder_layers: int = 4,
        num_decoder_layers: int = 4,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        max_latents: int = 256,
        residual_prediction: bool = True,
        position_encoding: str = "learned",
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
        if num_encoder_layers <= 0:
            raise ValueError("num_encoder_layers must be positive")
        if num_decoder_layers <= 0:
            raise ValueError("num_decoder_layers must be positive")

        self.latent_channels = latent_channels
        self.num_actions = num_actions
        self.action_frame_count = action_frame_count
        self.max_latents = max_latents
        self.d_model = d_model
        self.num_heads = num_heads
        self.residual_prediction = bool(residual_prediction)
        self.position_encoding = _validate_position_encoding(position_encoding)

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

        self.spatial_coord_proj = nn.Linear(2, d_model)
        self.temporal_pos = nn.Parameter(torch.zeros(1, max_latents, d_model))
        self.encoder_blocks = nn.ModuleList(
            [
                DeterministicCachedEncoderBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    position_encoding=self.position_encoding,
                )
                for _ in range(num_encoder_layers)
            ]
        )
        self.decoder_blocks = nn.ModuleList(
            [
                DeterministicCachedDecoderBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    position_encoding=self.position_encoding,
                )
                for _ in range(num_decoder_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)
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
        start_latent: int,
        num_latents: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        if start_latent < 0 or start_latent + num_latents > self.max_latents:
            raise ValueError(
                f"Requested temporal positions [{start_latent}:{start_latent + num_latents}) "
                f"but max_latents={self.max_latents}"
            )
        spatial_coords = self._spatial_coords(height, width, device=device, dtype=dtype)
        spatial = self.spatial_coord_proj(spatial_coords)
        if self.position_encoding == "temporal_rope":
            return spatial.unsqueeze(0).unsqueeze(2).expand(-1, -1, num_latents, -1).reshape(
                1,
                height * width * num_latents,
                self.d_model,
            )
        temporal = self.temporal_pos[:, start_latent : start_latent + num_latents].to(dtype=dtype)
        positional = spatial.unsqueeze(0).unsqueeze(2) + temporal.unsqueeze(1)
        return rearrange(positional, "b n t d -> b (n t) d")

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

    def _encode_actions(self, actions: Tensor, *, start_latent: int, dtype: torch.dtype) -> Tensor:
        if actions.dtype != torch.long:
            actions = actions.long()
        bits = self.action_bit_lut[actions].to(dtype=dtype)
        action_emb = self.action_mlp(bits)
        action_emb = action_emb + self.action_frame_pos.to(dtype=dtype)
        action_emb = rearrange(action_emb, "b t f d -> b t (f d)")
        action_tokens = self.action_to_model(action_emb)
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

    def encode_history(self, history_latents: Tensor, history_actions: Tensor) -> Tensor:
        if history_latents.ndim != 5:
            raise ValueError(
                f"Expected history_latents (B, C, T, H, W), got {tuple(history_latents.shape)}"
            )
        batch, channels, context_latents, height, width = history_latents.shape
        if channels != self.latent_channels:
            raise ValueError(f"Expected {self.latent_channels} latent channels, got {channels}")
        if context_latents < 1:
            raise ValueError("history_latents must contain at least one latent")
        if context_latents + 1 > self.max_latents:
            raise ValueError(f"context_latents + future ({context_latents + 1}) exceeds max_latents ({self.max_latents})")
        if history_actions.shape != (batch, context_latents, self.action_frame_count):
            raise ValueError(
                f"history_actions must be (B={batch}, context_latents={context_latents}, "
                f"action_frame_count={self.action_frame_count}), got {tuple(history_actions.shape)}"
            )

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
        for block in self.encoder_blocks:
            if self.gradient_checkpointing and self.training:
                tokens = _grad_checkpoint(
                    block,
                    tokens,
                    action_tokens=action_tokens,
                    token_temporal_positions=history_temporal_positions,
                    use_reentrant=False,
                )
            else:
                tokens = block(
                    tokens,
                    action_tokens=action_tokens,
                    token_temporal_positions=history_temporal_positions,
                )
        return tokens

    def prepare_decode_cache(
        self,
        encoded_history: Tensor,
        *,
        height: int | None = None,
        width: int | None = None,
    ) -> DeterministicHistoryCache:
        if self.position_encoding == "temporal_rope":
            if height is None or width is None:
                raise ValueError("height and width are required to prepare a temporal_rope decode cache")
            context_latents = self._infer_context_latents_from_history(
                encoded_history,
                batch_size=encoded_history.shape[0],
                height=height,
                width=width,
            )
            history_temporal_positions = self._token_temporal_positions(
                height,
                width,
                start_latent=0,
                num_latents=context_latents,
                device=encoded_history.device,
            )
        else:
            history_temporal_positions = None
        block_cache: list[Tensor] = [encoded_history]
        for block in self.decoder_blocks:
            key, value = block.prepare_history_cache(
                encoded_history,
                history_temporal_positions=history_temporal_positions,
            )
            block_cache.extend((key, value))
        return tuple(block_cache)

    def decode_next(
        self,
        previous_latent: Tensor,
        actions: Tensor,
        encoded_history: Tensor | DeterministicHistoryCache,
    ) -> Tensor:
        if previous_latent.ndim != 5:
            raise ValueError(
                f"Expected previous_latent (B, C, 1, H, W), got {tuple(previous_latent.shape)}"
            )
        batch, channels, future_latents, height, width = previous_latent.shape
        if channels != self.latent_channels:
            raise ValueError(f"Expected {self.latent_channels} latent channels, got {channels}")
        if future_latents != 1:
            raise ValueError(f"Expected exactly one previous latent, got {future_latents}")
        if _is_deterministic_history_cache(encoded_history):
            expected_cache_tensors = 1 + 2 * len(self.decoder_blocks)
            if len(encoded_history) != expected_cache_tensors:
                raise ValueError(
                    f"Expected decode cache with {expected_cache_tensors} tensors, got {len(encoded_history)}"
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
                f"action_frame_count={self.action_frame_count}), got {tuple(actions.shape)}"
            )
        if total_latents > self.max_latents:
            raise ValueError(f"total_latents ({total_latents}) exceeds max_latents ({self.max_latents})")

        self._validate_actions(actions)

        tokens = rearrange(previous_latent, "b c t h w -> b (h w t) c")
        tokens = self.input_proj(tokens)
        tokens = tokens + self._positional_encoding(
            height,
            width,
            start_latent=context_latents,
            num_latents=1,
            device=previous_latent.device,
            dtype=tokens.dtype,
        )
        action_tokens = self._encode_actions(actions, start_latent=0, dtype=tokens.dtype)
        future_temporal_positions = self._token_temporal_positions(
            height,
            width,
            start_latent=context_latents,
            num_latents=1,
            device=previous_latent.device,
        )
        history_temporal_positions = (
            None
            if _is_deterministic_history_cache(encoded_history)
            else self._token_temporal_positions(
                height,
                width,
                start_latent=0,
                num_latents=context_latents,
                device=previous_latent.device,
            )
        )

        encoded_history_tokens = encoded_history_tokens.to(dtype=tokens.dtype)
        for block_idx, block in enumerate(self.decoder_blocks):
            block_history: Tensor | tuple[Tensor, Tensor]
            if _is_deterministic_history_cache(encoded_history):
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
                    query_temporal_positions=future_temporal_positions,
                    history_temporal_positions=history_temporal_positions,
                    use_reentrant=False,
                )
            else:
                tokens = block(
                    tokens,
                    encoded_history=block_history,
                    action_tokens=action_tokens,
                    query_temporal_positions=future_temporal_positions,
                    history_temporal_positions=history_temporal_positions,
                )

        delta = self.output_proj(self.final_norm(tokens))
        delta = rearrange(delta, "b (h w t) c -> b c t h w", h=height, w=width, t=1)
        if self.residual_prediction:
            return previous_latent + delta
        return delta

    def forward(self, latents: Tensor, actions: Tensor) -> Tensor:
        if latents.ndim != 5:
            raise ValueError(f"Expected latents (B, C, T, H, W), got {tuple(latents.shape)}")
        if actions.ndim != 3:
            raise ValueError(f"Expected actions (B, T, action_frame_count), got {tuple(actions.shape)}")
        batch, channels, total_latents, _, _ = latents.shape
        if channels != self.latent_channels:
            raise ValueError(f"Expected {self.latent_channels} latent channels, got {channels}")
        if total_latents < 2:
            raise ValueError(
                f"Cached deterministic world model expects at least one history latent and one future latent, got {total_latents}"
            )
        if total_latents > self.max_latents:
            raise ValueError(f"total_latents ({total_latents}) exceeds max_latents ({self.max_latents})")
        if actions.shape != (batch, total_latents, self.action_frame_count):
            raise ValueError(
                f"actions must be (B={batch}, T={total_latents}, "
                f"action_frame_count={self.action_frame_count}), got {tuple(actions.shape)}"
            )

        context_latents = total_latents - 1
        encoded_history = self.encode_history(latents[:, :, :-1], actions[:, :-1])
        return self.decode_next(
            latents[:, :, context_latents - 1:context_latents],
            actions,
            encoded_history,
        )


class VideoLatentDeterministicWorldModelDecoderOnly(ModelMixin, ConfigMixin):
    """Deterministic causal decoder-only next-latent predictor with K/V cache."""

    @register_to_config
    def __init__(
        self,
        *,
        latent_channels: int,
        num_actions: int,
        action_frame_count: int,
        action_dim: int = 32,
        action_values: list[int] | None = None,
        d_model: int = 384,
        num_layers: int = 8,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        max_latents: int = 256,
        residual_prediction: bool = True,
        position_encoding: str = "learned",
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

        self.latent_channels = latent_channels
        self.num_actions = num_actions
        self.action_frame_count = action_frame_count
        self.max_latents = max_latents
        self.d_model = d_model
        self.num_heads = num_heads
        self.residual_prediction = bool(residual_prediction)
        self.position_encoding = _validate_position_encoding(position_encoding)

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
        self.spatial_coord_proj = nn.Linear(2, d_model)
        self.temporal_pos: nn.Parameter | None = (
            nn.Parameter(torch.zeros(1, max_latents, d_model))
            if self.position_encoding == "learned"
            else None
        )

        self.blocks = nn.ModuleList(
            [
                DecoderOnlyBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    position_encoding=self.position_encoding,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.gradient_checkpointing = False

    def set_gradient_checkpointing(self, enabled: bool = True) -> None:
        self.gradient_checkpointing = bool(enabled)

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
        if self.position_encoding == "temporal_rope":
            state_dict.pop(f"{prefix}temporal_pos", None)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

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
    ) -> Tensor:
        if not isinstance(start_latent, Tensor) and start_latent < 0:
            raise ValueError(f"start_latent must be non-negative, got {start_latent}")
        spatial_coords = self._spatial_coords(height, width, device=device, dtype=dtype)
        spatial = self.spatial_coord_proj(spatial_coords)
        if self.position_encoding == "temporal_rope":
            return spatial.unsqueeze(0).unsqueeze(1).expand(-1, num_latents, -1, -1).reshape(
                1,
                num_latents * height * width,
                self.d_model,
            )
        start_int = int(start_latent.item()) if isinstance(start_latent, Tensor) else int(start_latent)
        if start_int < 0 or start_int + num_latents > self.max_latents:
            raise ValueError(
                f"Requested temporal positions [{start_int}:{start_int + num_latents}) "
                f"but max_latents={self.max_latents}"
            )
        assert self.temporal_pos is not None
        temporal = self.temporal_pos[:, start_int : start_int + num_latents].to(dtype=dtype)
        positional = temporal.unsqueeze(2) + spatial.unsqueeze(0).unsqueeze(1)
        return rearrange(positional, "b t n d -> b (t n) d")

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
        return frame_positions.repeat_interleave(height * width)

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

    def _encode_actions(self, actions: Tensor, *, start_latent: int | Tensor, dtype: torch.dtype) -> Tensor:
        if actions.dtype != torch.long:
            actions = actions.long()
        bits = self.action_bit_lut[actions].to(dtype=dtype)
        action_emb = self.action_mlp(bits)
        action_emb = action_emb + self.action_frame_pos.to(dtype=dtype)
        action_emb = rearrange(action_emb, "b t f d -> b t (f d)")
        action_tokens = self.action_to_model(action_emb)
        if self.position_encoding == "temporal_rope":
            return action_tokens
        start_int = int(start_latent.item()) if isinstance(start_latent, Tensor) else int(start_latent)
        if start_int < 0 or start_int + actions.shape[1] > self.max_latents:
            raise ValueError(
                f"Requested action temporal positions [{start_int}:{start_int + actions.shape[1]}) "
                f"but max_latents={self.max_latents}"
            )
        assert self.temporal_pos is not None
        temporal = self.temporal_pos[:, start_int : start_int + actions.shape[1]].to(dtype=dtype)
        return action_tokens + temporal

    def _add_action_tokens(self, tokens: Tensor, action_tokens: Tensor, *, height: int, width: int) -> Tensor:
        action_grid = action_tokens.unsqueeze(2).expand(-1, -1, height * width, -1)
        action_grid = rearrange(action_grid, "b t n d -> b (t n) d")
        return tokens + action_grid

    def _validate_actions(self, actions: Tensor) -> None:
        if torch.compiler.is_compiling():
            return
        if torch.any(actions < 0) or torch.any(actions >= self.num_actions):
            raise ValueError(
                f"Action IDs must be in [0, {self.num_actions - 1}] "
                f"but got min={int(actions.min())}, max={int(actions.max())}"
            )

    def _causal_attention_masks(
        self,
        *,
        num_latents: int,
        height: int,
        width: int,
        temporal_positions: Tensor,
        dtype: torch.dtype,
    ) -> tuple[Tensor | None, Any | None]:
        """Return ``(dense_attention_mask, flex_block_mask)`` choosing the fastest backend."""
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
                tokens_per_latent=height * width,
                device=temporal_positions.device,
            )
            if block_mask is not None:
                return None, block_mask
        return self._temporal_causal_mask(temporal_positions, dtype=dtype), None

    def _tokens_from_latents(
        self,
        latents: Tensor,
        actions: Tensor,
        *,
        start_latent: int | Tensor,
    ) -> Tensor:
        _, _, num_latents, height, width = latents.shape
        tokens = rearrange(latents, "b c t h w -> b (t h w) c")
        tokens = self.input_proj(tokens)
        tokens = tokens + self._positional_encoding(
            height,
            width,
            start_latent=start_latent,
            num_latents=num_latents,
            device=latents.device,
            dtype=tokens.dtype,
        )
        action_tokens = self._encode_actions(actions, start_latent=start_latent, dtype=tokens.dtype)
        return self._add_action_tokens(tokens, action_tokens, height=height, width=width)

    def encode_history(self, history_latents: Tensor, history_actions: Tensor) -> DecoderOnlyHistoryCache:
        if history_latents.ndim != 5:
            raise ValueError(
                f"Expected history_latents (B, C, T, H, W), got {tuple(history_latents.shape)}"
            )
        batch, channels, context_latents, height, width = history_latents.shape
        if channels != self.latent_channels:
            raise ValueError(f"Expected {self.latent_channels} latent channels, got {channels}")
        if context_latents < 1:
            raise ValueError("history_latents must contain at least one latent")
        if context_latents + 1 > self.max_latents:
            raise ValueError(f"context_latents + future ({context_latents + 1}) exceeds max_latents ({self.max_latents})")
        if history_actions.shape != (batch, context_latents, self.action_frame_count):
            raise ValueError(
                f"history_actions must be (B={batch}, context_latents={context_latents}, "
                f"action_frame_count={self.action_frame_count}), got {tuple(history_actions.shape)}"
            )
        self._validate_actions(history_actions)

        tokens = self._tokens_from_latents(history_latents, history_actions, start_latent=0)
        temporal_positions = self._token_temporal_positions(
            height,
            width,
            start_latent=0,
            num_latents=context_latents,
            device=history_latents.device,
        )
        rope_cos_sin = (
            _compute_temporal_rope_cos_sin(
                head_dim=self.d_model // self.num_heads,
                temporal_positions=temporal_positions,
                device=history_latents.device,
                dtype=tokens.dtype,
            )
            if self.position_encoding == "temporal_rope"
            else None
        )
        attention_mask, block_mask = self._causal_attention_masks(
            num_latents=context_latents,
            height=height,
            width=width,
            temporal_positions=temporal_positions,
            dtype=tokens.dtype,
        )
        cache: list[Tensor] = []
        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                def _run_block(
                    blk: DecoderOnlyBlock,
                    tok: Tensor,
                    tpos: Tensor,
                ) -> tuple[Tensor, Tensor, Tensor]:
                    out, (pk, pv) = blk(
                        tok,
                        temporal_positions=tpos,
                        attention_mask=attention_mask,
                        block_mask=block_mask,
                        rope_cos_sin=rope_cos_sin,
                        use_cache=True,
                    )
                    return out, pk, pv

                tokens, present_k, present_v = _grad_checkpoint(
                    _run_block,
                    block,
                    tokens,
                    temporal_positions,
                    use_reentrant=False,
                )
                cache.extend((present_k, present_v))
            else:
                block_out = block(
                    tokens,
                    temporal_positions=temporal_positions,
                    attention_mask=attention_mask,
                    block_mask=block_mask,
                    rope_cos_sin=rope_cos_sin,
                    use_cache=True,
                )
                tokens, present = block_out
                cache.extend(present)
        return tuple(cache)

    def decode_next_cached(
        self,
        previous_latent: Tensor,
        next_action: Tensor,
        history_cache: DecoderOnlyHistoryCache,
        *,
        position: int | Tensor,
    ) -> Tensor:
        """Predict one next latent at arbitrary RoPE ``position`` using cached K/V."""
        if previous_latent.ndim != 5 or previous_latent.shape[2] != 1:
            raise ValueError(
                f"Expected previous_latent (B, C, 1, H, W), got {tuple(previous_latent.shape)}"
            )
        batch, channels, _, height, width = previous_latent.shape
        if channels != self.latent_channels:
            raise ValueError(f"Expected {self.latent_channels} latent channels, got {channels}")
        if next_action.shape != (batch, 1, self.action_frame_count):
            raise ValueError(
                f"next_action must be (B={batch}, 1, action_frame_count={self.action_frame_count}), "
                f"got {tuple(next_action.shape)}"
            )
        expected_cache_tensors = 2 * len(self.blocks)
        if len(history_cache) != expected_cache_tensors:
            raise ValueError(
                f"Expected history cache with {expected_cache_tensors} tensors, got {len(history_cache)}"
            )
        self._validate_actions(next_action)

        tokens = self._tokens_from_latents(
            previous_latent,
            next_action,
            start_latent=position,
        )
        temporal_positions = self._token_temporal_positions(
            height,
            width,
            start_latent=position,
            num_latents=1,
            device=previous_latent.device,
        )
        rope_cos_sin = (
            _compute_temporal_rope_cos_sin(
                head_dim=self.d_model // self.num_heads,
                temporal_positions=temporal_positions,
                device=previous_latent.device,
                dtype=tokens.dtype,
            )
            if self.position_encoding == "temporal_rope"
            else None
        )
        for block_idx, block in enumerate(self.blocks):
            cache_offset = 2 * block_idx
            past = (history_cache[cache_offset], history_cache[cache_offset + 1])
            tokens = block(
                tokens,
                temporal_positions=temporal_positions,
                rope_cos_sin=rope_cos_sin,
                past_key_value=past,
            )

        delta = self.output_proj(self.final_norm(tokens))
        delta = rearrange(delta, "b (t h w) c -> b c t h w", t=1, h=height, w=width).contiguous()
        if self.residual_prediction:
            return (previous_latent + delta).contiguous()
        return delta

    def append_history_cached(
        self,
        new_latent: Tensor,
        new_action: Tensor,
        history_cache: DecoderOnlyHistoryCache,
        *,
        position: int | Tensor,
        max_cache_latents: int,
    ) -> DecoderOnlyHistoryCache:
        """Append one real/predicted history latent to the rolling K/V cache."""
        if new_latent.ndim != 5 or new_latent.shape[2] != 1:
            raise ValueError(
                f"Expected new_latent (B, C, 1, H, W), got {tuple(new_latent.shape)}"
            )
        batch, channels, _, height, width = new_latent.shape
        if channels != self.latent_channels:
            raise ValueError(f"Expected {self.latent_channels} latent channels, got {channels}")
        if new_action.shape != (batch, 1, self.action_frame_count):
            raise ValueError(
                f"new_action must be (B={batch}, 1, action_frame_count={self.action_frame_count}), "
                f"got {tuple(new_action.shape)}"
            )
        if max_cache_latents < 1:
            raise ValueError("max_cache_latents must be >= 1")
        self._validate_actions(new_action)

        tokens = self._tokens_from_latents(
            new_latent,
            new_action,
            start_latent=position,
        )
        temporal_positions = self._token_temporal_positions(
            height,
            width,
            start_latent=position,
            num_latents=1,
            device=new_latent.device,
        )
        rope_cos_sin = (
            _compute_temporal_rope_cos_sin(
                head_dim=self.d_model // self.num_heads,
                temporal_positions=temporal_positions,
                device=new_latent.device,
                dtype=tokens.dtype,
            )
            if self.position_encoding == "temporal_rope"
            else None
        )
        max_tokens = max_cache_latents * height * width
        next_cache: list[Tensor] = []
        for block_idx, block in enumerate(self.blocks):
            cache_offset = 2 * block_idx
            past = (history_cache[cache_offset], history_cache[cache_offset + 1])
            tokens, (present_k, present_v) = block(
                tokens,
                temporal_positions=temporal_positions,
                rope_cos_sin=rope_cos_sin,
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
    ) -> DecoderOnlyRollingCache:
        """Prefill a persistent rolling KV cache from a seed context window."""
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
        if cap > self.max_latents - 1:
            raise ValueError(
                f"max_cache_latents ({cap}) must be <= max_latents - 1 ({self.max_latents - 1})"
            )
        kv = self.encode_history(history_latents, history_actions)
        max_tokens = cap * height * width
        if kv[0].shape[2] > max_tokens:
            kv = tuple(tensor[:, :, -max_tokens:].contiguous() for tensor in kv)
        else:
            kv = tuple(tensor.contiguous() for tensor in kv)
        cached_latents = kv[0].shape[2] // (height * width)
        return DecoderOnlyRollingCache(
            kv=kv,
            next_position=context_latents,
            cached_latents=cached_latents,
            max_cache_latents=cap,
            height=height,
            width=width,
            last_latent=history_latents[:, :, -1:].contiguous(),
        )

    def step_rolling_cache(
        self,
        next_action: Tensor,
        cache: DecoderOnlyRollingCache,
    ) -> tuple[Tensor, DecoderOnlyRollingCache]:
        """Predict one latent and commit it into the rolling KV cache in O(window) work."""
        if self.position_encoding != "temporal_rope":
            raise ValueError(
                "Rolling KV cache requires position_encoding='temporal_rope'; "
                f"got position_encoding={self.position_encoding!r}."
            )
        pos_tensor = torch.tensor(cache.next_position, device=next_action.device, dtype=torch.long)
        pred = self.decode_next_cached(
            cache.last_latent,
            next_action,
            cache.kv,
            position=pos_tensor,
        )
        next_kv = self.append_history_cached(
            pred,
            next_action,
            cache.kv,
            position=pos_tensor,
            max_cache_latents=cache.max_cache_latents,
        )
        cached_latents = next_kv[0].shape[2] // (cache.height * cache.width)
        return pred, DecoderOnlyRollingCache(
            kv=next_kv,
            next_position=cache.next_position + 1,
            cached_latents=cached_latents,
            max_cache_latents=cache.max_cache_latents,
            height=cache.height,
            width=cache.width,
            last_latent=pred,
        )

    def decode_next(
        self,
        previous_latent: Tensor,
        actions: Tensor,
        history_cache: DecoderOnlyHistoryCache,
    ) -> Tensor:
        if previous_latent.ndim != 5:
            raise ValueError(
                f"Expected previous_latent (B, C, 1, H, W), got {tuple(previous_latent.shape)}"
            )
        batch, channels, future_latents, height, width = previous_latent.shape
        if channels != self.latent_channels:
            raise ValueError(f"Expected {self.latent_channels} latent channels, got {channels}")
        if future_latents != 1:
            raise ValueError(f"Expected exactly one previous latent, got {future_latents}")
        expected_cache_tensors = 2 * len(self.blocks)
        if len(history_cache) != expected_cache_tensors:
            raise ValueError(f"Expected history cache with {expected_cache_tensors} tensors, got {len(history_cache)}")
        first_key = history_cache[0]
        history_tokens = first_key.shape[2]
        tokens_per_latent = height * width
        if history_tokens % tokens_per_latent != 0:
            raise ValueError(
                f"history cache token count {history_tokens} is not divisible by spatial size {tokens_per_latent}"
            )
        context_latents = history_tokens // tokens_per_latent
        total_latents = context_latents + 1
        if actions.shape != (batch, total_latents, self.action_frame_count):
            raise ValueError(
                f"actions must be (B={batch}, context+future={total_latents}, "
                f"action_frame_count={self.action_frame_count}), got {tuple(actions.shape)}"
            )
        if total_latents > self.max_latents:
            raise ValueError(f"total_latents ({total_latents}) exceeds max_latents ({self.max_latents})")
        return self.decode_next_cached(
            previous_latent,
            actions[:, -1:],
            history_cache,
            position=context_latents,
        )

    def _forward_cached_rollout(
        self,
        seed_latents: Tensor,
        actions: Tensor,
        *,
        rollout_latents: int,
    ) -> Tensor:
        """Differentiable KV-cached closed-loop rollout in a single DDP-safe forward."""
        if rollout_latents < 1:
            raise ValueError(f"rollout_latents must be >= 1, got {rollout_latents}")
        if self.position_encoding != "temporal_rope":
            raise ValueError(
                "Cached multi-step rollout requires position_encoding='temporal_rope'; "
                f"got {self.position_encoding!r}"
            )
        if seed_latents.ndim != 5:
            raise ValueError(f"Expected seed_latents (B, C, T, H, W), got {tuple(seed_latents.shape)}")
        if actions.ndim != 3:
            raise ValueError(f"Expected actions (B, T, action_frame_count), got {tuple(actions.shape)}")
        batch, channels, context_latents, _, _ = seed_latents.shape
        if channels != self.latent_channels:
            raise ValueError(f"Expected {self.latent_channels} latent channels, got {channels}")
        if context_latents < 1:
            raise ValueError("seed_latents must contain at least one context latent")
        if context_latents + 1 > self.max_latents:
            raise ValueError(
                f"context_latents + 1 ({context_latents + 1}) exceeds max_latents ({self.max_latents})"
            )
        expected_actions = context_latents + rollout_latents
        if actions.shape != (batch, expected_actions, self.action_frame_count):
            raise ValueError(
                f"actions must be (B={batch}, T={expected_actions}, "
                f"action_frame_count={self.action_frame_count}), got {tuple(actions.shape)}"
            )
        if rollout_latents == 1:
            model_input = torch.cat((seed_latents, seed_latents[:, :, -1:]), dim=2)
            return self.forward(model_input, actions)

        kv = self.encode_history(seed_latents, actions[:, :context_latents])
        prev_latent = seed_latents[:, :, -1:]
        predictions: list[Tensor] = []
        for offset in range(rollout_latents):
            position = context_latents + offset
            next_action = actions[:, position : position + 1]
            pred = self.decode_next_cached(
                prev_latent,
                next_action,
                kv,
                position=position,
            )
            predictions.append(pred)
            prev_latent = pred
            if offset + 1 < rollout_latents:
                kv = self.append_history_cached(
                    pred,
                    next_action,
                    kv,
                    position=position,
                    max_cache_latents=context_latents,
                )
        return torch.cat(predictions, dim=2)

    def forward(
        self,
        latents: Tensor,
        actions: Tensor,
        *,
        rollout_latents: int | None = None,
    ) -> Tensor:
        if rollout_latents is not None:
            return self._forward_cached_rollout(latents, actions, rollout_latents=int(rollout_latents))
        if latents.ndim != 5:
            raise ValueError(f"Expected latents (B, C, T, H, W), got {tuple(latents.shape)}")
        if actions.ndim != 3:
            raise ValueError(f"Expected actions (B, T, action_frame_count), got {tuple(actions.shape)}")
        batch, channels, total_latents, height, width = latents.shape
        if channels != self.latent_channels:
            raise ValueError(f"Expected {self.latent_channels} latent channels, got {channels}")
        if total_latents < 2:
            raise ValueError(
                f"Decoder-only deterministic world model expects at least one history latent and one future latent, got {total_latents}"
            )
        if total_latents > self.max_latents:
            raise ValueError(f"total_latents ({total_latents}) exceeds max_latents ({self.max_latents})")
        if actions.shape != (batch, total_latents, self.action_frame_count):
            raise ValueError(
                f"actions must be (B={batch}, T={total_latents}, "
                f"action_frame_count={self.action_frame_count}), got {tuple(actions.shape)}"
            )
        self._validate_actions(actions)

        context_latents = total_latents - 1
        model_latents = torch.cat((latents[:, :, :-1], latents[:, :, context_latents - 1:context_latents]), dim=2)
        tokens = self._tokens_from_latents(model_latents, actions, start_latent=0)
        temporal_positions = self._token_temporal_positions(
            height,
            width,
            start_latent=0,
            num_latents=total_latents,
            device=latents.device,
        )
        rope_cos_sin = (
            _compute_temporal_rope_cos_sin(
                head_dim=self.d_model // self.num_heads,
                temporal_positions=temporal_positions,
                device=latents.device,
                dtype=tokens.dtype,
            )
            if self.position_encoding == "temporal_rope"
            else None
        )
        attention_mask, block_mask = self._causal_attention_masks(
            num_latents=total_latents,
            height=height,
            width=width,
            temporal_positions=temporal_positions,
            dtype=tokens.dtype,
        )
        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                tokens = _grad_checkpoint(
                    block,
                    tokens,
                    temporal_positions=temporal_positions,
                    attention_mask=attention_mask,
                    block_mask=block_mask,
                    rope_cos_sin=rope_cos_sin,
                    use_reentrant=False,
                )
            else:
                tokens = block(
                    tokens,
                    temporal_positions=temporal_positions,
                    attention_mask=attention_mask,
                    block_mask=block_mask,
                    rope_cos_sin=rope_cos_sin,
                )

        delta = self.output_proj(self.final_norm(tokens))
        delta = rearrange(delta, "b (t h w) c -> b c t h w", t=total_latents, h=height, w=width)
        delta = delta[:, :, -1:]
        previous_latent = latents[:, :, context_latents - 1:context_latents]
        if self.residual_prediction:
            return previous_latent + delta
        return delta


class VideoLatentCausalARWorldModel(ModelMixin, ConfigMixin):
    """LLM-style causal autoregressive next-latent world model.

    Unlike :class:`VideoLatentDeterministicWorldModelDecoderOnly` (where history
    slot ``t`` embeds ``(z_t, action_t)`` and an extra query slot embeds
    ``(z_{t-1}, action_t)``), every causal slot ``t`` here embeds
    ``(z_t, action_{t+1})`` and directly predicts ``z_{t+1} = z_t + delta_t``.

    Benefits:
      1. Training gets dense parallel next-frame supervision across all context
         slots in the same forward pass, plus closed-loop KV-cached rollout on
         top (producing step 0 directly from the prefill pass).
      2. Rolling KV-cache inference performs **one** single-frame pass per step
         instead of two (predicting ``z_{t+1}`` and committing ``(z_t, action_{t+1})``
         K/V in the same pass).
    """

    @register_to_config
    def __init__(
        self,
        *,
        latent_channels: int,
        num_actions: int,
        action_frame_count: int,
        action_dim: int = 32,
        action_values: list[int] | None = None,
        d_model: int = 384,
        num_layers: int = 8,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        max_latents: int = 256,
        residual_prediction: bool = True,
        position_encoding: str = "temporal_rope",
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

        self.latent_channels = latent_channels
        self.num_actions = num_actions
        self.action_frame_count = action_frame_count
        self.max_latents = max_latents
        self.d_model = d_model
        self.num_heads = num_heads
        self.residual_prediction = bool(residual_prediction)
        self.position_encoding = _validate_position_encoding(position_encoding)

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
        self.spatial_coord_proj = nn.Linear(2, d_model)
        self.temporal_pos: nn.Parameter | None = (
            nn.Parameter(torch.zeros(1, max_latents, d_model))
            if self.position_encoding == "learned"
            else None
        )

        self.blocks = nn.ModuleList(
            [
                DecoderOnlyBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    position_encoding=self.position_encoding,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)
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
        if self.position_encoding == "temporal_rope":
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
        if start_latent < 0:
            raise ValueError(f"start_latent must be non-negative, got {start_latent}")
        spatial_coords = self._spatial_coords(height, width, device=device, dtype=dtype)
        spatial = self.spatial_coord_proj(spatial_coords)
        if self.position_encoding == "temporal_rope":
            return spatial.unsqueeze(0).unsqueeze(1).expand(-1, num_latents, -1, -1).reshape(
                1,
                num_latents * height * width,
                self.d_model,
            )
        if start_latent + num_latents > self.max_latents:
            raise ValueError(
                f"Requested temporal positions [{start_latent}:{start_latent + num_latents}) "
                f"but max_latents={self.max_latents}"
            )
        assert self.temporal_pos is not None
        temporal = self.temporal_pos[:, start_latent : start_latent + num_latents].to(dtype=dtype)
        positional = temporal.unsqueeze(2) + spatial.unsqueeze(0).unsqueeze(1)
        return rearrange(positional, "b t n d -> b (t n) d")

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
        return frame_positions.repeat_interleave(height * width)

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

    def _encode_actions(self, actions: Tensor, *, start_latent: int, dtype: torch.dtype) -> Tensor:
        if actions.dtype != torch.long:
            actions = actions.long()
        bits = self.action_bit_lut[actions].to(dtype=dtype)
        action_emb = self.action_mlp(bits)
        action_emb = action_emb + self.action_frame_pos.to(dtype=dtype)
        action_emb = rearrange(action_emb, "b t f d -> b t (f d)")
        action_tokens = self.action_to_model(action_emb)
        if self.position_encoding == "temporal_rope":
            return action_tokens
        if start_latent < 0 or start_latent + actions.shape[1] > self.max_latents:
            raise ValueError(
                f"Requested action temporal positions [{start_latent}:{start_latent + actions.shape[1]}) "
                f"but max_latents={self.max_latents}"
            )
        assert self.temporal_pos is not None
        temporal = self.temporal_pos[:, start_latent : start_latent + actions.shape[1]].to(dtype=dtype)
        return action_tokens + temporal

    def _add_action_tokens(self, tokens: Tensor, action_tokens: Tensor, *, height: int, width: int) -> Tensor:
        action_grid = action_tokens.unsqueeze(2).expand(-1, -1, height * width, -1)
        action_grid = rearrange(action_grid, "b t n d -> b (t n) d")
        return tokens + action_grid

    def _validate_actions(self, actions: Tensor) -> None:
        if torch.compiler.is_compiling():
            return
        if torch.any(actions < 0) or torch.any(actions >= self.num_actions):
            raise ValueError(
                f"Action IDs must be in [0, {self.num_actions - 1}] "
                f"but got min={int(actions.min())}, max={int(actions.max())}"
            )

    def _causal_attention_masks(
        self,
        *,
        num_latents: int,
        height: int,
        width: int,
        temporal_positions: Tensor,
        dtype: torch.dtype,
    ) -> tuple[Tensor | None, Any | None]:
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
                tokens_per_latent=height * width,
                device=temporal_positions.device,
            )
            if block_mask is not None:
                return None, block_mask
        return self._temporal_causal_mask(temporal_positions, dtype=dtype), None

    def _tokens_from_pairs(
        self,
        latents: Tensor,
        next_actions: Tensor,
        *,
        start_latent: int,
    ) -> Tensor:
        """Build tokens where slot ``t`` pairs ``(latents[:, :, t], next_actions[:, t])``."""
        _, _, num_latents, height, width = latents.shape
        tokens = rearrange(latents, "b c t h w -> b (t h w) c")
        tokens = self.input_proj(tokens)
        tokens = tokens + self._positional_encoding(
            height,
            width,
            start_latent=start_latent,
            num_latents=num_latents,
            device=latents.device,
            dtype=tokens.dtype,
        )
        action_tokens = self._encode_actions(next_actions, start_latent=start_latent, dtype=tokens.dtype)
        return self._add_action_tokens(tokens, action_tokens, height=height, width=width)

    def _run_prefill_pairs(
        self,
        latents: Tensor,
        next_actions: Tensor,
        *,
        start_latent: int = 0,
        return_cache: bool = False,
    ) -> Tensor | tuple[Tensor, DecoderOnlyHistoryCache]:
        """Run parallel causal self-attention over ``(z_t, a_{t+1})`` pairs."""
        _, _, num_latents, height, width = latents.shape
        tokens = self._tokens_from_pairs(latents, next_actions, start_latent=start_latent)
        temporal_positions = self._token_temporal_positions(
            height,
            width,
            start_latent=start_latent,
            num_latents=num_latents,
            device=latents.device,
        )
        rope_cos_sin = (
            _compute_temporal_rope_cos_sin(
                head_dim=self.d_model // self.num_heads,
                temporal_positions=temporal_positions,
                device=latents.device,
                dtype=tokens.dtype,
            )
            if self.position_encoding == "temporal_rope"
            else None
        )
        attention_mask, block_mask = self._causal_attention_masks(
            num_latents=num_latents,
            height=height,
            width=width,
            temporal_positions=temporal_positions,
            dtype=tokens.dtype,
        )

        cache: list[Tensor] = []
        for block in self.blocks:
            if return_cache:
                if self.gradient_checkpointing and self.training:
                    def _run_cached_block(
                        blk: DecoderOnlyBlock,
                        tok: Tensor,
                        tpos: Tensor,
                    ) -> tuple[Tensor, Tensor, Tensor]:
                        out, (pk, pv) = blk(
                            tok,
                            temporal_positions=tpos,
                            attention_mask=attention_mask,
                            block_mask=block_mask,
                            rope_cos_sin=rope_cos_sin,
                            use_cache=True,
                        )
                        return out, pk, pv

                    tokens, pk, pv = _grad_checkpoint(
                        _run_cached_block,
                        block,
                        tokens,
                        temporal_positions,
                        use_reentrant=False,
                    )
                    cache.extend((pk, pv))
                else:
                    tokens, (pk, pv) = block(
                        tokens,
                        temporal_positions=temporal_positions,
                        attention_mask=attention_mask,
                        block_mask=block_mask,
                        rope_cos_sin=rope_cos_sin,
                        use_cache=True,
                    )
                    cache.extend((pk, pv))
            else:
                if self.gradient_checkpointing and self.training:
                    tokens = _grad_checkpoint(
                        block,
                        tokens,
                        temporal_positions=temporal_positions,
                        attention_mask=attention_mask,
                        block_mask=block_mask,
                        rope_cos_sin=rope_cos_sin,
                        use_reentrant=False,
                    )
                else:
                    tokens = block(
                        tokens,
                        temporal_positions=temporal_positions,
                        attention_mask=attention_mask,
                        block_mask=block_mask,
                        rope_cos_sin=rope_cos_sin,
                    )

        delta = self.output_proj(self.final_norm(tokens))
        delta = rearrange(delta, "b (t h w) c -> b c t h w", t=num_latents, h=height, w=width)
        preds = (latents + delta) if self.residual_prediction else delta
        if return_cache:
            return preds, tuple(cache)
        return preds

    def step_cached(
        self,
        current_latent: Tensor,
        next_action: Tensor,
        history_cache: DecoderOnlyHistoryCache,
        *,
        position: int,
        max_cache_latents: int,
    ) -> tuple[Tensor, DecoderOnlyHistoryCache]:
        """Single-pass cached step: predicts ``z_{t+1}`` AND updates K/V cache."""
        if current_latent.ndim != 5 or current_latent.shape[2] != 1:
            raise ValueError(
                f"Expected current_latent (B, C, 1, H, W), got {tuple(current_latent.shape)}"
            )
        batch, channels, _, height, width = current_latent.shape
        if channels != self.latent_channels:
            raise ValueError(f"Expected {self.latent_channels} latent channels, got {channels}")
        if next_action.shape != (batch, 1, self.action_frame_count):
            raise ValueError(
                f"next_action must be (B={batch}, 1, action_frame_count={self.action_frame_count}), "
                f"got {tuple(next_action.shape)}"
            )
        expected_cache_tensors = 2 * len(self.blocks)
        if len(history_cache) != expected_cache_tensors:
            raise ValueError(
                f"Expected history cache with {expected_cache_tensors} tensors, got {len(history_cache)}"
            )
        self._validate_actions(next_action)

        tokens = self._tokens_from_pairs(current_latent, next_action, start_latent=position)
        temporal_positions = self._token_temporal_positions(
            height,
            width,
            start_latent=position,
            num_latents=1,
            device=current_latent.device,
        )
        rope_cos_sin = (
            _compute_temporal_rope_cos_sin(
                head_dim=self.d_model // self.num_heads,
                temporal_positions=temporal_positions,
                device=current_latent.device,
                dtype=tokens.dtype,
            )
            if self.position_encoding == "temporal_rope"
            else None
        )
        max_tokens = max(0, int(max_cache_latents)) * height * width
        next_cache: list[Tensor] = []
        for block_idx, block in enumerate(self.blocks):
            cache_offset = 2 * block_idx
            past_k, past_v = history_cache[cache_offset], history_cache[cache_offset + 1]
            past = (past_k, past_v) if past_k.shape[2] > 0 else None
            tokens, (present_k, present_v) = block(
                tokens,
                temporal_positions=temporal_positions,
                rope_cos_sin=rope_cos_sin,
                past_key_value=past,
                use_cache=True,
            )
            if max_tokens == 0:
                present_k = present_k[:, :, :0]
                present_v = present_v[:, :, :0]
            elif present_k.shape[2] > max_tokens:
                present_k = present_k[:, :, -max_tokens:]
                present_v = present_v[:, :, -max_tokens:]
            next_cache.extend((present_k, present_v))

        delta = self.output_proj(self.final_norm(tokens))
        delta = rearrange(delta, "b (t h w) c -> b c t h w", t=1, h=height, w=width)
        pred = (current_latent + delta) if self.residual_prediction else delta
        return pred, tuple(next_cache)

    def init_rolling_cache(
        self,
        history_latents: Tensor,
        history_actions: Tensor,
        *,
        max_cache_latents: int | None = None,
    ) -> DecoderOnlyRollingCache:
        """Prefill rolling KV cache on seed ``(z[0..ctx-2], a[1..ctx-1])`` pairs.

        The final seed latent ``z[ctx-1]`` is held in ``last_latent`` so the
        first ``step_rolling_cache(a[ctx], cache)`` pairs ``(z[ctx-1], a[ctx])``
        and attends over all ``ctx`` frames in a single pass.
        """
        if self.position_encoding != "temporal_rope":
            raise ValueError(
                "Rolling KV cache requires position_encoding='temporal_rope'; "
                f"got position_encoding={self.position_encoding!r}."
            )
        if history_latents.ndim != 5:
            raise ValueError(
                f"Expected history_latents (B, C, T, H, W), got {tuple(history_latents.shape)}"
            )
        batch, channels, context_latents, height, width = history_latents.shape
        if channels != self.latent_channels:
            raise ValueError(f"Expected {self.latent_channels} latent channels, got {channels}")
        if context_latents < 1:
            raise ValueError("history_latents must contain at least one latent")
        if history_actions.shape != (batch, context_latents, self.action_frame_count):
            raise ValueError(
                f"history_actions must be (B={batch}, context_latents={context_latents}, "
                f"action_frame_count={self.action_frame_count}), got {tuple(history_actions.shape)}"
            )
        self._validate_actions(history_actions)

        cap_window = context_latents if max_cache_latents is None else int(max_cache_latents)
        if cap_window < 1:
            raise ValueError("max_cache_latents must be >= 1")
        if cap_window > self.max_latents:
            raise ValueError(
                f"max_cache_latents ({cap_window}) exceeds max_latents ({self.max_latents})"
            )
        # Keep at most (cap_window - 1) past frames in cache so each step
        # attends over (cap_window - 1) cached + 1 current = cap_window frames.
        past_cap = cap_window - 1
        head_dim = self.d_model // self.num_heads

        if context_latents == 1:
            empty = history_latents.new_empty((batch, self.num_heads, 0, head_dim))
            kv: DecoderOnlyHistoryCache = tuple(empty for _ in range(2 * len(self.blocks)))
        else:
            _, kv = self._run_prefill_pairs(
                history_latents[:, :, :-1],
                history_actions[:, 1:],
                start_latent=0,
                return_cache=True,
            )
            max_tokens = past_cap * height * width
            if past_cap == 0:
                kv = tuple(t[:, :, :0] for t in kv)
            elif kv[0].shape[2] > max_tokens:
                kv = tuple(t[:, :, -max_tokens:] for t in kv)

        cached_latents = kv[0].shape[2] // (height * width)
        return DecoderOnlyRollingCache(
            kv=kv,
            next_position=context_latents - 1,
            cached_latents=cached_latents,
            max_cache_latents=past_cap,
            height=height,
            width=width,
            last_latent=history_latents[:, :, -1:],
        )

    def step_rolling_cache(
        self,
        next_action: Tensor,
        cache: DecoderOnlyRollingCache,
    ) -> tuple[Tensor, DecoderOnlyRollingCache]:
        """Predict next latent and advance rolling KV cache in ONE 49-token pass."""
        if self.position_encoding != "temporal_rope":
            raise ValueError(
                "Rolling KV cache requires position_encoding='temporal_rope'; "
                f"got position_encoding={self.position_encoding!r}."
            )
        pred, next_kv = self.step_cached(
            cache.last_latent,
            next_action,
            cache.kv,
            position=cache.next_position,
            max_cache_latents=cache.max_cache_latents,
        )
        cached_latents = next_kv[0].shape[2] // (cache.height * cache.width)
        return pred, DecoderOnlyRollingCache(
            kv=next_kv,
            next_position=cache.next_position + 1,
            cached_latents=cached_latents,
            max_cache_latents=cache.max_cache_latents,
            height=cache.height,
            width=cache.width,
            last_latent=pred,
        )

    def _forward_rollout(
        self,
        seed_latents: Tensor,
        actions: Tensor,
        *,
        rollout_latents: int,
        return_teacher_forced: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Single DDP-safe forward: dense TF prefill + K-step closed-loop KV rollout."""
        if rollout_latents < 1:
            raise ValueError(f"rollout_latents must be >= 1, got {rollout_latents}")
        if seed_latents.ndim != 5:
            raise ValueError(f"Expected seed_latents (B, C, T, H, W), got {tuple(seed_latents.shape)}")
        if actions.ndim != 3:
            raise ValueError(f"Expected actions (B, T, action_frame_count), got {tuple(actions.shape)}")
        batch, channels, context_latents, height, width = seed_latents.shape
        if channels != self.latent_channels:
            raise ValueError(f"Expected {self.latent_channels} latent channels, got {channels}")
        if context_latents < 1:
            raise ValueError("seed_latents must contain at least one context latent")
        if context_latents > self.max_latents:
            raise ValueError(f"context_latents ({context_latents}) exceeds max_latents ({self.max_latents})")
        expected_actions = context_latents + rollout_latents
        if actions.shape != (batch, expected_actions, self.action_frame_count):
            raise ValueError(
                f"actions must be (B={batch}, T={expected_actions}, "
                f"action_frame_count={self.action_frame_count}), got {tuple(actions.shape)}"
            )
        self._validate_actions(actions)

        need_cache = rollout_latents > 1
        if need_cache and self.position_encoding != "temporal_rope":
            raise ValueError(
                "Multi-step cached rollout in VideoLatentCausalARWorldModel requires "
                f"position_encoding='temporal_rope'; got {self.position_encoding!r}"
            )

        # Prefill pairs (z[0..ctx-1], a[1..ctx]) -> predicts z_hat[1..ctx]!
        prefill_out = self._run_prefill_pairs(
            seed_latents,
            actions[:, 1 : context_latents + 1],
            start_latent=0,
            return_cache=need_cache,
        )
        if need_cache:
            all_prefill_preds, kv = prefill_out  # type: ignore[misc]
        else:
            all_prefill_preds = prefill_out  # type: ignore[assignment]
            kv = None

        tf_preds = all_prefill_preds[:, :, :-1]  # predicts z[1..ctx-1]
        step0_pred = all_prefill_preds[:, :, -1:]  # predicts z[ctx]
        predictions: list[Tensor] = [step0_pred]

        if need_cache:
            assert kv is not None
            # Keep last (ctx - 1) cached frames so each step attends over ctx frames.
            past_cap = context_latents - 1
            max_tokens = past_cap * height * width
            if past_cap == 0:
                kv = tuple(t[:, :, :0] for t in kv)
            elif kv[0].shape[2] > max_tokens:
                kv = tuple(t[:, :, -max_tokens:] for t in kv)

            cur_latent = step0_pred
            for offset in range(1, rollout_latents):
                position = context_latents - 1 + offset
                next_action = actions[:, context_latents + offset : context_latents + offset + 1]
                cur_latent, kv = self.step_cached(
                    cur_latent,
                    next_action,
                    kv,
                    position=position,
                    max_cache_latents=past_cap,
                )
                predictions.append(cur_latent)

        rollout_preds = torch.cat(predictions, dim=2)
        if return_teacher_forced:
            return rollout_preds, tf_preds
        return rollout_preds

    def forward(
        self,
        latents: Tensor,
        actions: Tensor,
        *,
        rollout_latents: int | None = None,
        return_teacher_forced: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        if rollout_latents is not None:
            return self._forward_rollout(
                latents,
                actions,
                rollout_latents=int(rollout_latents),
                return_teacher_forced=return_teacher_forced,
            )
        if latents.ndim != 5:
            raise ValueError(f"Expected latents (B, C, T, H, W), got {tuple(latents.shape)}")
        if actions.ndim != 3:
            raise ValueError(f"Expected actions (B, T, action_frame_count), got {tuple(actions.shape)}")
        batch, channels, total_latents, _, _ = latents.shape
        if channels != self.latent_channels:
            raise ValueError(f"Expected {self.latent_channels} latent channels, got {channels}")
        if total_latents < 2:
            raise ValueError(
                f"Causal AR world model expects at least one history latent and one future slot, got {total_latents}"
            )
        if total_latents > self.max_latents:
            raise ValueError(f"total_latents ({total_latents}) exceeds max_latents ({self.max_latents})")
        if actions.shape != (batch, total_latents, self.action_frame_count):
            raise ValueError(
                f"actions must be (B={batch}, T={total_latents}, "
                f"action_frame_count={self.action_frame_count}), got {tuple(actions.shape)}"
            )
        return self._forward_rollout(
            latents[:, :, :-1],
            actions,
            rollout_latents=1,
            return_teacher_forced=return_teacher_forced,
        )