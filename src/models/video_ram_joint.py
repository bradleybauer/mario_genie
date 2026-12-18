"""Unified joint Video + NES RAM causal decoder-only world model.

Models both modalities inside a single causal 3D-RoPE Transformer with a shared
rolling KV cache so Video and RAM stay closed-loop grounded over long rollouts:

    P(R_t, V_t | R_{<t}, V_{<t}, a_{<=t})
      = P(R_t | R_{<t}, V_{<t}, a_{<=t}) * P(V_t | R_{<=t}, V_{<t}, a_{<=t})

Each frame ``t`` consists of ``R`` clean discrete RAM tokens followed by
``H * W`` video latent tokens:
1. **Two-stage intra-frame causal mask** (via FlexAttention on CUDA):
   - Past frames ``< t``: both RAM and Video tokens attend to all past RAM and
     all past Video tokens (enabling bidirectional cross-frame grounding).
   - Same frame ``t``: RAM tokens attend only to same-frame RAM tokens (never
     peeking at frame ``t``'s video); Video tokens attend to both same-frame
     RAM tokens and same-frame Video tokens.
2. **Per-modality AdaLN-Zero**: RAM tokens always use clean timestep ``t = 0``,
   while Video tokens use independent per-frame Diffusion Forcing timesteps
   ``timesteps[:, t]``.
3. **Zero-extra-pass rolling KV cache**: at inference step ``t``, RAM is
   predicted once in a single categorical pass (+ stay-gate) and its ``R`` K/V
   entries are committed to the shared cache before running the ODE steps on
   the ``H * W`` video tokens.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import torch
from diffusers.models.attention import FeedForward
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from einops import rearrange
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

from src.models.latent_utils import integrate_flow_ode
from src.models.video_dit import (
    DIFFUSERS_TIMESTEP_SCALE,
    _validate_position_encoding,
    _validate_spatial_position_encoding,
)
from src.models.video_dit_decoder_only import DecoderOnlyDiTCausalSelfAttention
from src.models.video_world_model import (
    _HAS_FLEX_ATTENTION,
    _create_flex_block_mask,
    _flex_attention,
)


JointHistoryCache = tuple[Tensor, ...]

_JOINT_BLOCK_CAUSAL_MASK_CACHE: dict[tuple[int, int, int, str, int | None], Any] = {}


def _get_joint_block_causal_mask(
    *,
    num_latents: int,
    num_ram_tokens: int,
    video_tokens_per_latent: int,
    device: torch.device,
) -> Any | None:
    """Return a cached FlexAttention BlockMask for two-stage intra-frame causal attention."""
    if not _HAS_FLEX_ATTENTION or _create_flex_block_mask is None:
        return None
    if device.type != "cuda":
        return None
    tpf = int(num_ram_tokens) + int(video_tokens_per_latent)
    seq_len = int(num_latents) * tpf
    if seq_len < 128:
        return None
    key = (int(num_latents), int(num_ram_tokens), int(video_tokens_per_latent), device.type, device.index)
    cached = _JOINT_BLOCK_CAUSAL_MASK_CACHE.get(key)
    if cached is not None:
        return cached
    r = int(num_ram_tokens)

    def _mask_mod(b: Tensor, h: Tensor, q_idx: Tensor, kv_idx: Tensor) -> Tensor:
        q_frame = q_idx // tpf
        kv_frame = kv_idx // tpf
        q_sub = q_idx % tpf
        kv_sub = kv_idx % tpf
        return (kv_frame < q_frame) | ((kv_frame == q_frame) & ((q_sub >= r) | (kv_sub < r)))

    with torch.inference_mode(False), torch.no_grad():
        block_mask = _create_flex_block_mask(
            _mask_mod,
            B=None,
            H=None,
            Q_LEN=seq_len,
            KV_LEN=seq_len,
            device=device,
        )
    _JOINT_BLOCK_CAUSAL_MASK_CACHE[key] = block_mask
    return block_mask


@dataclass(frozen=True)
class VideoRamJointOutput:
    """Output of a parallel joint forward pass."""

    velocity: Tensor          # (B, C, T, H, W)
    ram_logits: Tensor        # (B, T, total_classes)
    ram_state_tokens: Tensor  # (B, T, R, ram_state_dim)


@dataclass(frozen=True)
class VideoRamJointRollingCache:
    """Persistent unified sliding-window KV cache + live predicted RAM state.

    Supports both symmetric (``max_ram_latents == max_cache_latents``) and
    asymmetric (``max_ram_latents > max_cache_latents``) retention where older
    frames drop their ``H * W`` video tokens while retaining their ``R`` RAM
    tokens for longer state memory at minimal attention cost.
    """

    kv: JointHistoryCache
    current_ram: Tensor  # (B, 1, N_addr) uint8 — predicted RAM at frame (next_position - 1)
    next_position: int
    cached_latents: int
    max_cache_latents: int
    height: int
    width: int
    cached_ram_only_latents: int = 0
    max_ram_latents: int | None = None
    history_timestep: float = 0.0

    @property
    def effective_max_ram_latents(self) -> int:
        if self.max_ram_latents is None:
            return self.max_cache_latents
        return max(self.max_cache_latents, int(self.max_ram_latents))


class JointDecoderOnlyBlock(nn.Module):
    """Causal Transformer block with per-modality AdaLN-Zero and optional MoT FFNs."""

    def __init__(
        self,
        *,
        d_model: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        position_encoding: str = "temporal_rope",
        spatial_position_encoding: str = "rope",
        modality_specific_ffn: bool = False,
    ) -> None:
        super().__init__()
        hidden_dim = int(d_model * mlp_ratio)
        self.modality_specific_ffn = bool(modality_specific_ffn)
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

        # Optional Mixture-of-Transformers (MoT): dedicated FFN & AdaLN for RAM tokens
        # while sharing cross-modal self-attention (doubles effective capacity at 0 extra FLOPs).
        if self.modality_specific_ffn:
            self.ram_mlp: nn.Module | None = FeedForward(d_model, inner_dim=hidden_dim, dropout=dropout)
            self.ram_adaLN_modulation: nn.Module | None = nn.Sequential(
                nn.SiLU(),
                nn.Linear(d_model, 6 * d_model, bias=True),
            )
            nn.init.zeros_(self.ram_adaLN_modulation[1].weight)  # type: ignore[index]
            nn.init.zeros_(self.ram_adaLN_modulation[1].bias)    # type: ignore[index]
        else:
            self.ram_mlp = None
            self.ram_adaLN_modulation = None

    def _ram_mod(self, cond_ram: Tensor) -> Tensor:
        mod_fn = self.ram_adaLN_modulation if self.ram_adaLN_modulation is not None else self.adaLN_modulation
        return mod_fn(cond_ram)

    def _build_token_modulation(
        self,
        *,
        cond_ram: Tensor | None,
        cond_video: Tensor | None,
        num_ram_tokens: int,
        video_tokens_per_latent: int,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        if cond_ram is not None and cond_video is not None:
            B, T, _ = cond_ram.shape
            mod_r = self._ram_mod(cond_ram).unsqueeze(2).expand(-1, -1, num_ram_tokens, -1)
            mod_v = self.adaLN_modulation(cond_video).unsqueeze(2).expand(-1, -1, video_tokens_per_latent, -1)
            mod = torch.cat((mod_r, mod_v), dim=2).reshape(
                B, T * (num_ram_tokens + video_tokens_per_latent), -1
            )
        elif cond_ram is not None:
            B, T, _ = cond_ram.shape
            mod = (
                self._ram_mod(cond_ram)
                .unsqueeze(2)
                .expand(-1, -1, num_ram_tokens, -1)
                .reshape(B, T * num_ram_tokens, -1)
            )
        elif cond_video is not None:
            B, T, _ = cond_video.shape
            mod = (
                self.adaLN_modulation(cond_video)
                .unsqueeze(2)
                .expand(-1, -1, video_tokens_per_latent, -1)
                .reshape(B, T * video_tokens_per_latent, -1)
            )
        else:
            raise ValueError("At least one of cond_ram or cond_video must be provided")
        return mod.chunk(6, dim=-1)  # type: ignore[return-value]

    def forward(
        self,
        tokens: Tensor,
        *,
        cond_ram: Tensor | None = None,
        cond_video: Tensor | None = None,
        num_ram_tokens: int = 0,
        video_tokens_per_latent: int = 0,
        temporal_positions: Tensor | None = None,
        spatial_positions: Tensor | None = None,
        attention_mask: Tensor | None = None,
        block_mask: Any | None = None,
        past_key_value: tuple[Tensor, Tensor] | None = None,
        use_cache: bool = False,
    ) -> Tensor | tuple[Tensor, tuple[Tensor, Tensor]]:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self._build_token_modulation(
            cond_ram=cond_ram,
            cond_video=cond_video,
            num_ram_tokens=num_ram_tokens,
            video_tokens_per_latent=video_tokens_per_latent,
        )

        h = self.norm1(tokens) * (1.0 + scale_msa) + shift_msa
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
        tokens = tokens + gate_msa * attn_update

        mlp_in = self.norm2(tokens) * (1.0 + scale_mlp) + shift_mlp
        if self.ram_mlp is not None:
            if cond_ram is not None and cond_video is not None:
                B, T, _ = cond_ram.shape
                tpf = num_ram_tokens + video_tokens_per_latent
                mlp_grid = mlp_in.reshape(B, T, tpf, -1)
                ram_out = self.ram_mlp(mlp_grid[:, :, :num_ram_tokens, :].reshape(B, T * num_ram_tokens, -1))
                vid_out = self.mlp(
                    mlp_grid[:, :, num_ram_tokens:, :].reshape(B, T * video_tokens_per_latent, -1)
                )
                mlp_out = torch.cat(
                    (
                        ram_out.reshape(B, T, num_ram_tokens, -1),
                        vid_out.reshape(B, T, video_tokens_per_latent, -1),
                    ),
                    dim=2,
                ).reshape(B, T * tpf, -1)
            elif cond_ram is not None:
                mlp_out = self.ram_mlp(mlp_in)
            else:
                mlp_out = self.mlp(mlp_in)
        else:
            mlp_out = self.mlp(mlp_in)
        tokens = tokens + gate_mlp * mlp_out
        if use_cache:
            return tokens, present  # type: ignore[return-value]
        return tokens


class VideoRamJointWorldModel(nn.Module):
    """Unified causal decoder-only Video (Flow Matching) + RAM (Categorical) World Model."""

    def __init__(
        self,
        *,
        latent_channels: int,
        values_per_address: list[list[int]],
        num_actions: int,
        action_frame_count: int = 1,
        action_dim: int = 32,
        action_values: list[int] | None = None,
        d_model: int = 512,
        num_layers: int = 8,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        max_latents: int = 33,
        position_encoding: str = "temporal_rope",
        spatial_position_encoding: str = "rope",
        ram_embed_dim: int = 8,
        use_binary_bits: bool = True,
        num_ram_tokens: int = 4,
        ram_state_dim: int = 128,
        ram_head_dim: int = 256,
        stay_gate_init_bias: float = 3.0,
        modality_specific_ffn: bool = False,
        ram_chunked: bool = False,
    ) -> None:
        super().__init__()
        if latent_channels <= 0:
            raise ValueError("latent_channels must be positive")
        if not values_per_address:
            raise ValueError("values_per_address must be non-empty")
        if num_actions <= 0 or action_frame_count <= 0 or action_dim <= 0:
            raise ValueError("num_actions, action_frame_count, and action_dim must be positive")
        if d_model <= 0 or num_layers <= 0 or num_heads <= 0:
            raise ValueError("d_model, num_layers, and num_heads must be positive")
        if num_ram_tokens <= 0 or ram_state_dim <= 0 or ram_head_dim <= 0:
            raise ValueError("num_ram_tokens, ram_state_dim, and ram_head_dim must be positive")
        if max_latents <= 1:
            raise ValueError("max_latents must be > 1")

        self.latent_channels = int(latent_channels)
        self.num_actions = int(num_actions)
        self.action_frame_count = int(action_frame_count)
        self.action_dim = int(action_dim)
        self.d_model = int(d_model)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.mlp_ratio = float(mlp_ratio)
        self.dropout = float(dropout)
        self.max_latents = int(max_latents)
        self.position_encoding = _validate_position_encoding(position_encoding)
        self.spatial_position_encoding = _validate_spatial_position_encoding(spatial_position_encoding)
        self.ram_embed_dim = int(ram_embed_dim)
        self.use_binary_bits = bool(use_binary_bits)
        self.num_ram_tokens = int(num_ram_tokens)
        self.ram_state_dim = int(ram_state_dim)
        self.ram_head_dim = int(ram_head_dim)
        self.stay_gate_init_bias = float(stay_gate_init_bias)
        self.modality_specific_ffn = bool(modality_specific_ffn)
        self.ram_chunked = bool(ram_chunked)
        if self.ram_chunked and self.num_ram_tokens > len(values_per_address):
            raise ValueError(
                f"ram_chunked requires num_ram_tokens ({self.num_ram_tokens}) <= "
                f"num_addresses ({len(values_per_address)})"
            )

        # --- Categorical RAM lookup buffers (matching RAMWorldModel) ---
        n_addresses = len(values_per_address)
        cardinalities = [len(v) for v in values_per_address]
        total_classes = sum(cardinalities)
        self.n_addresses = n_addresses
        self.total_classes = total_classes

        value_to_index = torch.zeros(n_addresses, 256, dtype=torch.long)
        index_to_value = torch.zeros(total_classes, dtype=torch.long)
        offsets: list[int] = []
        offset = 0
        for i, vals in enumerate(values_per_address):
            for cls_idx, byte_val in enumerate(vals):
                value_to_index[i, int(byte_val) & 0xFF] = cls_idx
                index_to_value[offset + cls_idx] = int(byte_val) & 0xFF
            offsets.append(offset)
            offset += len(vals)

        self.register_buffer("value_to_index", value_to_index, persistent=False)
        self.register_buffer("index_to_value", index_to_value, persistent=False)
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.long), persistent=False)
        self.register_buffer("cardinalities", torch.tensor(cardinalities, dtype=torch.long), persistent=False)
        address_of = torch.repeat_interleave(
            torch.arange(n_addresses, dtype=torch.long),
            torch.tensor(cardinalities, dtype=torch.long),
        )
        self.register_buffer("address_of", address_of, persistent=False)

        max_card = max(cardinalities)
        self.max_card = max_card
        gather_indices = torch.zeros(n_addresses, max_card, dtype=torch.long)
        gather_mask = torch.zeros(n_addresses, max_card, dtype=torch.bool)
        for i, c in enumerate(cardinalities):
            gather_indices[i, :c] = torch.arange(offsets[i], offsets[i] + c)
            gather_mask[i, :c] = True
        self.register_buffer("gather_indices", gather_indices, persistent=False)
        self.register_buffer("gather_mask", gather_mask, persistent=False)

        byte_bit_lut = torch.empty((256, 8), dtype=torch.float32)
        for val in range(256):
            for bit in range(8):
                byte_bit_lut[val, bit] = float((val >> bit) & 1)
        self.register_buffer("byte_bit_lut", byte_bit_lut, persistent=False)

        if action_values is None:
            action_values = list(range(num_actions))
        if len(action_values) != num_actions:
            raise ValueError(f"action_values length {len(action_values)} != num_actions {num_actions}")
        self._action_values = [int(v) for v in action_values]
        action_bit_lut = torch.empty((num_actions, 8), dtype=torch.float32)
        for idx, value in enumerate(action_values):
            packed = int(value) & 0xFF
            for bit in range(8):
                action_bit_lut[idx, bit] = float((packed >> bit) & 1)
        self.register_buffer("action_bit_lut", action_bit_lut, persistent=False)

        # --- Shared action encoder ---
        self.action_mlp = nn.Sequential(
            nn.Linear(8, action_dim),
            nn.SiLU(),
            nn.Linear(action_dim, action_dim),
            nn.SiLU(),
        )
        self.action_frame_pos = nn.Parameter(torch.zeros(1, 1, action_frame_count, action_dim))
        self.action_to_model = nn.Linear(action_dim * action_frame_count, d_model)

        # --- Video patch input / output projections ---
        self.input_proj = nn.Linear(latent_channels, d_model)
        self.output_proj = nn.Linear(d_model, latent_channels)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

        # --- RAM byte input encoder -> R tokens per frame ---
        self.ram_value_embedding = nn.Embedding(total_classes, ram_embed_dim)
        per_addr_dim = ram_embed_dim + (8 if self.use_binary_bits else 0)
        self._ram_chunk_addr_ranges: list[tuple[int, int]] = []
        self._ram_chunk_class_counts: list[int] = []

        if self.ram_chunked:
            # Game-agnostic contiguous address chunking: each RAM token encodes and decodes
            # its own contiguous address slice (~N/R bytes) without squeezing all bytes
            # through a single shared bottleneck.
            base_n, rem_n = divmod(n_addresses, self.num_ram_tokens)
            cur = 0
            for c_idx in range(self.num_ram_tokens):
                span = base_n + (1 if c_idx < rem_n else 0)
                self._ram_chunk_addr_ranges.append((cur, cur + span))
                self._ram_chunk_class_counts.append(sum(cardinalities[cur : cur + span]))
                cur += span
            self.ram_chunk_in = nn.ModuleList(
                [
                    nn.Linear((end - start) * per_addr_dim, d_model)
                    for start, end in self._ram_chunk_addr_ranges
                ]
            )
            self.ram_in = None
            self.ram_in_to_tokens = None
            self.ram_in_norm = nn.LayerNorm(d_model)
            self.ram_mask_embed = nn.Parameter(torch.zeros(1, 1, self.num_ram_tokens, d_model))
            nn.init.trunc_normal_(self.ram_mask_embed, std=0.02)
        else:
            self.ram_chunk_in = None
            self.ram_in = nn.Linear(n_addresses * per_addr_dim, d_model)
            self.ram_in_norm = nn.LayerNorm(d_model)
            self.ram_mask_embed = nn.Parameter(torch.zeros(1, 1, d_model))
            nn.init.trunc_normal_(self.ram_mask_embed, std=0.02)
            self.ram_in_to_tokens = nn.Linear(d_model, num_ram_tokens * d_model)
        self.ram_token_pos = nn.Parameter(torch.zeros(1, 1, num_ram_tokens, d_model))
        nn.init.trunc_normal_(self.ram_token_pos, std=0.02)

        # --- Positional & timestep embeddings ---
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

        # --- Shared causal Transformer backbone ---
        self.blocks = nn.ModuleList(
            [
                JointDecoderOnlyBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    position_encoding=self.position_encoding,
                    spatial_position_encoding=self.spatial_position_encoding,
                    modality_specific_ffn=self.modality_specific_ffn,
                )
                for _ in range(num_layers)
            ]
        )

        # --- Video final AdaLN head ---
        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.final_mod = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 2 * d_model, bias=True),
        )
        nn.init.zeros_(self.final_mod[1].weight)
        nn.init.zeros_(self.final_mod[1].bias)

        # --- RAM output head (un-pinched per-chunk heads OR legacy shared bottleneck) ---
        self.ram_final_norm = nn.LayerNorm(d_model)
        if self.ram_chunked:
            self.ram_state_proj = None
            self.ram_state_norm = nn.LayerNorm(ram_head_dim)
            self.ram_decoder_bottleneck = None
            self.ram_value_head = None
            self.ram_stay_gate_head = None

            self.ram_chunk_bottlenecks = nn.ModuleList(
                [nn.Linear(d_model, ram_head_dim) for _ in range(self.num_ram_tokens)]
            )
            self.ram_chunk_value_heads = nn.ModuleList(
                [nn.Linear(ram_head_dim, c_cls) for c_cls in self._ram_chunk_class_counts]
            )
            for vh in self.ram_chunk_value_heads:
                nn.init.normal_(vh.weight, std=0.01)
                nn.init.zeros_(vh.bias)

            self.ram_chunk_stay_heads = nn.ModuleList(
                [
                    nn.Linear(ram_head_dim, end - start)
                    for start, end in self._ram_chunk_addr_ranges
                ]
            )
            for sh in self.ram_chunk_stay_heads:
                nn.init.zeros_(sh.weight)
                nn.init.constant_(sh.bias, float(stay_gate_init_bias))
        else:
            self.ram_chunk_bottlenecks = None
            self.ram_chunk_value_heads = None
            self.ram_chunk_stay_heads = None
            self.ram_state_proj = nn.Linear(d_model, ram_state_dim)
            self.ram_state_norm = nn.LayerNorm(ram_state_dim)
            self.ram_decoder_bottleneck = nn.Sequential(
                nn.Linear(num_ram_tokens * ram_state_dim, ram_head_dim),
                nn.SiLU(),
            )
            self.ram_value_head = nn.Linear(ram_head_dim, total_classes)
            nn.init.normal_(self.ram_value_head.weight, std=0.01)
            nn.init.zeros_(self.ram_value_head.bias)

            self.ram_stay_gate_head = nn.Linear(num_ram_tokens * ram_state_dim, n_addresses)
            nn.init.zeros_(self.ram_stay_gate_head.weight)
            nn.init.constant_(self.ram_stay_gate_head.bias, float(stay_gate_init_bias))

        self.gradient_checkpointing = False
        self._spatial_coord_cache: dict[tuple[int, int, str, int | None], Tensor] = {}
        self._spatial_pos_cache: dict[tuple[int, int, str, int | None], Tensor] = {}

    def export_config(self) -> dict[str, Any]:
        return {
            "architecture": "video_ram_joint",
            "latent_channels": self.latent_channels,
            "num_addresses": self.n_addresses,
            "num_actions": self.num_actions,
            "action_frame_count": self.action_frame_count,
            "action_dim": self.action_dim,
            "action_values": list(self._action_values),
            "d_model": self.d_model,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "mlp_ratio": self.mlp_ratio,
            "dropout": self.dropout,
            "max_latents": self.max_latents,
            "position_encoding": self.position_encoding,
            "spatial_position_encoding": self.spatial_position_encoding,
            "ram_embed_dim": self.ram_embed_dim,
            "use_binary_bits": self.use_binary_bits,
            "num_ram_tokens": self.num_ram_tokens,
            "ram_state_dim": self.ram_state_dim,
            "ram_head_dim": self.ram_head_dim,
            "stay_gate_init_bias": self.stay_gate_init_bias,
            "modality_specific_ffn": self.modality_specific_ffn,
            "ram_chunked": self.ram_chunked,
        }

    def set_gradient_checkpointing(self, enabled: bool = True) -> None:
        self.gradient_checkpointing = bool(enabled)

    def _tokens_per_frame(self, height: int, width: int) -> int:
        return self.num_ram_tokens + height * width

    # ------------------------------------------------------------------
    # Categorical RAM helpers
    # ------------------------------------------------------------------

    def raw_to_indices(self, ram: Tensor) -> Tensor:
        B, T, N = ram.shape
        ram_long = ram.long()
        addr_idx = torch.arange(N, device=ram.device).view(1, 1, N).expand(B, T, N)
        return self.value_to_index[addr_idx, ram_long]

    def raw_to_global_indices(self, ram: Tensor) -> Tensor:
        return self.raw_to_indices(ram) + self.offsets.view(1, 1, self.n_addresses)

    def logits_to_values(self, logits: Tensor) -> Tensor:
        """Greedy argmax: ``(B, T, total_classes)`` -> ``(B, T, N_addr)`` uint8."""
        B, T, _ = logits.shape
        flat = logits.reshape(B * T, self.total_classes)
        gathered = flat[:, self.gather_indices.reshape(-1)].reshape(
            B * T, self.n_addresses, self.max_card
        )
        gathered = gathered.masked_fill(~self.gather_mask.unsqueeze(0), -1e30)
        local_argmax = gathered.argmax(dim=-1)
        global_idx = local_argmax + self.offsets.unsqueeze(0)
        return self.index_to_value[global_idx].reshape(B, T, self.n_addresses).to(torch.uint8)

    @torch.no_grad()
    def corrupt_ram_bytes(self, ram: Tensor, *, corrupt_prob: float) -> Tensor:
        """Randomly replace ``corrupt_prob`` of bytes with valid values for each address."""
        if corrupt_prob <= 0.0:
            return ram
        B, T, N = ram.shape
        mask = (torch.rand((B, T, N), device=ram.device) < float(corrupt_prob)) & (
            self.cardinalities.view(1, 1, N) > 1
        )
        if not bool(mask.any()):
            return ram
        rand_local = (
            torch.rand((B, T, N), device=ram.device) * self.cardinalities.view(1, 1, N).float()
        ).long().clamp_min(0)
        rand_local = torch.minimum(rand_local, (self.cardinalities.view(1, 1, N) - 1).clamp_min(0))
        rand_global = rand_local + self.offsets.view(1, 1, N)
        rand_bytes = self.index_to_value[rand_global].to(dtype=ram.dtype)
        return torch.where(mask, rand_bytes, ram)

    # ------------------------------------------------------------------
    # Positional & conditioning helpers
    # ------------------------------------------------------------------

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
        if actions.ndim == 2:
            actions = actions.unsqueeze(-1)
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

    def _spatial_coords(self, height: int, width: int, device: torch.device) -> Tensor:
        key = (height, width, device.type, device.index)
        cached = self._spatial_coord_cache.get(key)
        if cached is not None:
            return cached
        ys = torch.linspace(-1.0, 1.0, steps=height, device=device, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, steps=width, device=device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack((grid_x, grid_y), dim=-1).reshape(height * width, 2)
        self._spatial_coord_cache[key] = coords
        return coords

    def _video_spatial_positions_single(self, height: int, width: int, device: torch.device) -> Tensor:
        key = (height, width, device.type, device.index)
        cached = self._spatial_pos_cache.get(key)
        if cached is not None:
            return cached
        ys = torch.arange(height, device=device, dtype=torch.long)
        xs = torch.arange(width, device=device, dtype=torch.long)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        pos = torch.stack((grid_x, grid_y), dim=-1).reshape(height * width, 2)
        self._spatial_pos_cache[key] = pos
        return pos

    def _joint_temporal_positions(
        self,
        height: int,
        width: int,
        *,
        start_latent: int | Tensor,
        num_latents: int,
        device: torch.device,
    ) -> Tensor:
        offsets = torch.arange(num_latents, device=device, dtype=torch.long)
        frame_pos = start_latent.to(device=device, dtype=torch.long) + offsets if isinstance(start_latent, Tensor) else offsets + int(start_latent)
        return frame_pos.repeat_interleave(self._tokens_per_frame(height, width))

    def _joint_spatial_positions(
        self,
        height: int,
        width: int,
        *,
        num_latents: int,
        device: torch.device,
    ) -> Tensor:
        vid_pos = self._video_spatial_positions_single(height, width, device)
        ram_pos = torch.zeros((self.num_ram_tokens, 2), device=device, dtype=torch.long)
        per_frame = torch.cat((ram_pos, vid_pos), dim=0)
        return per_frame.repeat(num_latents, 1)

    def _ram_temporal_positions(
        self,
        *,
        start_latent: int | Tensor,
        num_latents: int,
        device: torch.device,
    ) -> Tensor:
        offsets = torch.arange(num_latents, device=device, dtype=torch.long)
        frame_pos = start_latent.to(device=device, dtype=torch.long) + offsets if isinstance(start_latent, Tensor) else offsets + int(start_latent)
        return frame_pos.repeat_interleave(self.num_ram_tokens)

    def _video_temporal_positions(
        self,
        height: int,
        width: int,
        *,
        start_latent: int | Tensor,
        num_latents: int,
        device: torch.device,
    ) -> Tensor:
        offsets = torch.arange(num_latents, device=device, dtype=torch.long)
        frame_pos = start_latent.to(device=device, dtype=torch.long) + offsets if isinstance(start_latent, Tensor) else offsets + int(start_latent)
        return frame_pos.repeat_interleave(height * width)

    def _joint_causal_mask_dense(
        self,
        *,
        num_latents: int,
        video_tokens_per_latent: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        """Exact two-stage intra-frame causal additive mask ``(1, 1, L, L)``."""
        r = self.num_ram_tokens
        tpf = r + video_tokens_per_latent
        seq_len = num_latents * tpf
        idx = torch.arange(seq_len, device=device, dtype=torch.long)
        frames = idx // tpf
        subs = idx % tpf
        q_f = frames.unsqueeze(1)
        kv_f = frames.unsqueeze(0)
        q_s = subs.unsqueeze(1)
        kv_s = subs.unsqueeze(0)
        allowed = (kv_f < q_f) | ((kv_f == q_f) & ((q_s >= r) | (kv_s < r)))
        mask = torch.zeros((1, 1, seq_len, seq_len), device=device, dtype=dtype)
        mask.masked_fill_(~allowed.unsqueeze(0).unsqueeze(0), float("-inf"))
        return mask

    def _joint_attention_masks(
        self,
        *,
        num_latents: int,
        height: int,
        width: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[Tensor | None, Any | None]:
        video_tpl = height * width
        head_dim = self.d_model // self.num_heads
        can_use_flex = (
            _HAS_FLEX_ATTENTION
            and _flex_attention is not None
            and device.type == "cuda"
            and (not self.training or self.dropout == 0.0)
            and head_dim >= 16
            and (head_dim & (head_dim - 1)) == 0
        )
        if can_use_flex:
            block_mask = _get_joint_block_causal_mask(
                num_latents=num_latents,
                num_ram_tokens=self.num_ram_tokens,
                video_tokens_per_latent=video_tpl,
                device=device,
            )
            if block_mask is not None:
                return None, block_mask
        return (
            self._joint_causal_mask_dense(
                num_latents=num_latents,
                video_tokens_per_latent=video_tpl,
                device=device,
                dtype=dtype,
            ),
            None,
        )

    # ------------------------------------------------------------------
    # Modality encoders & decoders
    # ------------------------------------------------------------------

    def _encode_ram_tokens(
        self,
        prev_ram: Tensor,
        action_tokens: Tensor,
        *,
        start_latent: int | Tensor,
        ram_input_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Encode ``(prev_ram, action_tokens)`` -> ``(ram_tokens (B, T, R, D), global_prev_idx (B, T, N))``."""
        B, T, N = prev_ram.shape
        if N != self.n_addresses:
            raise ValueError(f"Expected {self.n_addresses} RAM addresses, got {N}")
        global_prev_idx = self.raw_to_global_indices(prev_ram)  # (B, T, N)
        embeds = self.ram_value_embedding(global_prev_idx)
        if self.use_binary_bits:
            bits = self.byte_bit_lut[prev_ram.long()].to(dtype=embeds.dtype)
            per_addr = torch.cat((embeds, bits), dim=-1)
        else:
            per_addr = embeds

        if self.ram_chunked:
            assert self.ram_chunk_in is not None
            chunk_toks = [
                proj(per_addr[:, :, start:end, :].reshape(B, T, -1))
                for proj, (start, end) in zip(self.ram_chunk_in, self._ram_chunk_addr_ranges)
            ]
            ram_tok = self.ram_in_norm(torch.stack(chunk_toks, dim=2)).to(dtype=action_tokens.dtype)
            mask_emb = self.ram_mask_embed.to(dtype=ram_tok.dtype)
            if ram_input_mask is not None:
                m = ram_input_mask.to(device=ram_tok.device, dtype=ram_tok.dtype).view(B, T, 1, 1)
                ram_tok = ram_tok * m + mask_emb * (1.0 - m)
            else:
                ram_tok = ram_tok + 0.0 * mask_emb
        else:
            assert self.ram_in is not None and self.ram_in_to_tokens is not None
            ram_feat = self.ram_in_norm(self.ram_in(per_addr.reshape(B, T, -1))).to(dtype=action_tokens.dtype)

            # Always keep ram_mask_embed in graph for DDP unused-parameter safety.
            mask_emb = self.ram_mask_embed.to(dtype=ram_feat.dtype)
            if ram_input_mask is not None:
                m = ram_input_mask.to(device=ram_feat.device, dtype=ram_feat.dtype).view(B, T, 1)
                ram_feat = ram_feat * m + mask_emb * (1.0 - m)
            else:
                ram_feat = ram_feat + 0.0 * mask_emb

            ram_tok = self.ram_in_to_tokens(ram_feat).reshape(B, T, self.num_ram_tokens, self.d_model)

        ram_tok = ram_tok + action_tokens.unsqueeze(2) + self.ram_token_pos.to(dtype=ram_tok.dtype)

        if self.position_encoding == "learned" and self.temporal_pos is not None:
            assert isinstance(start_latent, int)
            ram_tok = ram_tok + self.temporal_pos[:, start_latent : start_latent + T, :].unsqueeze(2).to(dtype=ram_tok.dtype)
        return ram_tok, global_prev_idx

    def _encode_video_tokens(
        self,
        latents: Tensor,
        action_tokens: Tensor,
        *,
        start_latent: int | Tensor,
    ) -> Tensor:
        """Encode ``(latents, action_tokens)`` -> ``(B, T, H*W, D)``."""
        B, _, T, H, W = latents.shape
        vid = rearrange(latents, "b c t h w -> b t (h w) c")
        vid = self.input_proj(vid)
        if self.spatial_position_encoding == "learned" and self.spatial_coord_proj is not None:
            coords = self._spatial_coords(H, W, latents.device).to(dtype=vid.dtype)
            vid = vid + self.spatial_coord_proj(coords).view(1, 1, H * W, self.d_model)
        if self.position_encoding == "learned" and self.temporal_pos is not None:
            assert isinstance(start_latent, int)
            vid = vid + self.temporal_pos[:, start_latent : start_latent + T, :].unsqueeze(2).to(dtype=vid.dtype)
        return vid + action_tokens.unsqueeze(2).to(dtype=vid.dtype)

    def _decode_ram_output(
        self,
        ram_hidden: Tensor,
        global_prev_idx: Tensor,
        *,
        ram_input_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Decode ``ram_hidden: (B, T, R, D)`` -> ``(logits (B, T, total_classes), state_tokens)``."""
        B, T, _, _ = ram_hidden.shape
        normed = self.ram_final_norm(ram_hidden)
        if self.ram_chunked:
            assert (
                self.ram_chunk_bottlenecks is not None
                and self.ram_chunk_value_heads is not None
                and self.ram_chunk_stay_heads is not None
            )
            chunk_states: list[Tensor] = []
            chunk_logits: list[Tensor] = []
            chunk_stays: list[Tensor] = []
            for c_idx in range(self.num_ram_tokens):
                h_c = self.ram_state_norm(F.silu(self.ram_chunk_bottlenecks[c_idx](normed[:, :, c_idx, :])))
                chunk_states.append(h_c)
                chunk_logits.append(self.ram_chunk_value_heads[c_idx](h_c))
                chunk_stays.append(self.ram_chunk_stay_heads[c_idx](h_c))
            state_tokens = torch.stack(chunk_states, dim=2)  # (B, T, R, ram_head_dim)
            logits = torch.cat(chunk_logits, dim=-1)         # (B, T, total_classes)
            stay_bias = torch.cat(chunk_stays, dim=-1).to(dtype=logits.dtype)  # (B, T, N_addr)
        else:
            assert (
                self.ram_state_proj is not None
                and self.ram_decoder_bottleneck is not None
                and self.ram_value_head is not None
                and self.ram_stay_gate_head is not None
            )
            state_tokens = self.ram_state_norm(self.ram_state_proj(normed))
            state_flat = state_tokens.reshape(B, T, self.num_ram_tokens * self.ram_state_dim)
            logits = self.ram_value_head(self.ram_decoder_bottleneck(state_flat))
            stay_bias = self.ram_stay_gate_head(state_flat).to(dtype=logits.dtype)

        if ram_input_mask is not None:
            stay_bias = stay_bias * ram_input_mask.to(device=logits.device, dtype=logits.dtype).view(B, T, 1)
        logits = logits.scatter_add(dim=2, index=global_prev_idx, src=stay_bias)
        return logits, state_tokens

    def _decode_video_output(
        self,
        video_hidden: Tensor,
        *,
        cond_video: Tensor,
        num_latents: int,
        height: int,
        width: int,
    ) -> Tensor:
        """Decode ``video_hidden: (B, T*H*W, D)`` -> ``(B, C, T, H, W)``."""
        video_tpl = height * width
        shift, scale = self.final_mod(cond_video).chunk(2, dim=-1)
        shift_exp = shift.unsqueeze(2).expand(-1, -1, video_tpl, -1).reshape(video_hidden.shape)
        scale_exp = scale.unsqueeze(2).expand(-1, -1, video_tpl, -1).reshape(video_hidden.shape)
        h = self.final_norm(video_hidden) * (1.0 + scale_exp) + shift_exp
        out = self.output_proj(h)
        return rearrange(out, "b (t h w) c -> b c t h w", t=num_latents, h=height, w=width).contiguous()

    # ------------------------------------------------------------------
    # Parallel training forward & RAM categorical loss
    # ------------------------------------------------------------------

    def forward(
        self,
        latents: Tensor,
        prev_ram: Tensor,
        actions: Tensor,
        timesteps: Tensor,
        *,
        action_mask: Tensor | None = None,
        ram_input_mask: Tensor | None = None,
    ) -> VideoRamJointOutput:
        """Parallel causal forward supervising both RAM categorical logits & video velocities.

        Parameters
        ----------
        latents:
            ``(B, C, T, H, W)`` noisy video latents for frames ``0 .. T-1``.
        prev_ram:
            ``(B, T, N_addr)`` uint8 previous-frame RAM bytes ``ram[t - 1]`` for each slot ``t``.
        actions:
            ``(B, T, action_frame_count)`` (or ``(B, T)`` when ``action_frame_count == 1``)
            actions ``action[t]`` that produced frame ``t``.
        timesteps:
            Per-frame video Diffusion Forcing timesteps ``(B, T)`` (or scalar/1D).
            RAM tokens always use clean timestep ``0.0``.
        action_mask:
            Optional ``(B, T)`` float mask for action dropout.
        ram_input_mask:
            Optional ``(B, T)`` float mask (``1.0`` keep input RAM, ``0.0`` replace with
            learned mask embedding & disable stay-gate so RAM head must read video history).
        """
        if latents.ndim != 5:
            raise ValueError(f"Expected latents (B, C, T, H, W), got {tuple(latents.shape)}")
        B, C, T, H, W = latents.shape
        if C != self.latent_channels:
            raise ValueError(f"Expected {self.latent_channels} latent channels, got {C}")
        if prev_ram.shape != (B, T, self.n_addresses):
            raise ValueError(f"Expected prev_ram {(B, T, self.n_addresses)}, got {tuple(prev_ram.shape)}")
        if actions.ndim == 2 and self.action_frame_count == 1:
            actions = actions.unsqueeze(-1)
        if actions.shape != (B, T, self.action_frame_count):
            raise ValueError(
                f"Expected actions {(B, T, self.action_frame_count)}, got {tuple(actions.shape)}"
            )
        self._validate_actions(actions)

        action_tokens = self._encode_actions(actions, dtype=latents.dtype, action_mask=action_mask)
        ram_tok, global_prev_idx = self._encode_ram_tokens(
            prev_ram,
            action_tokens,
            start_latent=0,
            ram_input_mask=ram_input_mask,
        )
        vid_tok = self._encode_video_tokens(latents, action_tokens, start_latent=0)

        tpf = self._tokens_per_frame(H, W)
        tokens = torch.cat((ram_tok, vid_tok), dim=2).reshape(B, T * tpf, self.d_model)

        zero_t = torch.zeros((B, T), device=latents.device, dtype=latents.dtype)
        cond_ram = self._encode_timesteps(
            zero_t, batch_size=B, num_latents=T, device=latents.device, dtype=tokens.dtype
        )
        cond_video = self._encode_timesteps(
            timesteps, batch_size=B, num_latents=T, device=latents.device, dtype=tokens.dtype
        )

        temporal_positions = self._joint_temporal_positions(
            H, W, start_latent=0, num_latents=T, device=latents.device
        )
        spatial_positions = (
            self._joint_spatial_positions(H, W, num_latents=T, device=latents.device)
            if self.spatial_position_encoding == "rope"
            else None
        )
        attention_mask, block_mask = self._joint_attention_masks(
            num_latents=T, height=H, width=W, device=latents.device, dtype=tokens.dtype
        )

        video_tpl = H * W
        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                tokens = _grad_checkpoint(
                    block,
                    tokens,
                    cond_ram=cond_ram,
                    cond_video=cond_video,
                    num_ram_tokens=self.num_ram_tokens,
                    video_tokens_per_latent=video_tpl,
                    temporal_positions=temporal_positions,
                    spatial_positions=spatial_positions,
                    attention_mask=attention_mask,
                    block_mask=block_mask,
                    use_reentrant=False,
                )
            else:
                tokens = block(
                    tokens,
                    cond_ram=cond_ram,
                    cond_video=cond_video,
                    num_ram_tokens=self.num_ram_tokens,
                    video_tokens_per_latent=video_tpl,
                    temporal_positions=temporal_positions,
                    spatial_positions=spatial_positions,
                    attention_mask=attention_mask,
                    block_mask=block_mask,
                )

        tokens_grid = tokens.reshape(B, T, tpf, self.d_model)
        ram_hidden = tokens_grid[:, :, : self.num_ram_tokens, :]
        vid_hidden = tokens_grid[:, :, self.num_ram_tokens :, :].reshape(B, T * video_tpl, self.d_model)

        ram_logits, ram_state_tokens = self._decode_ram_output(
            ram_hidden, global_prev_idx, ram_input_mask=ram_input_mask
        )
        velocity = self._decode_video_output(
            vid_hidden, cond_video=cond_video, num_latents=T, height=H, width=W
        )
        return VideoRamJointOutput(
            velocity=velocity,
            ram_logits=ram_logits,
            ram_state_tokens=ram_state_tokens,
        )

    def ram_categorical_loss(
        self,
        logits: Tensor,
        target_ram: Tensor,
        *,
        prev_ram: Tensor | None = None,
        alt_prev_ram: Tensor | None = None,
        focal_gamma: float = 1.0,
        change_boost: float = 5.0,
    ) -> Tensor:
        """Vectorized per-address focal CE with mean-normalized changed-byte boost."""
        B, T, _ = target_ram.shape
        BT = B * T
        logits_f = logits.float().reshape(BT, self.total_classes)
        global_targets = self.raw_to_global_indices(target_ram).reshape(BT, self.n_addresses)

        addr = self.address_of.unsqueeze(0).expand(BT, -1)
        max_per_addr = torch.full((BT, self.n_addresses), -1e30, device=logits.device, dtype=torch.float32)
        max_per_addr.scatter_reduce_(1, addr, logits_f, reduce="amax", include_self=False)

        stabilized = (logits_f - max_per_addr.gather(1, addr)).exp()
        sum_exp = torch.zeros((BT, self.n_addresses), device=logits.device, dtype=torch.float32)
        sum_exp.scatter_add_(1, addr, stabilized)
        log_partition = max_per_addr + sum_exp.clamp_min(1e-30).log()

        target_logits = logits_f.gather(1, global_targets)
        log_p_t = (target_logits - log_partition).clamp_max(0.0)

        if focal_gamma > 0.0:
            p_t = log_p_t.exp()
            nll = -((1.0 - p_t) ** float(focal_gamma)) * log_p_t
        else:
            nll = -log_p_t

        if prev_ram is not None and change_boost > 0.0:
            changed = target_ram.long() != prev_ram.long()
            if alt_prev_ram is not None:
                changed = changed | (target_ram.long() != alt_prev_ram.long())
            changed = changed.reshape(BT, self.n_addresses)
            weight = 1.0 + float(change_boost) * changed.float()
            weight = weight / weight.mean().clamp_min(1e-6)
            return (nll * weight).mean()
        return nll.mean()

    # ------------------------------------------------------------------
    # Rolling KV-cache inference API (compile-safe, zero-recompile)
    # ------------------------------------------------------------------

    def encode_history(
        self,
        history_latents: Tensor,
        history_prev_ram: Tensor,
        history_actions: Tensor,
        *,
        history_timestep: float = 0.0,
    ) -> JointHistoryCache:
        """Prefill history frames ``[0 .. ctx - 1]`` into per-layer K/V cache."""
        if history_latents.ndim != 5:
            raise ValueError(f"Expected history_latents (B, C, T, H, W), got {tuple(history_latents.shape)}")
        B, C, T, H, W = history_latents.shape
        if C != self.latent_channels or T < 1:
            raise ValueError(f"Invalid history_latents shape {tuple(history_latents.shape)}")
        if history_prev_ram.shape != (B, T, self.n_addresses):
            raise ValueError(
                f"Expected history_prev_ram {(B, T, self.n_addresses)}, got {tuple(history_prev_ram.shape)}"
            )
        if history_actions.ndim == 2 and self.action_frame_count == 1:
            history_actions = history_actions.unsqueeze(-1)
        if history_actions.shape != (B, T, self.action_frame_count):
            raise ValueError(
                f"Expected history_actions {(B, T, self.action_frame_count)}, got {tuple(history_actions.shape)}"
            )
        self._validate_actions(history_actions)

        action_tokens = self._encode_actions(history_actions, dtype=history_latents.dtype)
        ram_tok, _ = self._encode_ram_tokens(history_prev_ram, action_tokens, start_latent=0)
        vid_tok = self._encode_video_tokens(history_latents, action_tokens, start_latent=0)

        tpf = self._tokens_per_frame(H, W)
        tokens = torch.cat((ram_tok, vid_tok), dim=2).reshape(B, T * tpf, self.d_model)

        zero_t = torch.zeros((B, T), device=history_latents.device, dtype=history_latents.dtype)
        cond_ram = self._encode_timesteps(
            zero_t, batch_size=B, num_latents=T, device=history_latents.device, dtype=tokens.dtype
        )
        if float(history_timestep) == 0.0:
            cond_video = cond_ram
        else:
            hist_t = torch.full(
                (B, T), float(history_timestep), device=history_latents.device, dtype=history_latents.dtype
            )
            cond_video = self._encode_timesteps(
                hist_t, batch_size=B, num_latents=T, device=history_latents.device, dtype=tokens.dtype
            )
        temporal_positions = self._joint_temporal_positions(
            H, W, start_latent=0, num_latents=T, device=history_latents.device
        )
        spatial_positions = (
            self._joint_spatial_positions(H, W, num_latents=T, device=history_latents.device)
            if self.spatial_position_encoding == "rope"
            else None
        )
        attention_mask, block_mask = self._joint_attention_masks(
            num_latents=T, height=H, width=W, device=history_latents.device, dtype=tokens.dtype
        )

        video_tpl = H * W
        cache: list[Tensor] = []
        for block in self.blocks:
            tokens, (pk, pv) = block(
                tokens,
                cond_ram=cond_ram,
                cond_video=cond_video,
                num_ram_tokens=self.num_ram_tokens,
                video_tokens_per_latent=video_tpl,
                temporal_positions=temporal_positions,
                spatial_positions=spatial_positions,
                attention_mask=attention_mask,
                block_mask=block_mask,
                use_cache=True,
            )
            cache.extend((pk.contiguous(), pv.contiguous()))
        return tuple(cache)

    def step_ram_cached(
        self,
        prev_ram: Tensor,
        next_action: Tensor,
        history_cache: JointHistoryCache,
        *,
        position: int | Tensor,
    ) -> tuple[Tensor, Tensor, JointHistoryCache]:
        """Predict frame ``position``'s RAM logits & commit its ``R`` K/V tokens."""
        B, T, _ = prev_ram.shape
        if T != 1:
            raise ValueError(f"step_ram_cached expects T=1, got {T}")
        if next_action.ndim == 2 and self.action_frame_count == 1:
            next_action = next_action.unsqueeze(-1)
        self._validate_actions(next_action)

        ref_dtype = history_cache[0].dtype
        action_tokens = self._encode_actions(next_action, dtype=ref_dtype)
        ram_tok, global_prev_idx = self._encode_ram_tokens(
            prev_ram, action_tokens, start_latent=position
        )
        tokens = ram_tok.reshape(B, self.num_ram_tokens, self.d_model)

        zero_t = torch.zeros((B, 1), device=prev_ram.device, dtype=torch.float32)
        cond_ram = self._encode_timesteps(
            zero_t, batch_size=B, num_latents=1, device=prev_ram.device, dtype=tokens.dtype
        )
        temporal_positions = self._ram_temporal_positions(
            start_latent=position, num_latents=1, device=prev_ram.device
        )
        spatial_positions = (
            torch.zeros((self.num_ram_tokens, 2), device=prev_ram.device, dtype=torch.long)
            if self.spatial_position_encoding == "rope"
            else None
        )

        updated_cache: list[Tensor] = []
        for idx, block in enumerate(self.blocks):
            past_kv = (history_cache[2 * idx], history_cache[2 * idx + 1])
            tokens, (pk, pv) = block(
                tokens,
                cond_ram=cond_ram,
                cond_video=None,
                num_ram_tokens=self.num_ram_tokens,
                temporal_positions=temporal_positions,
                spatial_positions=spatial_positions,
                past_key_value=past_kv,
                use_cache=True,
            )
            updated_cache.extend((pk.contiguous(), pv.contiguous()))

        ram_hidden = tokens.reshape(B, 1, self.num_ram_tokens, self.d_model)
        ram_logits, ram_state_tokens = self._decode_ram_output(ram_hidden, global_prev_idx)
        return ram_logits, ram_state_tokens, tuple(updated_cache)

    def predict_video_velocity_cached(
        self,
        noisy_future: Tensor,
        future_actions: Tensor,
        timesteps: Tensor,
        cache_with_ram: JointHistoryCache,
        *,
        position: int | Tensor,
        action_mask: Tensor | None = None,
    ) -> Tensor:
        """Evaluate video velocity for 1 noisy frame attending to ``cache_with_ram``."""
        if noisy_future.ndim != 5 or noisy_future.shape[2] != 1:
            raise ValueError(f"Expected noisy_future (B, C, 1, H, W), got {tuple(noisy_future.shape)}")
        B, C, _, H, W = noisy_future.shape
        if C != self.latent_channels:
            raise ValueError(f"Expected {self.latent_channels} latent channels, got {C}")
        if future_actions.ndim == 2 and self.action_frame_count == 1:
            future_actions = future_actions.unsqueeze(-1)
        self._validate_actions(future_actions)

        action_tokens = self._encode_actions(future_actions, dtype=noisy_future.dtype, action_mask=action_mask)
        vid_tok = self._encode_video_tokens(noisy_future, action_tokens, start_latent=position)
        video_tpl = H * W
        tokens = vid_tok.reshape(B, video_tpl, self.d_model)

        cond_video = self._encode_timesteps(
            timesteps, batch_size=B, num_latents=1, device=noisy_future.device, dtype=tokens.dtype
        )
        temporal_positions = self._video_temporal_positions(
            H, W, start_latent=position, num_latents=1, device=noisy_future.device
        )
        spatial_positions = (
            self._video_spatial_positions_single(H, W, noisy_future.device)
            if self.spatial_position_encoding == "rope"
            else None
        )

        for idx, block in enumerate(self.blocks):
            past_kv = (cache_with_ram[2 * idx], cache_with_ram[2 * idx + 1])
            tokens = block(
                tokens,
                cond_ram=None,
                cond_video=cond_video,
                video_tokens_per_latent=video_tpl,
                temporal_positions=temporal_positions,
                spatial_positions=spatial_positions,
                past_key_value=past_kv,
                use_cache=False,
            )

        return self._decode_video_output(
            tokens, cond_video=cond_video, num_latents=1, height=H, width=W
        )

    def append_video_cached(
        self,
        clean_future: Tensor,
        future_actions: Tensor,
        cache_with_ram: JointHistoryCache,
        *,
        position: int | Tensor,
        max_cache_tokens: int | None = None,
        history_timestep: float = 0.0,
        evict_prefix_start: int = 0,
        evict_prefix_end: int = 0,
        evict_tail_start: int = 0,
    ) -> JointHistoryCache:
        """Commit denoised frame ``position``'s video K/V tokens and apply symmetric or asymmetric eviction."""
        if clean_future.ndim != 5 or clean_future.shape[2] != 1:
            raise ValueError(f"Expected clean_future (B, C, 1, H, W), got {tuple(clean_future.shape)}")
        B, _, _, H, W = clean_future.shape
        if future_actions.ndim == 2 and self.action_frame_count == 1:
            future_actions = future_actions.unsqueeze(-1)
        self._validate_actions(future_actions)

        action_tokens = self._encode_actions(future_actions, dtype=clean_future.dtype)
        vid_tok = self._encode_video_tokens(clean_future, action_tokens, start_latent=position)
        video_tpl = H * W
        tokens = vid_tok.reshape(B, video_tpl, self.d_model)

        hist_t = torch.full(
            (B, 1), float(history_timestep), device=clean_future.device, dtype=clean_future.dtype
        )
        cond_video = self._encode_timesteps(
            hist_t, batch_size=B, num_latents=1, device=clean_future.device, dtype=tokens.dtype
        )
        temporal_positions = self._video_temporal_positions(
            H, W, start_latent=position, num_latents=1, device=clean_future.device
        )
        spatial_positions = (
            self._video_spatial_positions_single(H, W, clean_future.device)
            if self.spatial_position_encoding == "rope"
            else None
        )

        use_asymmetric_evict = evict_tail_start > 0
        updated_cache: list[Tensor] = []
        for idx, block in enumerate(self.blocks):
            past_kv = (cache_with_ram[2 * idx], cache_with_ram[2 * idx + 1])
            tokens, (pk, pv) = block(
                tokens,
                cond_ram=None,
                cond_video=cond_video,
                video_tokens_per_latent=video_tpl,
                temporal_positions=temporal_positions,
                spatial_positions=spatial_positions,
                past_key_value=past_kv,
                use_cache=True,
            )
            if use_asymmetric_evict:
                if evict_prefix_end > evict_prefix_start:
                    pk = torch.cat((pk[:, :, evict_prefix_start:evict_prefix_end], pk[:, :, evict_tail_start:]), dim=2)
                    pv = torch.cat((pv[:, :, evict_prefix_start:evict_prefix_end], pv[:, :, evict_tail_start:]), dim=2)
                else:
                    pk = pk[:, :, evict_tail_start:]
                    pv = pv[:, :, evict_tail_start:]
            elif max_cache_tokens is not None and pk.shape[2] > max_cache_tokens:
                pk = pk[:, :, -max_cache_tokens:]
                pv = pv[:, :, -max_cache_tokens:]
            updated_cache.extend((pk.contiguous(), pv.contiguous()))
        return tuple(updated_cache)

    def init_rolling_cache(
        self,
        history_latents: Tensor,
        history_prev_ram: Tensor,
        history_actions: Tensor,
        last_ram: Tensor,
        *,
        max_cache_latents: int | None = None,
        max_ram_latents: int | None = None,
        history_timestep: float = 0.0,
    ) -> VideoRamJointRollingCache:
        """Prefill unified rolling cache from seed frames ``[seed_start .. rollout_start - 1]``.

        When ``max_ram_latents > max_cache_latents``, frames older than the most
        recent ``max_cache_latents`` drop their ``H * W`` video tokens while
        retaining their ``R`` RAM tokens in the KV prefix.
        """
        if self.position_encoding != "temporal_rope":
            raise ValueError("Rolling KV cache requires position_encoding='temporal_rope'")
        _, _, ctx, height, width = history_latents.shape
        cap_v = int(max_cache_latents) if max_cache_latents is not None else int(ctx)
        if cap_v < 1:
            raise ValueError(f"max_cache_latents must be >= 1, got {cap_v}")
        cap_r = max(cap_v, int(max_ram_latents) if max_ram_latents is not None else cap_v)
        if ctx > cap_r:
            history_latents = history_latents[:, :, -cap_r:]
            history_prev_ram = history_prev_ram[:, -cap_r:]
            history_actions = history_actions[:, -cap_r:]
            ctx = cap_r
        if last_ram.ndim == 2:
            last_ram = last_ram.unsqueeze(1)
        kv = self.encode_history(
            history_latents,
            history_prev_ram,
            history_actions,
            history_timestep=history_timestep,
        )
        cached_ram_only = 0
        cached_full = int(ctx)
        if ctx > cap_v:
            extra = ctx - cap_v
            tpf = self._tokens_per_frame(height, width)
            old_tokens = extra * tpf
            trimmed: list[Tensor] = []
            for t in kv:
                b, heads, _, head_dim = t.shape
                old_ram = t[:, :, :old_tokens, :].reshape(b, heads, extra, tpf, head_dim)[
                    :, :, :, : self.num_ram_tokens, :
                ].reshape(b, heads, extra * self.num_ram_tokens, head_dim)
                recent_full = t[:, :, old_tokens:, :]
                trimmed.append(torch.cat((old_ram, recent_full), dim=2).contiguous())
            kv = tuple(trimmed)
            cached_ram_only = extra
            cached_full = cap_v
        return VideoRamJointRollingCache(
            kv=kv,
            current_ram=last_ram.to(device=history_latents.device, dtype=torch.uint8).clone(
                memory_format=torch.contiguous_format
            ),
            next_position=int(ctx),
            cached_latents=cached_full,
            max_cache_latents=cap_v,
            height=int(height),
            width=int(width),
            cached_ram_only_latents=cached_ram_only,
            max_ram_latents=cap_r,
            history_timestep=float(history_timestep),
        )

    def step_rolling_cache(
        self,
        next_action: Tensor,
        rolling_cache: VideoRamJointRollingCache,
        *,
        ode_steps: int = 8,
        ode_sampler: str = "heun",
        autocast_ctx=None,
        initial_noise: Tensor | None = None,
        cfg_scale: float = 1.0,
        history_timestep: float | None = None,
        return_ram: bool = False,
    ) -> tuple[Tensor, VideoRamJointRollingCache] | tuple[Tensor, Tensor, VideoRamJointRollingCache]:
        """Advance BOTH RAM and Video by 1 closed-loop frame using the shared rolling KV cache."""
        if next_action.ndim == 2 and self.action_frame_count == 1:
            next_action = next_action.unsqueeze(-1)
        B = next_action.shape[0]
        device = next_action.device
        ctx_mgr = autocast_ctx if autocast_ctx is not None else nullcontext
        pos_t = torch.tensor(rolling_cache.next_position, device=device, dtype=torch.long)
        eff_hist_t = (
            float(history_timestep)
            if history_timestep is not None
            else float(rolling_cache.history_timestep)
        )

        # 1) Predict next RAM bytes ONCE at clean t=0 & commit R RAM K/V tokens.
        with ctx_mgr():
            ram_logits, _, cache_with_ram = self.step_ram_cached(
                rolling_cache.current_ram,
                next_action,
                rolling_cache.kv,
                position=pos_t,
            )
            pred_ram = self.logits_to_values(ram_logits).contiguous()

        # 2) Denoise the 1 video frame attending to cache_with_ram (past Video+RAM + current RAM).
        if initial_noise is None:
            x = torch.randn(
                B,
                self.latent_channels,
                1,
                rolling_cache.height,
                rolling_cache.width,
                device=device,
                dtype=torch.float32,
            )
        else:
            x = initial_noise.to(device=device, dtype=torch.float32)

        use_cfg = abs(float(cfg_scale) - 1.0) > 1e-6
        zero_mask = torch.zeros((B, 1), device=device, dtype=x.dtype) if use_cfg else None

        def _velocity_fn(x_cur: Tensor, t: Tensor) -> Tensor:
            x_c = x_cur.contiguous()
            with ctx_mgr():
                v_cond = self.predict_video_velocity_cached(
                    x_c,
                    next_action,
                    t,
                    cache_with_ram,
                    position=pos_t,
                )
                if use_cfg:
                    v_uncond = self.predict_video_velocity_cached(
                        x_c,
                        next_action,
                        t,
                        cache_with_ram,
                        position=pos_t,
                        action_mask=zero_mask,
                    )
                    return (v_uncond + float(cfg_scale) * (v_cond - v_uncond)).to(dtype=x_cur.dtype)
                return v_cond.to(dtype=x_cur.dtype)

        pred_video = integrate_flow_ode(
            x,
            ode_steps=ode_steps,
            velocity_fn=_velocity_fn,
            sampler=ode_sampler,
        )

        # 3) Commit denoised video frame & apply symmetric or asymmetric eviction.
        max_v = rolling_cache.max_cache_latents
        max_r = rolling_cache.effective_max_ram_latents
        max_extra_r = max(0, max_r - max_v)
        r = self.num_ram_tokens
        hw = rolling_cache.height * rolling_cache.width

        next_cached_full = rolling_cache.cached_latents + 1
        next_cached_ram_only = rolling_cache.cached_ram_only_latents
        evict_prefix_start = 0
        evict_prefix_end = 0
        evict_tail_start = 0
        max_tokens: int | None = None

        if next_cached_full > max_v:
            next_cached_full = max_v
            if max_extra_r == 0:
                max_tokens = max_v * (r + hw)
            else:
                old_ram_tok = rolling_cache.cached_ram_only_latents * r
                next_cached_ram_only = rolling_cache.cached_ram_only_latents + 1
                if next_cached_ram_only > max_extra_r:
                    next_cached_ram_only = max_extra_r
                    evict_prefix_start = r
                else:
                    evict_prefix_start = 0
                evict_prefix_end = old_ram_tok + r
                evict_tail_start = old_ram_tok + r + hw

        with ctx_mgr():
            new_kv = self.append_video_cached(
                pred_video.to(dtype=cache_with_ram[0].dtype),
                next_action,
                cache_with_ram,
                position=pos_t,
                max_cache_tokens=max_tokens,
                history_timestep=eff_hist_t,
                evict_prefix_start=evict_prefix_start,
                evict_prefix_end=evict_prefix_end,
                evict_tail_start=evict_tail_start,
            )

        next_cache = VideoRamJointRollingCache(
            kv=new_kv,
            current_ram=pred_ram,
            next_position=rolling_cache.next_position + 1,
            cached_latents=next_cached_full,
            max_cache_latents=max_v,
            height=rolling_cache.height,
            width=rolling_cache.width,
            cached_ram_only_latents=next_cached_ram_only,
            max_ram_latents=max_r,
            history_timestep=eff_hist_t,
        )
        if return_ram:
            return pred_video, pred_ram, next_cache
        return pred_video, next_cache

    def compile_cached_inference(self) -> None:
        """Compile the hot rolling KV-cache methods with zero-recompile static shapes."""
        self.step_ram_cached = torch.compile(self.step_ram_cached)  # type: ignore[method-assign]
        self.predict_video_velocity_cached = torch.compile(self.predict_video_velocity_cached)  # type: ignore[method-assign]
        self.append_video_cached = torch.compile(self.append_video_cached)  # type: ignore[method-assign]
