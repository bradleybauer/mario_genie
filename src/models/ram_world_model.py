"""Standalone causal autoregressive RAM World Model for NES gameplay.

Models exact discrete NES RAM state transitions ``(ram_t, action_{t+1}) -> ram_{t+1}``
using a causal RoPE Transformer with:
  - Per-address categorical embeddings concatenated with exact 8 binary bits
    (exposing 6502 bitflags, BCD digits, counters, and signed velocities directly).
  - Compact bottleneck ``state_tokens`` ``(B, T, num_state_tokens, state_dim)``
    that capture the full transition belief state (ready to condition a downstream
    Video+Audio DiT without retraining the RAM encoder).
  - Per-address residual **stay-gate** logit bias on the previous frame's byte
    class so the model starts at the ~95.4% copy-previous baseline and focuses
    capacity on the ~4.6% bytes that actually change each frame.
  - Vectorized changed-byte weighted focal cross-entropy (computed in float32).
  - Exact rolling KV-cache inference (``init_rolling_cache`` / ``step_rolling_cache``)
    at >500 FPS with compile-safe tensor positions and contiguous KV buffers.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from diffusers.models.attention import FeedForward
from diffusers.models.normalization import RMSNorm
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

from src.models.video_world_model import _apply_temporal_rope


RAMHistoryCache = tuple[Tensor, ...]


@dataclass(frozen=True)
class RAMWorldModelOutput:
    logits: Tensor                  # (B, T_out, total_classes)
    state_tokens: Tensor            # (B, T_out, num_state_tokens, state_dim)
    rollout_input_ram: Tensor | None = None  # (B, K, N_addr) when rollout_frames > 1


@dataclass(frozen=True)
class RAMRollingCache:
    """Persistent sliding-window KV cache for causal RAM World Model rollout."""

    kv: RAMHistoryCache
    next_position: int
    cached_frames: int
    max_cache_frames: int
    last_ram: Tensor        # (B, 1, N_addr) uint8 / long


# Semantic SMB1 RAM groups used for interpretable rollout evaluation.
SMB1_SEMANTIC_GROUPS: dict[str, tuple[int, ...]] = {
    "player": (
        0x0001, 0x0003, 0x000E, 0x001D, 0x0033, 0x0045,
        0x0057, 0x006D, 0x0086, 0x009F, 0x00B5, 0x00CE,
        0x0400, 0x0433, 0x0490, 0x0700, 0x0714, 0x0754, 0x0756,
    ),
    "timers_hud": (
        0x0009, 0x077F, 0x0781, 0x0782, 0x0783, 0x0784,
        0x0787, 0x079E, 0x079F, 0x07A0,
        0x07F8, 0x07F9, 0x07FA,
    ),
    "enemies": (
        0x0016, 0x0017, 0x0018, 0x0019, 0x001A,
        0x006E, 0x006F, 0x0070, 0x0071, 0x0072,
        0x0087, 0x0088, 0x0089, 0x008A, 0x008B,
        0x00CF, 0x00D0, 0x00D1, 0x00D2, 0x00D3,
        0x0491,
    ),
    "score_world": (
        0x075A, 0x075C, 0x075F, 0x0760, 0x0770, 0x0773, 0x0776,
        0x07DE, 0x07DF, 0x07E0, 0x07E1, 0x07E2, 0x07E3,
        0x07ED, 0x07EE,
    ),
    "audio": (
        0x00FA, 0x00FB, 0x00FC, 0x00FD, 0x00FE, 0x00FF,
    ),
}


def build_semantic_column_indices(kept_addresses: list[int]) -> dict[str, list[int]]:
    """Map SMB1 semantic group names -> column indices into normalized ``ram``."""
    addr_to_col = {int(addr): col for col, addr in enumerate(kept_addresses)}
    groups: dict[str, list[int]] = {}
    for group_name, addrs in SMB1_SEMANTIC_GROUPS.items():
        cols = [addr_to_col[a] for a in addrs if a in addr_to_col]
        if cols:
            groups[group_name] = cols
    return groups


class RAMCausalSelfAttention(nn.Module):
    """Single-token-per-frame causal self-attention with RoPE, QK RMSNorm & KV cache."""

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
        batch, seq_len, _ = x.shape
        return x.reshape(batch, seq_len, self.heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        hidden_states: Tensor,
        *,
        temporal_positions: Tensor,
        past_key_value: tuple[Tensor, Tensor] | None = None,
        use_cache: bool = False,
    ) -> Tensor | tuple[Tensor, tuple[Tensor, Tensor]]:
        query = self.norm_q(self._split_heads(self.to_q(hidden_states)))
        key = self.norm_k(self._split_heads(self.to_k(hidden_states)))
        value = self._split_heads(self.to_v(hidden_states))

        query = _apply_temporal_rope(query, temporal_positions)
        key = _apply_temporal_rope(key, temporal_positions)

        if past_key_value is not None:
            past_key, past_value = past_key_value
            key = torch.cat((past_key, key), dim=2)
            value = torch.cat((past_value, value), dim=2)
            # Single-frame query (or causal suffix) attending to all cached past frames:
            is_causal = False
            attn_mask: Tensor | None = None
            if query.shape[2] > 1:
                q_len = int(query.shape[2])
                past_len = int(past_key.shape[2])
                q_idx = torch.arange(q_len, device=query.device).unsqueeze(1)
                k_idx = torch.arange(q_len, device=query.device).unsqueeze(0)
                blocked_new = k_idx > q_idx
                blocked_past = torch.zeros((q_len, past_len), device=query.device, dtype=torch.bool)
                blocked = torch.cat((blocked_past, blocked_new), dim=1)
                attn_mask = torch.zeros(blocked.shape, device=query.device, dtype=query.dtype)
                attn_mask = attn_mask.masked_fill(blocked, torch.finfo(query.dtype).min).unsqueeze(0).unsqueeze(0)
        else:
            is_causal = query.shape[2] > 1
            attn_mask = None

        present = (key, value)
        out = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
        )
        batch = out.shape[0]
        out = out.transpose(1, 2).reshape(batch, -1, self.inner_dim)
        out = self.to_out[0](out)
        out = self.to_out[1](out)
        if use_cache:
            return out, present
        return out


class RAMTransformerBlock(nn.Module):
    """Pre-norm causal Transformer block for RAM state dynamics."""

    def __init__(
        self,
        *,
        d_model: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = RAMCausalSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = FeedForward(d_model, inner_dim=int(d_model * mlp_ratio), dropout=dropout)

    def forward(
        self,
        tokens: Tensor,
        *,
        temporal_positions: Tensor,
        past_key_value: tuple[Tensor, Tensor] | None = None,
        use_cache: bool = False,
    ) -> Tensor | tuple[Tensor, tuple[Tensor, Tensor]]:
        attn_out = self.self_attn(
            self.norm1(tokens),
            temporal_positions=temporal_positions,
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


class RAMWorldModel(nn.Module):
    """Causal autoregressive NES RAM World Model ``(ram_t, action_{t+1}) -> ram_{t+1}``."""

    def __init__(
        self,
        *,
        values_per_address: list[list[int]],
        num_actions: int,
        action_values: list[int] | None = None,
        embed_dim: int = 8,
        use_binary_bits: bool = True,
        d_model: int = 384,
        num_layers: int = 6,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        action_dim: int = 40,
        num_state_tokens: int = 4,
        state_dim: int = 128,
        head_dim: int = 192,
        stay_gate_init_bias: float = 3.0,
    ) -> None:
        super().__init__()
        if not values_per_address:
            raise ValueError("values_per_address must be non-empty")
        if num_actions <= 0:
            raise ValueError("num_actions must be positive")
        if d_model <= 0 or num_layers <= 0 or num_heads <= 0:
            raise ValueError("d_model, num_layers, and num_heads must be positive")
        if num_state_tokens <= 0 or state_dim <= 0 or head_dim <= 0:
            raise ValueError("num_state_tokens, state_dim, and head_dim must be positive")

        n_addresses = len(values_per_address)
        cardinalities = [len(v) for v in values_per_address]
        total_classes = sum(cardinalities)

        self.n_addresses = n_addresses
        self.num_actions = num_actions
        self.embed_dim = embed_dim
        self.use_binary_bits = bool(use_binary_bits)
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.num_state_tokens = num_state_tokens
        self.state_dim = state_dim
        self.head_dim = head_dim
        self.total_classes = total_classes

        # --- Categorical lookup buffers (matching RAMVAE contract) ---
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

        # Precomputed 256x8 binary bit lookup table for exact 6502 bitflag/BCD visibility
        byte_bit_lut = torch.empty((256, 8), dtype=torch.float32)
        for val in range(256):
            for bit in range(8):
                byte_bit_lut[val, bit] = float((val >> bit) & 1)
        self.register_buffer("byte_bit_lut", byte_bit_lut, persistent=False)

        if action_values is None:
            action_values = list(range(num_actions))
        if len(action_values) != num_actions:
            raise ValueError(f"action_values length {len(action_values)} != num_actions {num_actions}")
        action_bit_lut = torch.empty((num_actions, 8), dtype=torch.float32)
        for idx, value in enumerate(action_values):
            packed = int(value) & 0xFF
            for bit in range(8):
                action_bit_lut[idx, bit] = float((packed >> bit) & 1)
        self.register_buffer("action_bit_lut", action_bit_lut, persistent=False)

        # --- Per-frame RAM + action encoder ---
        self.value_embedding = nn.Embedding(total_classes, embed_dim)
        per_addr_dim = embed_dim + (8 if self.use_binary_bits else 0)
        self.ram_in = nn.Linear(n_addresses * per_addr_dim, d_model)
        self.ram_in_norm = nn.LayerNorm(d_model)

        self.action_mlp = nn.Sequential(
            nn.Linear(8, action_dim),
            nn.SiLU(),
            nn.Linear(action_dim, d_model),
        )

        # --- Causal RoPE Transformer backbone ---
        self.blocks = nn.ModuleList(
            [
                RAMTransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)

        # --- Bottleneck state tokens (also the interface for Video+Audio DiT!) ---
        self.state_proj = nn.Linear(d_model, num_state_tokens * state_dim)
        self.state_norm = nn.LayerNorm(state_dim)

        # --- Factorized categorical head + residual per-address stay-gate ---
        self.decoder_bottleneck = nn.Sequential(
            nn.Linear(num_state_tokens * state_dim, head_dim),
            nn.SiLU(),
        )
        self.value_head = nn.Linear(head_dim, total_classes)
        nn.init.normal_(self.value_head.weight, std=0.01)
        nn.init.zeros_(self.value_head.bias)

        self.stay_gate_head = nn.Linear(num_state_tokens * state_dim, n_addresses)
        nn.init.zeros_(self.stay_gate_head.weight)
        nn.init.constant_(self.stay_gate_head.bias, float(stay_gate_init_bias))

        self.gradient_checkpointing = False

    def set_gradient_checkpointing(self, enabled: bool = True) -> None:
        self.gradient_checkpointing = bool(enabled)

    # ------------------------------------------------------------------
    # Categorical helpers
    # ------------------------------------------------------------------

    def raw_to_indices(self, ram: Tensor) -> Tensor:
        """Convert raw byte values ``(B, T, N_addr)`` -> local per-address class indices."""
        B, T, N = ram.shape
        ram_long = ram.long()
        addr_idx = torch.arange(N, device=ram.device).view(1, 1, N).expand(B, T, N)
        return self.value_to_index[addr_idx, ram_long]

    def raw_to_global_indices(self, ram: Tensor) -> Tensor:
        return self.raw_to_indices(ram) + self.offsets.view(1, 1, self.n_addresses)

    def logits_to_values(self, logits: Tensor) -> Tensor:
        """Greedy argmax: ``(B, T, total_classes)`` -> ``(B, T, N_addr)`` uint8 bytes."""
        B, T, _ = logits.shape
        flat = logits.reshape(B * T, self.total_classes)
        gathered = flat[:, self.gather_indices.reshape(-1)].reshape(
            B * T, self.n_addresses, self.max_card
        )
        gathered = gathered.masked_fill(~self.gather_mask.unsqueeze(0), -1e30)
        local_argmax = gathered.argmax(dim=-1)
        global_idx = local_argmax + self.offsets.unsqueeze(0)
        return self.index_to_value[global_idx].reshape(B, T, self.n_addresses).to(torch.uint8)

    def _encode_inputs(self, ram: Tensor, next_actions: Tensor) -> tuple[Tensor, Tensor]:
        """Encode ``(ram_t, action_{t+1})`` -> ``(tokens (B, T, D), global_prev_idx (B, T, N))``."""
        B, T, N = ram.shape
        if N != self.n_addresses:
            raise ValueError(f"Expected {self.n_addresses} RAM addresses, got {N}")
        if next_actions.ndim == 3 and next_actions.shape[2] == 1:
            next_actions = next_actions.squeeze(-1)
        if next_actions.shape != (B, T):
            raise ValueError(f"Expected next_actions shape {(B, T)}, got {tuple(next_actions.shape)}")

        global_prev_idx = self.raw_to_global_indices(ram)  # (B, T, N)
        embeds = self.value_embedding(global_prev_idx)     # (B, T, N, E)
        if self.use_binary_bits:
            bits = self.byte_bit_lut[ram.long()].to(dtype=embeds.dtype)  # (B, T, N, 8)
            per_addr = torch.cat((embeds, bits), dim=-1)
        else:
            per_addr = embeds
        ram_feat = self.ram_in_norm(self.ram_in(per_addr.reshape(B, T, -1)))

        if next_actions.dtype != torch.long:
            next_actions = next_actions.long()
        act_bits = self.action_bit_lut[next_actions].to(dtype=ram_feat.dtype)
        act_feat = self.action_mlp(act_bits)
        return ram_feat + act_feat, global_prev_idx

    def _decode_outputs(
        self,
        hidden: Tensor,
        global_prev_idx: Tensor,
    ) -> RAMWorldModelOutput:
        B, T, _ = hidden.shape
        state_tokens = self.state_norm(
            self.state_proj(hidden).reshape(B, T, self.num_state_tokens, self.state_dim)
        )
        state_flat = state_tokens.reshape(B, T, self.num_state_tokens * self.state_dim)

        logits = self.value_head(self.decoder_bottleneck(state_flat))  # (B, T, total_classes)
        stay_bias = self.stay_gate_head(state_flat).to(dtype=logits.dtype)  # (B, T, N_addr)
        # Add per-address stay bias onto the previous frame's byte class logit!
        logits = logits.scatter_add(dim=2, index=global_prev_idx, src=stay_bias)
        return RAMWorldModelOutput(logits=logits, state_tokens=state_tokens)

    # ------------------------------------------------------------------
    # Forward & Loss
    # ------------------------------------------------------------------

    def _forward_prefix_with_cache(
        self,
        ram: Tensor,
        next_actions: Tensor,
    ) -> tuple[RAMWorldModelOutput, RAMHistoryCache]:
        """Parallel causal forward returning both outputs and differentiable KV cache."""
        _, T, _ = ram.shape
        tokens, global_prev_idx = self._encode_inputs(ram, next_actions)
        temporal_positions = torch.arange(T, device=ram.device, dtype=torch.long)

        cache: list[Tensor] = []
        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                def _run_cached_block(
                    blk: RAMTransformerBlock,
                    tok: Tensor,
                    tpos: Tensor,
                ) -> tuple[Tensor, Tensor, Tensor]:
                    out, (pk, pv) = blk(tok, temporal_positions=tpos, use_cache=True)
                    return out, pk, pv

                tokens, pk, pv = _grad_checkpoint(
                    _run_cached_block,
                    block,
                    tokens,
                    temporal_positions,
                    use_reentrant=False,
                )
            else:
                tokens, (pk, pv) = block(
                    tokens,
                    temporal_positions=temporal_positions,
                    use_cache=True,
                )
            cache.extend((pk.contiguous(), pv.contiguous()))

        return self._decode_outputs(self.final_norm(tokens), global_prev_idx), tuple(cache)

    def _forward_with_rollout(
        self,
        seed_ram: Tensor,
        all_next_actions: Tensor,
        *,
        rollout_frames: int,
    ) -> RAMWorldModelOutput:
        """Single DDP-safe forward: parallel teacher-forced prefix + K-step KV rollout.

        Parameters
        ----------
        seed_ram:
            ``(B, T, N_addr)`` context RAM frames ``0 .. T-1``.
        all_next_actions:
            ``(B, T + K - 1)`` actions advancing ``0->1 .. (T+K-2)->(T+K-1)``.
        rollout_frames:
            Number of closed-loop rollout targets ``K >= 1`` (step 1 is the
            final prefix transition ``T-1 -> T``; steps ``2..K`` feed back the
            model's own greedy ``argmax`` RAM predictions via the KV cache).
        """
        if rollout_frames < 1:
            raise ValueError(f"rollout_frames must be >= 1, got {rollout_frames}")
        B, T, _ = seed_ram.shape
        if all_next_actions.ndim == 3 and all_next_actions.shape[2] == 1:
            all_next_actions = all_next_actions.squeeze(-1)
        expected_actions = T + rollout_frames - 1
        if all_next_actions.shape != (B, expected_actions):
            raise ValueError(
                f"Expected all_next_actions shape {(B, expected_actions)} for T={T}, "
                f"rollout_frames={rollout_frames}, got {tuple(all_next_actions.shape)}"
            )
        if rollout_frames == 1:
            return self.forward(seed_ram, all_next_actions)

        prefix_out, kv = self._forward_prefix_with_cache(seed_ram, all_next_actions[:, :T])
        cur_ram = self.logits_to_values(prefix_out.logits[:, -1:]).detach().contiguous()

        roll_logits: list[Tensor] = [prefix_out.logits]
        roll_states: list[Tensor] = [prefix_out.state_tokens]
        roll_inputs: list[Tensor] = [seed_ram[:, -1:]]

        for offset in range(1, rollout_frames):
            step_action = all_next_actions[:, T - 1 + offset : T + offset]
            roll_inputs.append(cur_ram)
            step_logits, step_states, kv = self.step_cached(
                cur_ram,
                step_action,
                kv,
                position=T - 1 + offset,
                max_cache_frames=T,
            )
            roll_logits.append(step_logits)
            roll_states.append(step_states)
            if offset + 1 < rollout_frames:
                cur_ram = self.logits_to_values(step_logits).detach().contiguous()

        return RAMWorldModelOutput(
            logits=torch.cat(roll_logits, dim=1),
            state_tokens=torch.cat(roll_states, dim=1),
            rollout_input_ram=torch.cat(roll_inputs, dim=1),
        )

    def forward(
        self,
        ram: Tensor,
        next_actions: Tensor,
        *,
        rollout_frames: int | None = None,
    ) -> RAMWorldModelOutput:
        """Predict next-frame RAM logits for every step ``t`` in ``0..T-1`` in parallel.

        When ``rollout_frames`` > 1 is passed, also runs ``rollout_frames - 1``
        additional closed-loop KV-cached rollout steps feeding back the model's
        own predicted RAM bytes, returning concatenated logits of length
        ``T + rollout_frames - 1``.
        """
        if rollout_frames is not None and int(rollout_frames) > 1:
            return self._forward_with_rollout(ram, next_actions, rollout_frames=int(rollout_frames))

        B, T, _ = ram.shape
        tokens, global_prev_idx = self._encode_inputs(ram, next_actions)
        temporal_positions = torch.arange(T, device=ram.device, dtype=torch.long)

        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                tokens = _grad_checkpoint(
                    block,
                    tokens,
                    temporal_positions=temporal_positions,
                    use_reentrant=False,
                )
            else:
                tokens = block(tokens, temporal_positions=temporal_positions)

        return self._decode_outputs(self.final_norm(tokens), global_prev_idx)

    def categorical_loss(
        self,
        logits: Tensor,
        target_ram: Tensor,
        *,
        prev_ram: Tensor | None = None,
        alt_prev_ram: Tensor | None = None,
        focal_gamma: float = 1.0,
        change_boost: float = 5.0,
    ) -> tuple[Tensor, dict[str, float]]:
        """Vectorized per-address focal CE with mean-normalized changed-byte boost.

        When ``alt_prev_ram`` is also supplied (e.g. ground-truth previous RAM
        alongside self-predicted ``prev_ram`` during rollout training), any byte
        that either genuinely changed in GT OR drifted in the rollout input gets
        the boosted recovery weight.
        """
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
            loss = (nll * weight).mean()
        else:
            loss = nll.mean()

        return loss, {}

    # ------------------------------------------------------------------
    # Rolling KV-cache inference (>500 FPS, compile-safe)
    # ------------------------------------------------------------------

    def step_cached(
        self,
        current_ram: Tensor,
        next_action: Tensor,
        history_cache: RAMHistoryCache,
        *,
        position: int | Tensor,
        max_cache_frames: int,
    ) -> tuple[Tensor, Tensor, RAMHistoryCache]:
        """Compile-safe single-step cached forward: returns ``(logits, state_tokens, next_kv)``."""
        tokens, global_prev_idx = self._encode_inputs(current_ram, next_action)
        if isinstance(position, Tensor):
            temporal_positions = position.to(device=current_ram.device, dtype=torch.long).reshape(1)
        else:
            temporal_positions = torch.tensor([int(position)], device=current_ram.device, dtype=torch.long)

        next_cache: list[Tensor] = []
        for idx, block in enumerate(self.blocks):
            past = (history_cache[2 * idx], history_cache[2 * idx + 1])
            tokens, (pk, pv) = block(
                tokens,
                temporal_positions=temporal_positions,
                past_key_value=past,
                use_cache=True,
            )
            if pk.shape[2] > max_cache_frames:
                pk = pk[:, :, -max_cache_frames:]
                pv = pv[:, :, -max_cache_frames:]
            next_cache.extend((pk.contiguous(), pv.contiguous()))

        out = self._decode_outputs(self.final_norm(tokens), global_prev_idx)
        return out.logits, out.state_tokens, tuple(next_cache)

    @torch.no_grad()
    def init_rolling_cache(
        self,
        seed_ram: Tensor,
        seed_actions: Tensor,
        *,
        max_cache_frames: int | None = None,
    ) -> RAMRollingCache:
        """Prefill rolling KV cache from a seed window ``seed_ram: (B, T, N_addr)`` and ``seed_actions: (B, T)``.

        Note: ``seed_actions[:, t]`` is the action that produced ``seed_ram[:, t]``,
        so the ``T - 1`` completed historical transitions are
        ``(seed_ram[:, 0..T-2], seed_actions[:, 1..T-1])``.
        """
        B, T, _ = seed_ram.shape
        if T < 2:
            raise ValueError(f"seed_ram needs at least 2 frames to prefill transition cache, got {T}")
        cap = (T - 1) if max_cache_frames is None else int(max_cache_frames)
        if cap < 1:
            raise ValueError("max_cache_frames must be >= 1")

        hist_ram = seed_ram[:, :-1]
        hist_next_actions = seed_actions[:, 1:]
        tokens, _ = self._encode_inputs(hist_ram, hist_next_actions)
        temporal_positions = torch.arange(T - 1, device=seed_ram.device, dtype=torch.long)

        kv: list[Tensor] = []
        for block in self.blocks:
            tokens, (pk, pv) = block(
                tokens,
                temporal_positions=temporal_positions,
                use_cache=True,
            )
            if pk.shape[2] > cap:
                pk = pk[:, :, -cap:]
                pv = pv[:, :, -cap:]
            kv.extend((pk.contiguous(), pv.contiguous()))

        cached_frames = int(kv[0].shape[2])
        return RAMRollingCache(
            kv=tuple(kv),
            next_position=T - 1,
            cached_frames=cached_frames,
            max_cache_frames=cap,
            last_ram=seed_ram[:, -1:].contiguous(),
        )

    @torch.no_grad()
    def step_rolling_cache(
        self,
        next_action: Tensor,
        cache: RAMRollingCache,
    ) -> tuple[Tensor, Tensor, RAMRollingCache]:
        """Predict next RAM frame ``(B, 1, N_addr)`` + ``state_tokens`` and advance cache."""
        if next_action.ndim == 1:
            next_action = next_action.unsqueeze(1)
        pos_tensor = torch.tensor(cache.next_position, device=next_action.device, dtype=torch.long)
        logits, state_tokens, next_kv = self.step_cached(
            cache.last_ram,
            next_action,
            cache.kv,
            position=pos_tensor,
            max_cache_frames=cache.max_cache_frames,
        )
        pred_ram = self.logits_to_values(logits)
        return (
            pred_ram,
            state_tokens,
            RAMRollingCache(
                kv=next_kv,
                next_position=cache.next_position + 1,
                cached_frames=int(next_kv[0].shape[2]),
                max_cache_frames=cache.max_cache_frames,
                last_ram=pred_ram.contiguous(),
            ),
        )
