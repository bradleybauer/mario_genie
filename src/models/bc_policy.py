"""Game-agnostic NES RAM Behavioral Cloning (BC) policy and sticky-noise controller.

Predicts human controller action ``a_t`` from a short causal window of ``K``
frames of kept NES RAM bytes ``ram[t-K+1 .. t]`` and the previous ``K - 1``
controller actions ``a[t-K+1 .. t-1]``:
  - Uses per-address categorical embeddings + exact 8 binary bits (100%
    game-agnostic, matching ``RAMWorldModel``).
  - Runs in <0.2 ms/step on CPU or GPU so headless Mesen workers can roll out
    at 1,000+ FPS.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F


MESEN_BUTTON_NAMES: tuple[str, ...] = (
    "UP", "DOWN", "LEFT", "RIGHT", "START", "SELECT", "B", "A"
)


def format_mesen_action_byte(byte_val: int) -> str:
    """Return a human-readable string like ``RIGHT+B+A`` or ``NOOP``."""
    b = int(byte_val) & 0xFF
    pressed = [name for bit, name in enumerate(MESEN_BUTTON_NAMES) if (b >> bit) & 1]
    return "+".join(pressed) if pressed else "NOOP"


class _ResMLPBlock(nn.Module):
    def __init__(self, d_hidden: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_hidden)
        self.fc1 = nn.Linear(d_hidden, d_hidden * 2)
        self.fc2 = nn.Linear(d_hidden * 2, d_hidden)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        h = self.norm(x)
        h = F.silu(self.fc1(h))
        h = self.drop(h)
        return x + self.drop(self.fc2(h))


class RAMBCPolicy(nn.Module):
    """Fast stacked-RAM Behavioral Cloning policy ``(ram_{t-K+1..t}, a_{t-K+1..t-1}) -> a_t``."""

    def __init__(
        self,
        *,
        values_per_address: list[list[int]],
        num_actions: int,
        action_values: list[int] | None = None,
        context_frames: int = 4,
        embed_dim: int = 4,
        use_binary_bits: bool = True,
        frame_dim: int = 256,
        d_hidden: int = 512,
        num_blocks: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if not values_per_address:
            raise ValueError("values_per_address must be non-empty")
        if context_frames < 1:
            raise ValueError("context_frames must be >= 1")
        if num_actions < 1:
            raise ValueError("num_actions must be >= 1")

        self.n_addresses = len(values_per_address)
        self.num_actions = int(num_actions)
        self.context_frames = int(context_frames)
        self.embed_dim = int(embed_dim)
        self.use_binary_bits = bool(use_binary_bits)
        self.frame_dim = int(frame_dim)
        self.d_hidden = int(d_hidden)
        self.num_blocks = int(num_blocks)
        self.dropout = float(dropout)

        cardinalities = [len(v) for v in values_per_address]
        self.total_classes = int(sum(cardinalities))

        value_to_index = torch.zeros(self.n_addresses, 256, dtype=torch.long)
        offsets: list[int] = []
        off = 0
        for i, vals in enumerate(values_per_address):
            for cls_idx, byte_val in enumerate(vals):
                value_to_index[i, int(byte_val) & 0xFF] = cls_idx
            offsets.append(off)
            off += len(vals)
        self.register_buffer("value_to_index", value_to_index, persistent=False)
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.long), persistent=False)

        byte_bit_lut = torch.empty((256, 8), dtype=torch.float32)
        for val in range(256):
            for bit in range(8):
                byte_bit_lut[val, bit] = float((val >> bit) & 1)
        self.register_buffer("byte_bit_lut", byte_bit_lut, persistent=False)

        if action_values is None:
            action_values = list(range(self.num_actions))
        if len(action_values) != self.num_actions:
            raise ValueError(f"action_values len {len(action_values)} != num_actions {self.num_actions}")
        self._action_values = [int(v) for v in action_values]
        action_bit_lut = torch.empty((self.num_actions, 8), dtype=torch.float32)
        for idx, value in enumerate(action_values):
            packed = int(value) & 0xFF
            for bit in range(8):
                action_bit_lut[idx, bit] = float((packed >> bit) & 1)
        self.register_buffer("action_bit_lut", action_bit_lut, persistent=False)

        self.value_embedding = nn.Embedding(self.total_classes, self.embed_dim)
        per_addr_dim = self.embed_dim + (8 if self.use_binary_bits else 0)
        self.frame_proj = nn.Linear(self.n_addresses * per_addr_dim, self.frame_dim)
        self.frame_norm = nn.LayerNorm(self.frame_dim)

        prev_act_feats = max(0, self.context_frames - 1) * 8
        self.fuse_in = nn.Linear(self.context_frames * self.frame_dim + prev_act_feats, self.d_hidden)
        self.blocks = nn.ModuleList(
            [_ResMLPBlock(self.d_hidden, dropout=self.dropout) for _ in range(self.num_blocks)]
        )
        self.final_norm = nn.LayerNorm(self.d_hidden)
        self.action_head = nn.Linear(self.d_hidden, self.num_actions)

    def export_config(self) -> dict[str, Any]:
        return {
            "architecture": "ram_bc_policy",
            "num_addresses": self.n_addresses,
            "num_actions": self.num_actions,
            "action_values": list(self._action_values),
            "context_frames": self.context_frames,
            "embed_dim": self.embed_dim,
            "use_binary_bits": self.use_binary_bits,
            "frame_dim": self.frame_dim,
            "d_hidden": self.d_hidden,
            "num_blocks": self.num_blocks,
            "dropout": self.dropout,
        }

    def raw_to_global_indices(self, ram: Tensor) -> Tensor:
        B, K, N = ram.shape
        addr_idx = torch.arange(N, device=ram.device).view(1, 1, N).expand(B, K, N)
        local_idx = self.value_to_index[addr_idx, ram.long()]
        return local_idx + self.offsets.view(1, 1, N)

    def forward(self, ram_window: Tensor, prev_actions: Tensor | None = None) -> Tensor:
        """Return action logits ``(B, num_actions)`` from ``ram_window: (B, K, N_addr)``."""
        if ram_window.ndim != 3:
            raise ValueError(f"Expected ram_window (B, K, N_addr), got {tuple(ram_window.shape)}")
        B, K, N = ram_window.shape
        if K != self.context_frames or N != self.n_addresses:
            raise ValueError(
                f"Expected ram_window shape (B, {self.context_frames}, {self.n_addresses}), "
                f"got {tuple(ram_window.shape)}"
            )
        global_idx = self.raw_to_global_indices(ram_window)
        emb = self.value_embedding(global_idx)
        if self.use_binary_bits:
            bits = self.byte_bit_lut[ram_window.long()].to(dtype=emb.dtype)
            per_addr = torch.cat((emb, bits), dim=-1)
        else:
            per_addr = emb
        frame_feat = F.silu(self.frame_norm(self.frame_proj(per_addr.reshape(B, K, -1))))
        flat = frame_feat.reshape(B, K * self.frame_dim)

        if self.context_frames > 1:
            if prev_actions is None:
                act_bits = torch.zeros((B, (K - 1) * 8), device=ram_window.device, dtype=flat.dtype)
            else:
                if prev_actions.shape != (B, K - 1):
                    raise ValueError(
                        f"Expected prev_actions shape ({B}, {K - 1}), got {tuple(prev_actions.shape)}"
                    )
                act_bits = self.action_bit_lut[prev_actions.long()].to(dtype=flat.dtype).reshape(B, -1)
            flat = torch.cat((flat, act_bits), dim=-1)

        h = self.fuse_in(flat)
        for blk in self.blocks:
            h = blk(h)
        return self.action_head(self.final_norm(h))

    @torch.inference_mode()
    def sample_action(
        self,
        ram_window: Tensor,
        prev_actions: Tensor | None = None,
        *,
        temperature: float = 1.0,
        greedy: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``(action_idx (B,), mesen_byte (B,), chosen_prob (B,))``."""
        logits = self.forward(ram_window, prev_actions)
        probs = F.softmax(logits.float() / max(float(temperature), 1e-4), dim=-1)
        if greedy:
            act_idx = probs.argmax(dim=-1)
        else:
            act_idx = torch.multinomial(probs, num_samples=1).squeeze(-1)
        chosen_prob = probs.gather(1, act_idx.unsqueeze(1)).squeeze(1)
        act_lut = torch.tensor(self._action_values, device=ram_window.device, dtype=torch.long)
        return act_idx, act_lut[act_idx], chosen_prob


@dataclass
class LoadedBCPolicy:
    model: RAMBCPolicy
    kept_addresses: list[int]
    action_values: list[int]
    context_frames: int
    step: int | None
    checkpoint_path: Path


def load_bc_policy(checkpoint: str | Path, *, device: torch.device) -> LoadedBCPolicy:
    ckpt_path = Path(checkpoint).resolve()
    if ckpt_path.is_dir():
        for name in ("best.pt", "latest.pt"):
            cand = ckpt_path / name
            if cand.is_file():
                ckpt_path = cand
                break
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"BC policy checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mc = dict(ckpt["model_config"])
    vpa = ckpt["values_per_address"]
    kept_addresses = [int(a) for a in ckpt["kept_addresses"]]
    model = RAMBCPolicy(
        values_per_address=vpa,
        num_actions=int(mc["num_actions"]),
        action_values=mc.get("action_values"),
        context_frames=int(mc.get("context_frames", 4)),
        embed_dim=int(mc.get("embed_dim", 4)),
        use_binary_bits=bool(mc.get("use_binary_bits", True)),
        frame_dim=int(mc.get("frame_dim", 256)),
        d_hidden=int(mc.get("d_hidden", 512)),
        num_blocks=int(mc.get("num_blocks", 3)),
        dropout=float(mc.get("dropout", 0.0)),
    )
    state = ckpt["model"]
    if any(str(k).startswith("_orig_mod.") for k in state):
        state = {str(k).removeprefix("_orig_mod."): v for k, v in state.items()}
    model.load_state_dict(state)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return LoadedBCPolicy(
        model=model,
        kept_addresses=kept_addresses,
        action_values=list(model._action_values),
        context_frames=model.context_frames,
        step=int(ckpt["step"]) if ckpt.get("step") is not None else None,
        checkpoint_path=ckpt_path,
    )


class StickyNoiseController:
    """Injects realistic sticky-action noise bursts on top of a BC policy.

    With per-frame trigger probability ``burst_start_prob`` (derived so the
    steady-state fraction of noisy frames matches ``noise_prob``), overrides the
    policy with a sampled NES action held for ``U(sticky_min, sticky_max)``
    frames. Produces natural mistakes (walking into enemies, mistimed jumps,
    holding L/R in pits, standing still) instead of jittery 1-frame flicker.
    """

    def __init__(
        self,
        action_values: list[int],
        *,
        noise_prob: float = 0.20,
        sticky_min: int = 6,
        sticky_max: int = 28,
        seed: int = 42,
        action_probs: np.ndarray | None = None,
    ) -> None:
        self.action_values = [int(v) for v in action_values]
        self.noise_prob = float(np.clip(noise_prob, 0.0, 1.0))
        self.sticky_min = max(1, int(sticky_min))
        self.sticky_max = max(self.sticky_min, int(sticky_max))
        self.rng = np.random.default_rng(seed)
        if action_probs is not None:
            p = np.asarray(action_probs, dtype=np.float64)
            p = np.maximum(p, 0.0)
            self.action_probs: np.ndarray | None = p / p.sum() if p.sum() > 0 else None
        else:
            self.action_probs = None

        mean_len = 0.5 * (self.sticky_min + self.sticky_max)
        # Solve p_start * mean_len / (1 + p_start * mean_len) ~= noise_prob
        if self.noise_prob <= 0.0:
            self.burst_start_prob = 0.0
        elif self.noise_prob >= 1.0:
            self.burst_start_prob = 1.0
        else:
            self.burst_start_prob = float(
                min(1.0, self.noise_prob / (mean_len * max(1.0 - self.noise_prob, 1e-4)))
            )
        self._remaining = 0
        self._noise_idx = 0

    def reset(self) -> None:
        self._remaining = 0

    def step(self, policy_action_idx: int) -> tuple[int, int, bool]:
        """Return ``(chosen_action_idx, mesen_byte, is_noise)``."""
        if self._remaining > 0:
            self._remaining -= 1
            return self._noise_idx, self.action_values[self._noise_idx], True

        if self.burst_start_prob > 0.0 and self.rng.random() < self.burst_start_prob:
            self._remaining = int(self.rng.integers(self.sticky_min, self.sticky_max + 1)) - 1
            if self.action_probs is not None:
                self._noise_idx = int(self.rng.choice(len(self.action_values), p=self.action_probs))
            else:
                self._noise_idx = int(self.rng.integers(0, len(self.action_values)))
            return self._noise_idx, self.action_values[self._noise_idx], True

        idx = int(policy_action_idx)
        return idx, self.action_values[idx], False
