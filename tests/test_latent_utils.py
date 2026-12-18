from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
project_root_str = str(PROJECT_ROOT)
if project_root_str not in sys.path:
    sys.path.insert(0, project_root_str)

from src.models.latent_utils import denoise_future_segment


class DummyLinearFlowModel(torch.nn.Module):
    def encode_history(
        self,
        history_latents: torch.Tensor,
        history_actions: torch.Tensor,
    ) -> torch.Tensor:
        return torch.zeros(
            history_latents.shape[0],
            1,
            1,
            device=history_latents.device,
            dtype=history_latents.dtype,
        )

    def decode_future(
        self,
        noisy_future: torch.Tensor,
        actions: torch.Tensor,
        timesteps: torch.Tensor,
        encoded_history: torch.Tensor,
    ) -> torch.Tensor:
        return noisy_future


def _run_linear_segment(*, ode_sampler: str, ode_steps: int) -> tuple[torch.Tensor, torch.Tensor]:
    model = DummyLinearFlowModel()
    history = torch.zeros(1, 1, 1, 1, 1)
    actions = torch.zeros(1, 2, 2, dtype=torch.long)

    torch.manual_seed(19)
    initial_noise = torch.randn(1, 1, 1, 1, 1)
    torch.manual_seed(19)
    output = denoise_future_segment(
        model,
        history_latents=history,
        actions=actions,
        ode_steps=ode_steps,
        ode_sampler=ode_sampler,
    )
    return initial_noise, output


def test_heun_sampler_improves_linear_flow_accuracy() -> None:
    initial_noise, euler = _run_linear_segment(ode_sampler="euler", ode_steps=2)
    _, heun = _run_linear_segment(ode_sampler="heun", ode_steps=2)
    expected = initial_noise * math.exp(-1.0)

    euler_error = torch.max(torch.abs(euler - expected)).item()
    heun_error = torch.max(torch.abs(heun - expected)).item()
    assert heun_error < euler_error
