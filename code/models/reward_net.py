"""
T-REX Preference-Based Reward Model Network r_phi.
Learns continuous scalar reward signals from human pairwise preferences (Bradley-Terry)
without relying on manually hand-crafted heuristic weights (penjelasan.md §4, Liu et al., 2023).
"""

import torch
import torch.nn as nn
from typing import List, Tuple, Optional


class RewardNet(nn.Module):
    """
    Continuous scalar reward model r_phi(s, a) using T-REX preference extrapolation.
    Consumes state vector and continuous dosing action vector to evaluate bioreactor quality.
    """

    def __init__(
        self,
        state_dim: int = 224,
        action_dim: int = 5,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim

        # Input is state-action pair (s, a)
        in_dim = state_dim + action_dim

        # Running/dataset normalization buffers so multi-scale features (pH ~9 vs TDS ~6000) carry equal weight
        self.register_buffer("state_mean", torch.zeros(state_dim, dtype=torch.float32))
        self.register_buffer("state_std", torch.ones(state_dim, dtype=torch.float32))
        self.register_buffer("action_mean", torch.zeros(action_dim, dtype=torch.float32))
        self.register_buffer("action_std", torch.ones(action_dim, dtype=torch.float32))

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def set_normalizers(
        self,
        state_mean: torch.Tensor,
        state_std: torch.Tensor,
        action_mean: torch.Tensor,
        action_std: torch.Tensor,
    ) -> None:
        """Store dataset z-score normalization statistics in registered buffers."""
        self.state_mean.copy_(state_mean.to(self.state_mean.device, dtype=torch.float32))
        self.state_std.copy_(torch.clamp(state_std.to(self.state_std.device, dtype=torch.float32), min=1e-4))
        self.action_mean.copy_(action_mean.to(self.action_mean.device, dtype=torch.float32))
        self.action_std.copy_(torch.clamp(action_std.to(self.action_std.device, dtype=torch.float32), min=1e-4))

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        Evaluate scalar reward r_phi(s, a).
        Normalizes (s, a) with stored dataset buffers and smoothly bounds output to [-3.0, +3.0].
        """
        s_clean = torch.nan_to_num(state, nan=0.0, posinf=0.0, neginf=0.0)
        a_clean = torch.nan_to_num(action, nan=0.0, posinf=0.0, neginf=0.0)
        s_norm = torch.clamp((s_clean - self.state_mean) / torch.clamp(self.state_std, min=1e-4), -6.0, 6.0)
        a_norm = torch.clamp((a_clean - self.action_mean) / torch.clamp(self.action_std, min=1e-4), -6.0, 6.0)
        sa = torch.cat([s_norm, a_norm], dim=-1)
        raw = self.net(sa).squeeze(-1)
        return 3.0 * torch.tanh(raw)


class RewardEnsemble(nn.Module):
    """
    Ensemble of 3 RewardNet models to estimate uncertainty and prevent reward hacking.
    """

    def __init__(self, state_dim: int = 224, action_dim: int = 5, ensemble_size: int = 3):
        super().__init__()
        self.models = nn.ModuleList([
            RewardNet(state_dim=state_dim, action_dim=action_dim)
            for _ in range(ensemble_size)
        ])

    def set_normalizers(
        self,
        state_mean: torch.Tensor,
        state_std: torch.Tensor,
        action_mean: torch.Tensor,
        action_std: torch.Tensor,
    ) -> None:
        """Synchronize z-score normalizers across every member of the ensemble."""
        for m in self.models:
            m.set_normalizers(state_mean, state_std, action_mean, action_std)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            mean_reward: Average reward across the ensemble
            std_reward: Epistemic disagreement between reward models
        """
        rewards = torch.stack([model(state, action) for model in self.models], dim=-1)
        mean_reward = rewards.mean(dim=-1)
        std_reward = rewards.std(dim=-1)
        return mean_reward, std_reward
