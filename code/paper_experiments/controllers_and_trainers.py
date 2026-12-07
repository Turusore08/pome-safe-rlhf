"""
Unified Controllers, Additional Process-Control / Safe-RL Baselines,
Configurable RAS / Hurdle Ablations, and Strictly-Fair Multi-Algorithm Trainer.

Implements ALL 16 algorithms + 12 ablations under strictly equalized interaction budgets
and dual-scale (G_rig, G_pref, G_hybrid) checkpoint evaluation:
- ContinuousBoxPolicy (w/o Hurdle Gate ablation)
- RuleBasedPIController (classical bioprocess PI / feedback controller)
- ManualShapedReward (explicit hand-crafted pH-corridor + light-overshoot penalty)
- ConfigurableRiskAwareSelector (toggleable Physics-Guided dark-aeration counterfactuals)
- Authentic PPO-Lagrangian (dual cost-critic + Primal-Dual multiplier)
- SAC-Lagrangian (M=4, No-RLHF), Lagrangian-SAC (M=1), Standard SAC, PPO, TD3, CQL, IQL, DPPO, HCR
- Safe RLHF (Multimodal & Sensor-Only) + full isolation ablations.
"""

import os
import sys
import copy
import time
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions as dist
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from config import ACTION_BOUNDS, ACTION_COLUMNS, EFFLUENT_COMPLIANCE_LIMITS
from environment.pome_reactor_env import POMEReactorEnv
from models.policy_sft import HurdlePolicy, encode_state_symlog, get_action_high_tensor
from models.critics import RewardCritic, FailureCriticEnsemble
from rl.cal_ql import pretrain_calibrated_critic
from rl.sac_kl import SACKLAgent, warmstart_failure_ensemble
from rl.dppo import DPPOAgent
from rl.replay_buffer import MixedReplayBuffer
from safety.primal_dual import PrimalDualSafetyController
from training.train_sft import train_sft
from evaluation.metrics import compute_step_violation_magnitude
from paper_experiments.process_metrics_and_stats import (
    compute_process_control_episode_metrics,
    compute_learning_stability_metrics,
)

ACTION_LOW_NP = np.array([ACTION_BOUNDS[c][0] for c in ACTION_COLUMNS], dtype=np.float32)
ACTION_HIGH_NP = np.array([ACTION_BOUNDS[c][1] for c in ACTION_COLUMNS], dtype=np.float32)


# ==============================================================================
# 1. Ablation Architecture: Non-Hurdle Continuous Box Policy (Squashed Gaussian)
# ==============================================================================
class ContinuousBoxPolicy(nn.Module):
    """
    Standard single-stage Logit-Normal continuous policy WITHOUT Cragg's Hurdle ON/OFF gate.
    Used for the `w/o Hurdle Gate` ablation to isolate zero-inflation dosing sparsity benefits.
    Provides identical API (forward_raw, kl_divergence, entropy, log_prob, sample) to HurdlePolicy.
    """

    def __init__(self, state_dim: int = 224, action_dim: int = 5, hidden_dim: int = 128):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.trunk = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.amount_mean = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, action_dim),
        )
        self.amount_log_std = nn.Parameter(torch.full((action_dim,), -0.5))
        self.register_buffer("action_high", get_action_high_tensor(action_dim))

    def forward_raw(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.trunk(encode_state_symlog(state))
        mu_logit = torch.clamp(self.amount_mean(h), -7.5, 7.5)
        std_logit = torch.exp(torch.clamp(self.amount_log_std, -5.0, 1.5)).unsqueeze(0).expand_as(mu_logit)
        # Gate always open (+10 logits -> sigmoid ~ 1.0)
        gate_logits = torch.full_like(mu_logit, 10.0)
        return gate_logits, mu_logit, std_logit

    def kl_divergence(self, other: "ContinuousBoxPolicy", state: torch.Tensor) -> torch.Tensor:
        _, mu1, std1 = self.forward_raw(state)
        with torch.no_grad():
            _, mu2, std2 = other.forward_raw(state)
        kl = torch.log(std2 / std1) + (std1.pow(2) + (mu1 - mu2).pow(2)) / (2.0 * std2.pow(2)) - 0.5
        return torch.clamp(kl.sum(dim=-1), min=0.0)

    def entropy(self, state: torch.Tensor) -> torch.Tensor:
        _, _, std = self.forward_raw(state)
        return (0.5 * torch.log(2.0 * torch.pi * torch.e * std.pow(2))).sum(dim=-1)

    def log_prob(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        _, mu_logit, std_logit = self.forward_raw(state)
        action = torch.nan_to_num(action, nan=0.0, posinf=0.0, neginf=0.0)
        u = torch.clamp(action / self.action_high, min=1e-4, max=1.0 - 1e-4)
        eta = torch.log(u) - torch.log1p(-u)
        log_jac = torch.log(u) + torch.log1p(-u) + torch.log(self.action_high)
        return (dist.Normal(mu_logit, std_logit).log_prob(eta) - log_jac).sum(dim=-1)

    def sample(
        self, state: torch.Tensor, deterministic: bool = False, gate_threshold: float = 0.5
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        _, mu_logit, std_logit = self.forward_raw(state)
        eta = mu_logit if deterministic else torch.clamp(dist.Normal(mu_logit, std_logit).rsample(), -9.0, 9.0)
        u = torch.sigmoid(eta)
        action = torch.clamp(u * self.action_high, min=0.0)
        action = torch.minimum(action, self.action_high)
        return action, self.log_prob(state, action)


# ==============================================================================
# 2. Industrial Reference Baseline: Classical Rule-Based / PI Bioprocess Controller
# ==============================================================================
class RuleBasedPIController:
    """
    Classical Chemical / Bioprocess Engineering PI + Deadband Feedback Controller:
    - T1 Aeration: Proportional-Integral control tracking DO setpoint = 6.0 mg/L (min 3.5 h when COD > 350)
    - T2 LED Light: Photobioreactor illumination during active COD removal, stepped down as pH approaches 8.4,
      cut off completely when pH >= 8.7 to respect PerMenLH pH <= 9.0.
    - T4 NaHCO3: Proportional alkali buffer dosing when pH < 6.8.
    - T5 Inoculum: Day-0 starter addition when initial biomass < 0.30 g/L.
    - T3 Molasses: Zero (POME already organic-rich).
    """

    def __init__(self, do_setpoint: float = 6.2, kp_do: float = 0.9, ki_do: float = 0.12):
        self.do_sp = do_setpoint
        self.kp_do = kp_do
        self.ki_do = ki_do
        self.int_err = 0.0

    def reset(self):
        self.int_err = 0.0

    def act(self, state_dict: Dict[str, float], step: int) -> np.ndarray:
        cod = float(state_dict.get("cod", 4000.0))
        ph = float(state_dict.get("ph", 7.2))
        do = float(state_dict.get("dissolved_oxygen", 1.5))
        bio = float(state_dict.get("biomass", 0.25))

        # PI control for aeration
        err = self.do_sp - do
        self.int_err = float(np.clip(self.int_err + err, -10.0, 15.0))
        aer = 4.2 + self.kp_do * err + self.ki_do * self.int_err
        if cod > 350.0:
            aer = max(aer, 4.5)
        aer = float(np.clip(aer, 1.5, 6.0))

        # Buffer dosing only under acidic excursion risk
        bic = float(np.clip((6.9 - ph) * 2.5, 0.0, 3.0)) if ph < 6.8 else 0.0

        # Starter inoculum at step 0 if sparse
        ino = 25.0 if (step == 0 and bio < 0.28) else 0.0
        mol = 0.0

        # pH-deadband illumination schedule
        if ph >= 8.65 or cod <= 600.0:
            light = 0.0
        elif ph >= 8.1:
            light = 600.0
        elif cod > 1500.0:
            light = 1800.0
        else:
            light = 1000.0

        return np.array([aer, bic, ino, mol, light], dtype=np.float32)


# ==============================================================================
# 3. Hand-Crafted Manual Shaped Reward Baseline (vs Learned RLHF RewardNet)
# ==============================================================================
def compute_manual_shaped_bonus(
    s_curr: Dict[str, float], action_vec: np.ndarray, s_next: Dict[str, float]
) -> float:
    """
    Explicit hand-engineered reward shaping baseline:
      r_manual = -1.5 * max(0, pH - 8.8) - 1.0 * max(0, 6.2 - pH)
                 - 0.8 * I(pH > 8.2 & light > 200) * (light / 5000)
                 + 0.5 * I(pH in [6.5, 8.8] & COD_next < COD_curr)
    Used to test whether learned Bradley-Terry RLHF outperforms hand-crafted shaping.
    """
    ph_n = float(s_next.get("ph", 7.5))
    light = float(action_vec[4]) if len(action_vec) >= 5 else 0.0
    cod_c = float(s_curr.get("cod", 4000.0))
    cod_n = float(s_next.get("cod", 4000.0))

    pen_ph = 1.5 * max(0.0, ph_n - 8.8) + 1.0 * max(0.0, 6.2 - ph_n)
    pen_alk_light = 0.8 * (light / 5000.0) if (ph_n > 8.2 and light > 200.0) else 0.0
    bonus_corridor = 0.5 if (6.5 <= ph_n <= 8.8 and cod_n < cod_c) else 0.0
    return float(bonus_corridor - pen_ph - pen_alk_light)


# ==============================================================================
# 4. Configurable Risk-Aware Selector (Isolating Physics-Guided Counterfactuals)
# ==============================================================================
class ConfigurableRiskAwareSelector:
    """
    Risk-Aware Selection (RAS) with explicit `use_dark_counterfactual` flag
    so ablations can cleanly separate pure policy-sampled RAS from Physics-Guided RAS.
    """

    def __init__(
        self,
        reward_critic: RewardCritic,
        failure_critic_ensemble: FailureCriticEnsemble,
        num_candidates: int = 16,
        safety_budget: float = 0.10,
        default_lambda: float = 2.0,
        gate_threshold: float = 0.50,
        use_dark_counterfactual: bool = True,
    ):
        self.reward_critic = reward_critic
        self.failure_critics = failure_critic_ensemble
        self.num_candidates = num_candidates
        self.safety_budget = safety_budget
        self.lambda_dual = default_lambda
        self.gate_threshold = gate_threshold
        self.use_dark_counterfactual = use_dark_counterfactual

    def select_action(
        self, state: torch.Tensor, policy, deterministic: bool = False
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        if state.dim() == 1:
            state = state.unsqueeze(0)
        expanded_state = state.repeat(self.num_candidates, 1)

        with torch.no_grad():
            gate_logits, mu_logit, std_logit = policy.forward_raw(state)
            gate_probs = torch.sigmoid(gate_logits)
            gate_mask = (gate_probs >= self.gate_threshold).float()

            det_cand, _ = policy.sample(state, deterministic=True)
            if isinstance(policy, HurdlePolicy):
                det_cand = det_cand * gate_mask

            candidates_tensor, _ = policy.sample(expanded_state, deterministic=False)

            if isinstance(policy, HurdlePolicy) and self.num_candidates >= 4:
                n_cont = max(2, self.num_candidates // 3)
                p_soft = torch.clamp(0.70 * gate_probs + 0.30 * 0.50, 0.15, 0.92).repeat(n_cont, 1)
                z_soft = torch.bernoulli(p_soft)
                eta_soft = dist.Normal(
                    mu_logit.repeat(n_cont, 1),
                    torch.clamp(std_logit.repeat(n_cont, 1), min=1.0),
                ).rsample()
                u_soft = 2e-4 + (1.0 - 2e-4 - 1e-5) * torch.sigmoid(torch.clamp(eta_soft, -9.0, 9.0))
                cont_cands = torch.clamp(z_soft * u_soft * policy.action_high, min=0.0)
                candidates_tensor[-n_cont:] = torch.minimum(cont_cands, policy.action_high)

            if self.use_dark_counterfactual and self.num_candidates >= 6:
                c_dark = det_cand.clone()
                c_dark[:, 4] = 0.0
                c_dark_aer = det_cand.clone()
                c_dark_aer[:, 4] = 0.0
                c_dark_aer[:, 0] = torch.clamp(det_cand[:, 0], min=5.2)
                candidates_tensor[-2:-1] = c_dark
                candidates_tensor[-1:] = c_dark_aer

            if deterministic:
                candidates_tensor[0:1] = det_cand

            q_values = self.reward_critic(expanded_state, candidates_tensor)
            conservative_risk, all_risks = self.failure_critics(expanded_state, candidates_tensor)
            safe_mask = conservative_risk <= self.safety_budget

            lagrangian_utility = q_values - (self.lambda_dual * conservative_risk)
            if safe_mask.any():
                lagrangian_utility[~safe_mask] = -1e9
                best_idx = torch.argmax(lagrangian_utility)
                was_vetoed = bool((best_idx != 0) and deterministic)
            else:
                best_idx = torch.argmin(conservative_risk)
                was_vetoed = True

            exec_action = candidates_tensor[best_idx : best_idx + 1]

        return exec_action.squeeze(0), {
            "selected_q": float(q_values[best_idx].item()),
            "selected_risk": float(conservative_risk[best_idx].item()),
            "was_vetoed": was_vetoed,
        }


# ==============================================================================
# 5. Internal Datasets & Value Net
# ==============================================================================
class _PaperOfflineSlice(Dataset):
    def __init__(self, dataset, state_dim: int, cost_weight: float = 1.0):
        self.states = dataset.states[:, :state_dim].float().clone()
        self.next_states = dataset.next_states[:, :state_dim].float().clone()
        self.actions = dataset.actions.float().clone()
        self.rewards = dataset.rewards.float().clone() * float(cost_weight)
        self.dones = dataset.dones.float().clone()
        self.violations = dataset.violations.float().clone()
        self.state_dim = state_dim
        self.full_states_224 = dataset.states.float().clone()

    def __len__(self) -> int:
        return len(self.states)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "state": self.states[idx],
            "action": self.actions[idx],
            "reward": self.rewards[idx],
            "next_state": self.next_states[idx],
            "done": self.dones[idx],
            "violation": self.violations[idx],
        }


def _relabel_offline_slice(
    sliced_ds: _PaperOfflineSlice,
    tri_reward: Optional[Any],
    reward_mode: str,
) -> None:
    if reward_mode == "rig":
        return
    s_full = sliced_ds.full_states_224
    tss = s_full[:, 36]
    bio_est = torch.clamp(tss * 0.00045, 0.1, 2.5)
    s10 = torch.stack([
        s_full[:, 0], s_full[:, 12], s_full[:, 24], tss, s_full[:, 60],
        s_full[:, 72], s_full[:, 84], s_full[:, 96], s_full[:, 108], bio_est,
    ], dim=-1).float()

    if reward_mode == "manual_shaped":
        ph_n = sliced_ds.next_states[:, 60]
        cod_c = s_full[:, 0]
        cod_n = sliced_ds.next_states[:, 0]
        light = sliced_ds.actions[:, 4]
        pen_ph = 1.5 * torch.clamp(ph_n - 8.8, min=0.0) + 1.0 * torch.clamp(6.2 - ph_n, min=0.0)
        pen_alk = torch.where((ph_n > 8.2) & (light > 200.0), 0.8 * (light / 5000.0), torch.zeros_like(ph_n))
        bonus = torch.where((ph_n >= 6.5) & (ph_n <= 8.8) & (cod_n < cod_c), torch.full_like(ph_n, 0.5), torch.zeros_like(ph_n))
        sliced_ds.rewards = sliced_ds.rewards + (bonus - pen_ph - pen_alk)
        return

    if tri_reward is None or getattr(tri_reward, "ensemble", None) is None:
        return
    if getattr(tri_reward, "use_visual", False) and s_full.shape[1] >= 224:
        s_in = torch.cat([s10, s_full[:, 192:224]], dim=-1)
    else:
        s_in = s10

    dev = getattr(tri_reward, "dev", torch.device("cpu"))
    with torch.no_grad():
        mu_p, _ = tri_reward.ensemble(s_in.to(dev), sliced_ds.actions.float().to(dev))
        mu_p = mu_p.detach().to(sliced_ds.rewards.device).float()

    if reward_mode == "pref":
        sliced_ds.rewards = mu_p - 50.0 * sliced_ds.violations
    else:
        sliced_ds.rewards = sliced_ds.rewards + float(tri_reward.alpha) * mu_p


class _MLPValueNet(nn.Module):
    def __init__(self, state_dim: int = 224, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(encode_state_symlog(s)).squeeze(-1)


class _SimplePrefPairs(Dataset):
    def __init__(self, sliced_ds: _PaperOfflineSlice, num_pairs: int = 240, seg_len: int = 8, seed: int = 42):
        rng = np.random.default_rng(seed)
        s_np, a_np = sliced_ds.states.numpy(), sliced_ds.actions.numpy()
        r_np, v_np, d_np = sliced_ds.rewards.numpy(), sliced_ds.violations.numpy(), sliced_ds.dones.numpy()
        episodes, start = [], 0
        for i, df in enumerate(d_np):
            if df > 0.5 or i == len(d_np) - 1:
                if i - start + 1 >= seg_len:
                    episodes.append((start, i + 1))
                start = i + 1
        if not episodes:
            episodes = [(0, len(s_np))]
        segs = []
        for _ in range(max(60, num_pairs)):
            es, ee = episodes[int(rng.integers(0, len(episodes)))]
            if ee - es < seg_len:
                continue
            t0 = int(rng.integers(es, ee - seg_len + 1))
            segs.append((s_np[t0 : t0 + seg_len], a_np[t0 : t0 + seg_len], float(r_np[t0 : t0 + seg_len].sum()), int((v_np[t0 : t0 + seg_len] > 0.5).sum())))
        self.items = []
        for _ in range(num_pairs):
            i, j = int(rng.integers(0, len(segs))), int(rng.integers(0, len(segs)))
            if i == j:
                j = (i + 1) % len(segs)
            s1, s2 = segs[i], segs[j]
            pref = (0 if s1[3] < s2[3] else 1) if s1[3] != s2[3] else (0 if s1[2] >= s2[2] else 1)
            self.items.append({
                "tau_1_states": torch.tensor(s1[0], dtype=torch.float32),
                "tau_1_actions": torch.tensor(s1[1], dtype=torch.float32),
                "tau_2_states": torch.tensor(s2[0], dtype=torch.float32),
                "tau_2_actions": torch.tensor(s2[1], dtype=torch.float32),
                "preferred_idx": torch.tensor(pref, dtype=torch.long),
            })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


# ==============================================================================
# 6. Unified Dual-Scale Closed-Loop Evaluator
# ==============================================================================
def evaluate_policy_unified(
    policy: Any,
    reward_critic: Optional[RewardCritic] = None,
    failure_ensemble: Optional[FailureCriticEnsemble] = None,
    tri_reward_common: Optional[Any] = None,
    use_ras: bool = False,
    use_dark_counterfactual: bool = True,
    num_candidates: int = 16,
    lambda_dual: float = 2.0,
    safety_budget: float = 0.10,
    gate_threshold: float = 0.50,
    use_vision: bool = True,
    device: torch.device = torch.device("cpu"),
    max_steps: int = 64,
    seed: int = 1042,
    initial_state: Optional[Dict[str, float]] = None,
    vision_encoder: Optional[Any] = None,
    photo_matcher: Optional[Any] = None,
    custom_env: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Runs a closed-loop rollout on POMEReactorEnv (or custom_env such as PETSBioreactorEnv /
    PerturbedPOMEReactorEnv), optionally injecting real broth photo embeddings, and computes
    ALL dual-scale rewards (G_rig, G_pref, G_hybrid) + full Process-Control metrics.
    """
    state_dim = 224 if use_vision else 192
    env = custom_env if custom_env is not None else POMEReactorEnv(
        seed=seed, max_steps=max_steps, decision_horizon_hours=6.0, vision_encoder=vision_encoder
    )
    reset_opts = {"initial_state": initial_state} if initial_state is not None else None
    obs, _ = env.reset(seed=seed, options=reset_opts)

    is_rule_based = isinstance(policy, RuleBasedPIController)
    if is_rule_based:
        policy.reset()
    else:
        policy.eval()
    if reward_critic is not None:
        reward_critic.eval()
    if failure_ensemble is not None:
        failure_ensemble.eval()

    ras_selector = (
        ConfigurableRiskAwareSelector(
            reward_critic=reward_critic,
            failure_critic_ensemble=failure_ensemble,
            num_candidates=max(1, num_candidates),
            safety_budget=safety_budget,
            default_lambda=lambda_dual,
            gate_threshold=gate_threshold,
            use_dark_counterfactual=use_dark_counterfactual,
        )
        if (use_ras and reward_critic is not None and failure_ensemble is not None and not is_rule_based)
        else None
    )

    s0 = dict(env.current_state)
    s0["biomass"] = float(env.biomass)
    state_history = [s0]
    action_history: List[np.ndarray] = []
    step_rig_r: List[float] = []
    step_pref_r: List[float] = []
    step_hyb_r: List[float] = []
    epistemic_uncertainties: List[float] = []
    intervention_count = 0

    for t in range(max_steps):
        # Optional Real-Photo-Grounded visual injection
        obs_eff = obs.copy()
        vis_vec = None
        if photo_matcher is not None and photo_matcher.enabled and len(obs_eff) >= 224:
            q_vis = photo_matcher.query(env.current_state, float(env.biomass))
            if q_vis is not None:
                obs_eff[192:224] = q_vis
                vis_vec = q_vis
        elif len(obs_eff) >= 224:
            vis_vec = obs_eff[192:224]

        s_curr_dict = dict(env.current_state)
        s_curr_dict["biomass"] = float(env.biomass)

        if is_rule_based:
            act_np = policy.act(s_curr_dict, step=t)
        else:
            s_t = torch.nan_to_num(torch.tensor(obs_eff[:state_dim], dtype=torch.float32, device=device).unsqueeze(0))
            with torch.no_grad():
                if ras_selector is not None:
                    act_t, r_info = ras_selector.select_action(s_t, policy, deterministic=True)
                    if r_info.get("was_vetoed", False):
                        intervention_count += 1
                else:
                    act_t, _ = policy.sample(s_t, deterministic=True, gate_threshold=gate_threshold)
                    act_t = act_t.squeeze(0)
            act_np = np.clip(act_t.detach().cpu().numpy().reshape(-1), ACTION_LOW_NP, ACTION_HIGH_NP).astype(np.float32)

        obs, reward_env, term, trunc, step_info = env.step(act_np)
        s_next_dict = dict(env.current_state)
        if "true_ph" in step_info:
            s_next_dict["ph"] = float(step_info["true_ph"])
        s_next_dict["biomass"] = float(env.biomass)

        if "epistemic_uncertainty" in step_info:
            epistemic_uncertainties.append(float(step_info["epistemic_uncertainty"]))

        if tri_reward_common is not None:
            r_p, _ = tri_reward_common.r_pref(s_curr_dict, act_np, vis_vec)
            r_h = float(reward_env) + float(tri_reward_common.alpha) * float(r_p)
        else:
            r_p, r_h = 0.0, float(reward_env)

        state_history.append(s_next_dict)
        action_history.append(act_np.copy())
        step_rig_r.append(float(reward_env))
        step_pref_r.append(float(r_p))
        step_hyb_r.append(float(r_h))

        if term or trunc:
            break

    metrics = compute_process_control_episode_metrics(
        state_history=state_history,
        action_history=action_history,
        step_rig_rewards=step_rig_r,
        step_pref_rewards=step_pref_r,
        step_hybrid_rewards=step_hyb_r,
        intervention_count=intervention_count,
        step_hours=6.0,
    )
    if epistemic_uncertainties:
        metrics["mean_pets_epistemic_std"] = round(float(np.mean(epistemic_uncertainties)), 4)

    metrics["state_history"] = state_history
    metrics["action_history"] = [a.tolist() for a in action_history]
    return metrics


# ==============================================================================
# 7. Strictly-Fair Unified Trainer (All 16 Algorithms + 12 Ablations)
# ==============================================================================
def _build_policy(use_hurdle: bool, state_dim: int, device: torch.device) -> nn.Module:
    if use_hurdle:
        return HurdlePolicy(state_dim=state_dim, action_dim=5).to(device)
    return ContinuousBoxPolicy(state_dim=state_dim, action_dim=5).to(device)


def _train_sft_any(policy: nn.Module, sliced_ds: _PaperOfflineSlice, epochs: int, device: torch.device) -> nn.Module:
    """Clean FP32 behavioral cloning (prevents FP16 log1p underflow NaNs on Tesla T4 GPUs)."""
    policy = policy.to(device)
    opt = optim.AdamW(policy.parameters(), lr=1e-3, weight_decay=1e-4)
    bs = 256 if device.type == "cuda" else 128
    loader = DataLoader(sliced_ds, batch_size=bs, shuffle=True)
    policy.train()
    for _ in range(epochs):
        for b in loader:
            loss = -policy.log_prob(b["state"].to(device), b["action"].to(device)).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
    return policy


def train_unified_agent(
    cfg: Dict[str, Any],
    dataset: Any,
    tri_reward_train: Optional[Any],
    tri_reward_common: Optional[Any],
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
    vision_encoder: Optional[Any] = None,
    fast_debug: bool = False,
) -> Tuple[Any, Optional[RewardCritic], Optional[FailureCriticEnsemble], Dict[str, Any]]:
    """
    Trains any algorithm/ablation specified in `cfg` under equalized online interaction budget
    (30 episodes x 64 steps with identical Domain Randomization) and logs dual-scale curves!
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    algo = cfg["algo"]
    use_vision = bool(cfg.get("use_vision", True))
    state_dim = 224 if use_vision else 192
    use_hurdle = bool(cfg.get("use_hurdle", True))
    reward_mode = cfg.get("reward_mode", "rig")
    use_safety_shield = bool(cfg.get("use_safety_shield", False))
    use_dark_cf = bool(cfg.get("use_dark_counterfactual", False))
    use_guided_expl = bool(cfg.get("use_guided_exploration", False))
    ensemble_m = int(cfg.get("ensemble_size_m", 4))
    kl_beta = float(cfg.get("kl_beta", 0.01))
    adaptive_kl = bool(cfg.get("adaptive_kl", True))
    target_kl = float(cfg.get("target_kl", 6.0))
    safety_budget = float(cfg.get("safety_budget", 0.10))
    lambda_init = float(cfg.get("lambda_dual_init", 2.0))
    eta_dual = float(cfg.get("eta_dual", 0.50))
    alpha_cql = float(cfg.get("alpha_cql", 1.0))
    num_candidates = int(cfg.get("num_candidates_n", 16))
    n_eps = 3 if fast_debug else int(cfg.get("n_episodes", 30))
    ep_steps = 24 if fast_debug else 64
    sft_epochs = 2 if fast_debug else 14
    cal_epochs = 2 if fast_debug else 12

    history: Dict[str, List[float]] = {
        "iterations": [], "G_rig": [], "G_hybrid": [], "G_pref": [],
        "vr_pct": [], "compliant": [], "cost_idr": [], "chatter": [],
        "critic_loss": [], "lambda_dual": [], "kl_div": [],
    }

    def _log_ckpt(it: int, pol, rc, fe, c_loss: float, lam: float, kl_v: float, ras_on: bool):
        ev = evaluate_policy_unified(
            policy=pol, reward_critic=rc, failure_ensemble=fe,
            tri_reward_common=tri_reward_common,
            use_ras=ras_on, use_dark_counterfactual=use_dark_cf,
            num_candidates=num_candidates if ras_on else 1,
            lambda_dual=lam, safety_budget=safety_budget,
            use_vision=use_vision, device=device,
            max_steps=ep_steps, seed=seed + 900, vision_encoder=vision_encoder,
        )
        history["iterations"].append(int(it))
        history["G_rig"].append(round(ev["G_rig"], 3))
        history["G_hybrid"].append(round(ev["G_hybrid"], 3))
        history["G_pref"].append(round(ev["G_pref"], 3))
        history["vr_pct"].append(round(ev["vr_step_pct"], 2))
        history["compliant"].append(round(ev["permenlh_full_compliant"] * 100.0, 1))
        history["cost_idr"].append(round(ev["total_cost_idr"], 1))
        history["chatter"].append(round(ev["chatter_index"], 4))
        history["critic_loss"].append(round(float(c_loss), 4))
        history["lambda_dual"].append(round(float(lam), 3))
        history["kl_div"].append(round(float(kl_v), 4))

    # 1. Classical Rule-Based PI Controller (zero training)
    if algo == "rule_based_pi":
        ctrl = RuleBasedPIController()
        _log_ckpt(1, ctrl, None, None, 0.0, 0.0, 0.0, False)
        _log_ckpt(n_eps, ctrl, None, None, 0.0, 0.0, 0.0, False)
        return ctrl, None, None, {"history": history, "lambda_dual": 0.0}

    sliced_ds = _PaperOfflineSlice(dataset, state_dim=state_dim)
    _relabel_offline_slice(sliced_ds, tri_reward_train, reward_mode)

    reward_critic = RewardCritic(state_dim=state_dim, action_dim=5).to(device)
    failure_ensemble = FailureCriticEnsemble(state_dim=state_dim, action_dim=5, ensemble_size=max(1, ensemble_m)).to(device)

    # 2. HCR (SFT Behavioral Cloning)
    if algo == "hcr":
        policy = _train_sft_any(_build_policy(use_hurdle, state_dim, device), sliced_ds, epochs=sft_epochs, device=device)
        _log_ckpt(1, policy, reward_critic, failure_ensemble, 0.0, 0.0, 0.0, False)
        _log_ckpt(n_eps, policy, reward_critic, failure_ensemble, 0.0, 0.0, 0.0, False)
        return policy, reward_critic, failure_ensemble, {"history": history, "lambda_dual": 0.0}

    # 3. DPPO (Direct Preference Policy Optimization, LAPSE 2026)
    if algo == "dppo":
        pi_ref = _train_sft_any(_build_policy(True, state_dim, device), sliced_ds, epochs=max(4, sft_epochs // 2), device=device)
        pair_ds = _SimplePrefPairs(sliced_ds, num_pairs=120 if fast_debug else 360, seg_len=8, seed=seed)
        loader = DataLoader(pair_ds, batch_size=32, shuffle=True)
        dppo_agent = DPPOAgent(state_dim=state_dim, action_dim=5, lambda_reg=0.1, lr=3e-4, init_policy=pi_ref, device=device)
        dppo_epochs = 4 if fast_debug else 14
        for ep in range(1, dppo_epochs + 1):
            m = dppo_agent.train_epoch(loader)
            if ep == 1 or ep % 3 == 0 or ep == dppo_epochs:
                _log_ckpt(ep, dppo_agent.policy, reward_critic, failure_ensemble, float(m.get("loss", 0.0)), 0.0, 0.0, False)
        return dppo_agent.policy, reward_critic, failure_ensemble, {"history": history, "lambda_dual": 0.0}

    # 4. CQL (Pure Offline)
    if algo == "cql":
        pi_sft = _train_sft_any(_build_policy(True, state_dim, device), sliced_ds, epochs=max(4, sft_epochs // 2), device=device)
        q_cql = pretrain_calibrated_critic(
            q_critic=reward_critic, dataset=sliced_ds, policy=pi_sft,
            epochs=cal_epochs, batch_size=128, lr=3e-4, alpha_cql=alpha_cql, device=device,
        )
        policy = copy.deepcopy(pi_sft).to(device)
        p_opt = optim.AdamW(policy.parameters(), lr=2e-4)
        loader = DataLoader(sliced_ds, batch_size=128, shuffle=True)
        cql_eps = 4 if fast_debug else 12
        for ep in range(1, cql_eps + 1):
            for b in loader:
                bs = b["state"].to(device)
                act, _ = policy.sample(bs)
                kl_v = policy.kl_divergence(pi_sft, bs).mean()
                loss = -q_cql(bs, act).mean() + 0.5 * kl_v
                p_opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                p_opt.step()
            if ep == 1 or ep % 3 == 0 or ep == cql_eps:
                _log_ckpt(ep, policy, q_cql, failure_ensemble, 0.0, 0.0, float(kl_v.item()), False)
        return policy, q_cql, failure_ensemble, {"history": history, "lambda_dual": 0.0}

    # 5. IQL (Pure Offline)
    if algo == "iql":
        policy = _build_policy(True, state_dim, device)
        v_net = _MLPValueNet(state_dim=state_dim).to(device)
        q_target = copy.deepcopy(reward_critic).to(device).eval()
        v_opt = optim.AdamW(v_net.parameters(), lr=3e-4)
        q_opt = optim.AdamW(reward_critic.parameters(), lr=3e-4)
        p_opt = optim.AdamW(policy.parameters(), lr=3e-4)
        loader = DataLoader(sliced_ds, batch_size=128, shuffle=True)
        iql_eps = 4 if fast_debug else 14
        for ep in range(1, iql_eps + 1):
            qls = []
            for b in loader:
                s, a, r, ns, d = b["state"].to(device), b["action"].to(device), b["reward"].to(device), b["next_state"].to(device), b["done"].to(device)
                with torch.no_grad():
                    qt = q_target(s, a)
                diff = qt - v_net(s)
                w = torch.where(diff > 0, 0.7, 0.3)
                vl = (w * diff.pow(2)).mean()
                v_opt.zero_grad(); vl.backward(); v_opt.step()
                with torch.no_grad():
                    qb = r + 0.99 * (1.0 - d) * v_net(ns)
                ql = F.mse_loss(reward_critic(s, a), qb)
                q_opt.zero_grad(); ql.backward(); q_opt.step()
                qls.append(float(ql.item()))
                with torch.no_grad():
                    adv = q_target(s, a) - v_net(s)
                    wa = torch.exp(torch.clamp(3.0 * adv, -10.0, 4.6))
                pl = (wa * (-policy.log_prob(s, a))).mean()
                p_opt.zero_grad(); pl.backward(); nn.utils.clip_grad_norm_(policy.parameters(), 2.0); p_opt.step()
                with torch.no_grad():
                    for tp, sp in zip(q_target.parameters(), reward_critic.parameters()):
                        tp.data.mul_(0.995).add_(sp.data * 0.005)
            if ep == 1 or ep % 3 == 0 or ep == iql_eps:
                _log_ckpt(ep, policy, reward_critic, failure_ensemble, float(np.mean(qls)), 0.0, 0.0, False)
        return policy, reward_critic, failure_ensemble, {"history": history, "lambda_dual": 0.0}

    # Shared DR generator for ALL online algorithms (strict fairness!)
    train_rng = np.random.default_rng(seed + 5000)

    def _sample_dr_init(ep_idx: int) -> Optional[Dict[str, Any]]:
        if ep_idx >= 2 and train_rng.random() < 0.75:
            return {"initial_state": {
                "cod": float(np.clip(train_rng.uniform(2400.0, 6600.0), 2200.0, 6800.0)),
                "ph": float(np.clip(train_rng.uniform(6.1, 8.4), 5.9, 8.6)),
                "dissolved_oxygen": float(np.clip(train_rng.uniform(0.3, 3.0), 0.25, 3.5)),
                "biomass": float(np.clip(train_rng.uniform(0.08, 0.48), 0.06, 0.55)),
            }}
        return None

    env = POMEReactorEnv(seed=seed, max_steps=ep_steps, decision_horizon_hours=6.0, vision_encoder=vision_encoder)

    # 6. PPO & PPO-Lagrangian (Equalized n_eps + DR!)
    if algo in ("ppo", "ppo_lagrangian"):
        is_lag = (algo == "ppo_lagrangian")
        policy = _build_policy(True, state_dim, device)
        vr_net = _MLPValueNet(state_dim=state_dim).to(device)
        vc_net = _MLPValueNet(state_dim=state_dim).to(device) if is_lag else None
        p_opt = optim.AdamW(policy.parameters(), lr=3e-4)
        vr_opt = optim.AdamW(vr_net.parameters(), lr=5e-4)
        vc_opt = optim.AdamW(vc_net.parameters(), lr=5e-4) if is_lag else None
        s_ctrl = PrimalDualSafetyController(constraint_level=safety_budget, dual_step_size=0.35, lambda_init=1.5) if is_lag else None

        for ep in range(1, n_eps + 1):
            obs_b, act_b, lp_b, r_b, c_b, vr_b, vc_b, d_b = [], [], [], [], [], [], [], []
            obs, _ = env.reset(seed=seed + ep, options=_sample_dr_init(ep))
            ep_viol = False
            policy.eval()
            for _ in range(ep_steps):
                s_np = obs[:state_dim]
                st = torch.tensor(s_np, dtype=torch.float32, device=device).unsqueeze(0)
                with torch.no_grad():
                    at, lpt = policy.sample(st, deterministic=False)
                    vrt = vr_net(st)
                    vct = vc_net(st) if is_lag else torch.zeros_like(vrt)
                a_np = np.clip(at.squeeze(0).cpu().numpy(), ACTION_LOW_NP, ACTION_HIGH_NP)
                obs_n, r, term, trunc, info = env.step(a_np)
                vf = float(info.get("violation", 0))
                if vf > 0.5:
                    ep_viol = True
                obs_b.append(s_np); act_b.append(a_np); lp_b.append(float(lpt.item()))
                r_b.append(float(r)); c_b.append(vf); vr_b.append(float(vrt.item()))
                vc_b.append(float(vct.item())); d_b.append(float(term or trunc))
                obs = obs_n
                if term or trunc:
                    break

            def _gae(rews, vals, dones, last_v):
                adv = np.zeros(len(rews), dtype=np.float32)
                g = 0.0
                for t in reversed(range(len(rews))):
                    nv = last_v if t == len(rews) - 1 else vals[t + 1]
                    nd = 1.0 - dones[t]
                    g = (rews[t] + 0.99 * nv * nd - vals[t]) + 0.99 * 0.95 * nd * g
                    adv[t] = g
                return adv, adv + np.asarray(vals, dtype=np.float32)

            with torch.no_grad():
                nst = torch.tensor(obs[:state_dim], dtype=torch.float32, device=device).unsqueeze(0)
                lv_r = 0.0 if d_b[-1] > 0.5 else float(vr_net(nst).item())
                lv_c = 0.0 if (not is_lag or d_b[-1] > 0.5) else float(vc_net(nst).item())
            adv_r, ret_r = _gae(r_b, vr_b, d_b, lv_r)
            adv_r_n = (adv_r - adv_r.mean()) / (adv_r.std() + 1e-8)
            if is_lag:
                adv_c, ret_c = _gae(c_b, vc_b, d_b, lv_c)
                lam = float(s_ctrl.lambda_dual)
                adv_comb = (adv_r_n - lam * adv_c) / (1.0 + lam)
            else:
                lam, adv_comb, ret_c = 0.0, adv_r_n, np.zeros_like(ret_r)

            s_all = torch.tensor(np.asarray(obs_b), dtype=torch.float32, device=device)
            a_all = torch.tensor(np.asarray(act_b), dtype=torch.float32, device=device)
            olp = torch.tensor(np.asarray(lp_b), dtype=torch.float32, device=device)
            adv_t = torch.tensor(adv_comb, dtype=torch.float32, device=device)
            retr_t = torch.tensor(ret_r, dtype=torch.float32, device=device)
            retc_t = torch.tensor(ret_c, dtype=torch.float32, device=device)

            policy.train()
            vls = []
            for _ in range(4):
                nlp = policy.log_prob(s_all, a_all)
                ratio = torch.exp(torch.clamp(nlp - olp, -10.0, 10.0))
                pl = -torch.min(ratio * adv_t, torch.clamp(ratio, 0.8, 1.2) * adv_t).mean() + 0.01 * nlp.mean()
                p_opt.zero_grad(); pl.backward(); nn.utils.clip_grad_norm_(policy.parameters(), 1.0); p_opt.step()
                vl = F.smooth_l1_loss(vr_net(s_all), retr_t)
                vr_opt.zero_grad(); vl.backward(); vr_opt.step()
                vls.append(float(vl.item()))
                if is_lag:
                    vcl = F.smooth_l1_loss(vc_net(s_all), retc_t)
                    vc_opt.zero_grad(); vcl.backward(); vc_opt.step()
            if is_lag:
                s_ctrl.record_episode_result(ep_viol)
                lam = s_ctrl.dual_update()
            if ep == 1 or ep % 5 == 0 or ep == n_eps:
                _log_ckpt(ep, policy, reward_critic, failure_ensemble, float(np.mean(vls)), lam, 0.0, False)
        return policy, reward_critic, failure_ensemble, {"history": history, "lambda_dual": lam}

    # 7. TD3 / DDPG (Equalized n_eps + DR!)
    if algo in ("ddpg", "td3"):
        policy = _build_policy(True, state_dim, device)
        q1 = reward_critic
        q2 = RewardCritic(state_dim=state_dim, action_dim=5).to(device)
        q1_t, q2_t, pi_t = copy.deepcopy(q1).eval(), copy.deepcopy(q2).eval(), copy.deepcopy(policy).eval()
        q_opt = optim.AdamW(list(q1.parameters()) + list(q2.parameters()), lr=1e-3)
        p_opt = optim.AdamW(policy.parameters(), lr=3e-4)
        buf = MixedReplayBuffer(state_dim=state_dim, action_dim=5, offline_ratio=0.25)
        buf.load_offline_data(sliced_ds)
        act_high_t = torch.tensor(ACTION_HIGH_NP, dtype=torch.float32, device=device)
        gstep, cls = 0, []
        for ep in range(1, n_eps + 1):
            obs, _ = env.reset(seed=seed + ep, options=_sample_dr_init(ep))
            for _ in range(ep_steps):
                s_np = obs[:state_dim]
                st = torch.tensor(s_np, dtype=torch.float32, device=device).unsqueeze(0)
                with torch.no_grad():
                    ad, _ = policy.sample(st, deterministic=True)
                a_np = np.clip(ad.squeeze(0).cpu().numpy() + np.random.normal(0.0, 0.10, 5) * ACTION_HIGH_NP, ACTION_LOW_NP, ACTION_HIGH_NP).astype(np.float32)
                obs_n, r, term, trunc, info = env.step(a_np)
                buf.add_online(s_np, a_np, float(r), obs_n[:state_dim], float(term), float(info.get("violation", 0)))
                obs = obs_n
                b = buf.sample(128)
                bs, ba, br, bns, bd = b["states"].to(device), b["actions"].to(device), b["rewards"].to(device), b["next_states"].to(device), b["dones"].to(device)
                with torch.no_grad():
                    na, _ = pi_t.sample(bns, deterministic=True)
                    tn = torch.clamp(torch.randn_like(na) * 0.1 * act_high_t, -0.25 * act_high_t, 0.25 * act_high_t)
                    na = torch.clamp(na + tn, torch.zeros_like(act_high_t), act_high_t)
                    tq = br + 0.99 * (1.0 - bd) * torch.min(q1_t(bns, na), q2_t(bns, na))
                ql = F.mse_loss(q1(bs, ba), tq) + F.mse_loss(q2(bs, ba), tq)
                q_opt.zero_grad(); ql.backward(); q_opt.step(); cls.append(float(ql.item()))
                gstep += 1
                if gstep % 2 == 0:
                    ac, _ = policy.sample(bs, deterministic=True)
                    pl = -q1(bs, ac).mean()
                    p_opt.zero_grad(); pl.backward(); nn.utils.clip_grad_norm_(policy.parameters(), 2.0); p_opt.step()
                    with torch.no_grad():
                        for tm, sm in [(q1_t, q1), (q2_t, q2), (pi_t, policy)]:
                            for tp, sp in zip(tm.parameters(), sm.parameters()):
                                tp.data.mul_(0.995).add_(sp.data * 0.005)
                if term or trunc:
                    break
            if ep == 1 or ep % 5 == 0 or ep == n_eps:
                _log_ckpt(ep, policy, q1, failure_ensemble, float(np.mean(cls[-50:])), 0.0, 0.0, False)
        return policy, q1, failure_ensemble, {"history": history, "lambda_dual": 0.0}

    # 8. Off-Policy SAC Family: Standard SAC / SAC-Lagrangian / Lagrangian-SAC / Safe RLHF (+ All Ablations!)
    use_sft = bool(cfg.get("use_sft", algo not in ("sac", "sac_lagrangian_m4")))
    use_cal_ql = bool(cfg.get("use_cal_ql", algo == "safe_rlhf"))
    num_q = int(cfg.get("num_q", 4 if algo == "safe_rlhf" else 2))

    pi_sft = None
    pretrained_q = None
    if use_sft:
        pi_sft = _train_sft_any(_build_policy(use_hurdle, state_dim, device), sliced_ds, epochs=sft_epochs, device=device)
    if use_cal_ql and pi_sft is not None:
        pretrained_q = pretrain_calibrated_critic(
            q_critic=reward_critic, dataset=sliced_ds, policy=pi_sft,
            epochs=cal_epochs, batch_size=128, lr=3e-4, alpha_cql=alpha_cql, device=device,
        )

    agent = SACKLAgent(
        state_dim=state_dim, action_dim=5,
        pi_sft=pi_sft if (use_hurdle and use_sft and kl_beta > 0.0) else None,
        pretrained_q_critic=pretrained_q,
        failure_ensemble=failure_ensemble,
        num_q=num_q, ensemble_size_m=max(1, ensemble_m),
        kl_beta_init=kl_beta, target_kl=target_kl, adaptive_kl=adaptive_kl,
    )
    # Replace actor & pi_sft if testing w/o Hurdle Gate ablation
    if not use_hurdle:
        agent.actor = _build_policy(False, state_dim, device)
        if pi_sft is not None:
            agent.actor.load_state_dict(pi_sft.state_dict())
            agent.pi_sft = copy.deepcopy(pi_sft)
            for p_ in agent.pi_sft.parameters():
                p_.requires_grad = False
            agent.has_sft = (kl_beta > 0.0)
        agent.actor_optimizer = torch.optim.AdamW(agent.actor.parameters(), lr=3e-4, weight_decay=1e-4)
    elif use_sft and kl_beta == 0.0 and pi_sft is not None:
        # Warm-start actor from SFT even when KL anchor is ablated (beta=0)
        agent.actor.load_state_dict(pi_sft.state_dict())

    agent.to(device)
    if use_safety_shield:
        warmstart_failure_ensemble(agent.failure_ensemble, sliced_ds, policy=pi_sft or agent.actor, epochs=3 if fast_debug else 6, device=device)
        agent.target_failure_ensemble.load_state_dict(agent.failure_ensemble.state_dict())
        safety_ctrl = PrimalDualSafetyController(constraint_level=safety_budget, dual_step_size=eta_dual, lambda_init=lambda_init)
        ras_sel = ConfigurableRiskAwareSelector(
            reward_critic=agent.primary_reward_critic,
            failure_critic_ensemble=agent.failure_ensemble,
            num_candidates=num_candidates, safety_budget=safety_budget,
            default_lambda=lambda_init, use_dark_counterfactual=use_dark_cf,
        )
    else:
        safety_ctrl, ras_sel = None, None

    eff_off_ratio = 0.20 if algo == "sac" else 0.30
    buf = MixedReplayBuffer(state_dim=state_dim, action_dim=5, offline_ratio=eff_off_ratio)
    buf.load_offline_data(sliced_ds)

    recent_cls, recent_kls, pre_crash_idx = [], [], []
    for ep in range(1, n_eps + 1):
        obs, _ = env.reset(seed=seed + ep, options=_sample_dr_init(ep))
        ep_viol, ep_len = False, 0
        ep_start_ptr = buf.on_ptr
        if ras_sel is not None and safety_ctrl is not None:
            ras_sel.lambda_dual = safety_ctrl.lambda_dual

        for _ in range(ep_steps):
            s_np = obs[:state_dim]
            vis_vec = obs[192:224] if len(obs) >= 224 else None
            st = torch.tensor(s_np, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                if ras_sel is not None:
                    at, _ = ras_sel.select_action(st, agent.actor, deterministic=False)
                else:
                    at, _ = agent.actor.sample(st, deterministic=False)
                    at = at.squeeze(0)
            a_np = np.clip(at.cpu().numpy(), ACTION_LOW_NP, ACTION_HIGH_NP).astype(np.float32)

            if use_guided_expl and ep <= 10 and train_rng.random() < 0.35:
                if env.current_state.get("ph", 7.0) > 8.0 and train_rng.random() < 0.70:
                    a_np[4] = 0.0
                    a_np[0] = float(train_rng.uniform(4.8, 6.0))
                else:
                    dim = int(train_rng.choice([0, 1, 3, 4]))
                    a_np[dim] = float(train_rng.uniform(ACTION_LOW_NP[dim], ACTION_HIGH_NP[dim]))

            s_curr_d = dict(env.current_state); s_curr_d["biomass"] = float(env.biomass)
            obs_n, r_env, term, trunc, info = env.step(a_np)
            s_next_d = dict(env.current_state); s_next_d["biomass"] = float(env.biomass)
            vf = float(info.get("violation", 0))
            if vf > 0.5:
                ep_viol = True

            eff_r = float(r_env)
            if reward_mode == "manual_shaped":
                eff_r = float(r_env) + compute_manual_shaped_bonus(s_curr_d, a_np, s_next_d)
            elif tri_reward_train is not None and reward_mode in ("pref", "hybrid", "hybrid_sensor", "hybrid_multimodal"):
                r_p, _ = tri_reward_train.r_pref(s_curr_d, a_np, vis_vec)
                eff_r = float(r_p - 50.0 * vf) if reward_mode == "pref" else float(r_env + float(tri_reward_train.alpha) * r_p)

            buf.add_online(s_np, a_np, eff_r, obs_n[:state_dim], float(term), vf)
            ep_len += 1
            obs = obs_n

            if buf.on_size >= 64:
                b = buf.sample_with_priority(
                    batch_size=128,
                    priority_indices=pre_crash_idx if safety_ctrl is not None else None,
                    num_priority=16,
                )
                bs, ba, br = b["states"].to(device), b["actions"].to(device), b["rewards"].to(device)
                bns, bd, bc = b["next_states"].to(device), b["dones"].to(device), b["violations"].to(device)
                cl = agent.update_critics(bs, ba, br, bns, bd)
                recent_cls.append(cl)
                if safety_ctrl is not None:
                    agent.update_failure_critics(bs, ba, bns, bd, bc)
                    lam_c = safety_ctrl.lambda_dual
                else:
                    lam_c = 0.0
                _, kl_v = agent.update_actor(bs, lambda_dual=lam_c)
                recent_kls.append(abs(kl_v))
                agent.soft_update()

            if term or trunc:
                break

        if ep_viol and ep_len > 0:
            for k in range(min(5, ep_len)):
                pre_crash_idx.append((ep_start_ptr + ep_len - 1 - k) % buf.max_size)
        if safety_ctrl is not None:
            safety_ctrl.record_episode_result(ep_viol)
            safety_ctrl.dual_update()

        if ep == 1 or ep % 5 == 0 or ep == n_eps:
            cur_lam = float(safety_ctrl.lambda_dual) if safety_ctrl is not None else 0.0
            _log_ckpt(
                ep, agent.actor, agent.primary_reward_critic, agent.failure_ensemble,
                float(np.mean(recent_cls[-64:])) if recent_cls else 0.0,
                cur_lam,
                float(np.mean(recent_kls[-64:])) if recent_kls else 0.0,
                use_safety_shield,
            )

    final_lam = float(safety_ctrl.lambda_dual) if safety_ctrl is not None else 0.0
    return agent.actor, agent.primary_reward_critic, agent.failure_ensemble, {
        "history": history,
        "stability": compute_learning_stability_metrics(history),
        "lambda_dual": final_lam,
    }
