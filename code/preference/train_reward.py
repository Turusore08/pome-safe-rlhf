"""
Bradley-Terry (T-REX) Reward Model Training & Tri-Reward Architecture (LAPSE Adaptation).

Implements the complete methodology from Section 4 of LAPSE (Gerold et al., 2026):
1. Bradley-Terry Loss Training for an ensemble of M=3 neural networks on preference pairs:
   P_psi(tau_1 > tau_2) = exp(sum r(tau_1)) / [exp(sum r(tau_1)) + exp(sum r(tau_2))]
2. Segment Length Ablation (L_s in {4, 8, 20, comb}) training 4 separate reward ensembles.
3. Ranking accuracy validation on held-out test split (target >= 85%).
4. Tri-Reward Formulation Suite:
   - r_rig   : Rigorous techno-economic reward from physics and PerMenLHK standards
   - r_pref  : Preference-learned reward ensemble mean and epistemic uncertainty
   - r_hybrid: r_rig + alpha * r_pref
"""

import os
import sys
import copy
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split

CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from models.reward_net import RewardNet, RewardEnsemble
from preference.labeling_rubric import (
    PreferenceDataset,
    build_preference_dataset,
    PREF_STATE_FEATURES,
    PREF_ACTION_FEATURES,
)
from environment.reward_rig import compute_state_reward
from evaluation.metrics import compute_step_violation_magnitude


def bradley_terry_loss(
    r_tau1: torch.Tensor,
    r_tau2: torch.Tensor,
    preferred_idx: torch.Tensor,
) -> torch.Tensor:
    """
    Computes the Bradley-Terry ranking loss using logsigmoid.
    If preferred_idx == 0: target is tau_1 > tau_2, loss = -logsigmoid(r1 - r2)
    If preferred_idx == 1: target is tau_2 > tau_1, loss = -logsigmoid(r2 - r1)
    """
    diff = r_tau1 - r_tau2
    # preferred_idx == 0 -> sign = +1.0; preferred_idx == 1 -> sign = -1.0
    label_sign = torch.where(preferred_idx == 0, 1.0, -1.0)
    bt_loss = -F.logsigmoid(label_sign * diff).mean()
    return bt_loss


def _pack_preference_batch(
    batch: List[Dict[str, torch.Tensor]],
    dev: torch.device,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    List[int],
    List[int],
    int,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Concatenates variable-length preference pairs into single forward-pass tensors."""
    len1 = [int(it["tau_1_states"].shape[0]) for it in batch]
    len2 = [int(it["tau_2_states"].shape[0]) for it in batch]
    total_n1 = sum(len1)

    s_cat = torch.cat(
        [it["tau_1_states"] for it in batch] + [it["tau_2_states"] for it in batch],
        dim=0,
    ).to(dev)
    a_cat = torch.cat(
        [it["tau_1_actions"] for it in batch] + [it["tau_2_actions"] for it in batch],
        dim=0,
    ).to(dev)

    r1_rig_sum = torch.stack(
        [
            it["tau_1_rig_rewards"].sum()
            if "tau_1_rig_rewards" in it
            else torch.tensor(0.0, dtype=torch.float32)
            for it in batch
        ]
    ).to(dev)
    r2_rig_sum = torch.stack(
        [
            it["tau_2_rig_rewards"].sum()
            if "tau_2_rig_rewards" in it
            else torch.tensor(0.0, dtype=torch.float32)
            for it in batch
        ]
    ).to(dev)
    pref_vec = torch.stack([it["preferred_idx"] for it in batch]).to(dev)
    return s_cat, a_cat, len1, len2, total_n1, r1_rig_sum, r2_rig_sum, pref_vec


def generate_diverse_env_trajectories(
    num_runs: int = 60,
    seed: int = 42,
) -> List[Dict[str, np.ndarray]]:
    """
    Generate balanced closed-loop 6-hour trajectories in POMEReactorEnv spanning:
      - early_dark_compliant: early brief illumination while pH < 7.8 & COD > 1800, then dark + aeration
      - pure_dark_compliant: zero illumination heterotrophic-aerobic polishing
      - mid_light_500_fail: 500 lux above pH 8.1 showing saturating haldane kinetics still fail PerMenLH pH
      - high_light_drift: excessive illumination causing alkaline overshoot (pH > 9.3)
      - wasteful_chatter: oscillatory suboptimal actuator dosing
      - boundary_explorer: wide stochastic exploration of state-action space
    """
    from environment.pome_reactor_env import POMEReactorEnv
    from environment.reward_rig import compute_action_cost

    rng = np.random.default_rng(seed)
    trajectories: List[Dict[str, np.ndarray]] = []

    archetypes = [
        "early_dark_compliant",
        "pure_dark_compliant",
        "mid_light_500_fail",
        "high_light_drift",
        "wasteful_chatter",
        "boundary_explorer",
    ]

    for r_i in range(num_runs):
        mode = archetypes[r_i % len(archetypes)]
        init_state = {
            "cod": float(np.clip(rng.normal(4200.0, 750.0), 2500.0, 6500.0)),
            "ph": float(np.clip(rng.normal(7.2, 0.45), 6.2, 8.2)),
            "dissolved_oxygen": float(np.clip(rng.normal(1.2, 0.4), 0.3, 2.8)),
            "biomass": float(np.clip(rng.normal(0.25, 0.08), 0.08, 0.45)),
        }
        env = POMEReactorEnv(seed=7000 + r_i, max_steps=64, decision_horizon_hours=6.0)
        env.reset(seed=7000 + r_i, options={"initial_state": init_state})

        s_list, a_list, v_list, dcv_list, cost_list, r_list = [], [], [], [], [], []
        for step in range(64):
            cs = dict(env.current_state)
            ph = float(cs["ph"])
            cod = float(cs["cod"])
            bio = float(env.biomass)

            if mode == "early_dark_compliant":
                aer = 5.5 if float(cs["dissolved_oxygen"]) < 6.0 else 5.2
                bic = 0.6 if ph < 6.8 else 0.0
                ino = 20.0 if (step == 0 and bio < 0.25) else 0.0
                mol = 0.0
                light = 1400.0 if (ph < 7.8 and cod > 1800.0) else 0.0
            elif mode == "pure_dark_compliant":
                aer = 5.6
                bic = 0.5 if ph < 6.8 else 0.0
                ino = 0.0
                mol = 0.0
                light = 0.0
            elif mode == "mid_light_500_fail":
                aer = 5.5
                bic = 0.4 if ph < 6.9 else 0.0
                ino = 0.0
                mol = 0.0
                light = 1800.0 if ph < 8.3 else 500.0
            elif mode == "high_light_drift":
                aer = 5.6
                bic = 0.8 if ph < 8.0 else 0.0
                ino = 10.0 if step < 3 else 0.0
                mol = 0.0
                light = float(rng.uniform(2500.0, 4800.0))
            elif mode == "wasteful_chatter":
                aer = 5.9 if (step % 2 == 0) else 1.2
                bic = 3.5 if (step % 3 == 0) else 0.0
                ino = 45.0 if (step % 5 == 0) else 0.0
                mol = 8.0 if (step % 4 == 0) else 0.0
                light = 4200.0 if (step % 2 == 0) else 300.0
            else:
                aer = float(rng.uniform(0.5, 5.8))
                bic = float(rng.uniform(0.0, 2.5)) if rng.random() < 0.25 else 0.0
                ino = 0.0
                mol = float(rng.uniform(0.0, 5.0)) if rng.random() < 0.20 else 0.0
                light = float(rng.uniform(0.0, 3800.0))

            act = np.clip(np.array([aer, bic, ino, mol, light], dtype=np.float32), [0, 0, 0, 0, 0], [6, 5, 100, 20, 5000])
            s_vec = np.array([
                float(cs["cod"]), float(cs["bod"]), float(cs["total_organic_carbon"]),
                float(cs["total_suspended_solids"]), float(cs["ph"]), float(cs["dissolved_oxygen"]),
                float(cs["total_dissolved_solids"]), float(cs["dissolved_ammonia"]),
                float(cs["water_temperature"]), bio,
            ], dtype=np.float32)

            _, rew, term, trunc, info = env.step(act)
            v_flag, d_cv = compute_step_violation_magnitude(env.current_state)
            s_list.append(s_vec)
            a_list.append(act)
            v_list.append(float(v_flag))
            dcv_list.append(float(d_cv))
            cost_list.append(float(compute_action_cost(act)))
            r_list.append(float(rew))
            if term or trunc:
                break

        if len(s_list) >= 4:
            trajectories.append({
                "run_id": f"env_{mode}_{r_i:02d}",
                "states": np.asarray(s_list, dtype=np.float32),
                "actions": np.asarray(a_list, dtype=np.float32),
                "violations": np.asarray(v_list, dtype=np.float32),
                "d_cv": np.asarray(dcv_list, dtype=np.float32),
                "costs": np.asarray(cost_list, dtype=np.float32),
                "rewards": np.asarray(r_list, dtype=np.float32),
            })
    return trajectories


def train_single_reward_ensemble(
    dataset: PreferenceDataset,
    segment_length_name: str = "comb",
    epochs: int = 24,
    lr: float = 2e-3,
    batch_size: int = 32,
    state_dim: int = 10,
    action_dim: int = 5,
    ensemble_size: int = 3,
    save_dir: str = "checkpoints",
    val_split: float = 0.20,
    seed: int = 42,
    alpha_res: float = 2.0,
    lambda_res: float = 1e-3,
    save_path: Optional[str] = None,
    device: Optional[torch.device] = None,
) -> Tuple[RewardEnsemble, Dict[str, float]]:
    """
    Trains an ensemble of M RewardNet preference models r_pref(s, a) using normalized inputs
    and pure Bradley-Terry trajectory segment ranking loss so r_pref provides a strong,
    distinct RLHF preference signal (pH corridor [6, 9], smooth actuation, PerMenLH compliance)
    on top of physics reward r_rig: r_hybrid = r_rig + alpha_res * r_pref.
    """
    torch.manual_seed(seed)
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_total = len(dataset)
    n_val = max(1, int(n_total * val_split))
    n_train = n_total - n_val
    train_set, val_set = random_split(
        dataset, [n_train, n_val], generator=torch.Generator().manual_seed(seed)
    )

    # Fit input z-score normalizers on train split so multi-scale states/actions (pH vs TDS) carry equal signal
    train_states = torch.cat(
        [train_set[i]["tau_1_states"] for i in range(len(train_set))]
        + [train_set[i]["tau_2_states"] for i in range(len(train_set))],
        dim=0,
    )
    train_actions = torch.cat(
        [train_set[i]["tau_1_actions"] for i in range(len(train_set))]
        + [train_set[i]["tau_2_actions"] for i in range(len(train_set))],
        dim=0,
    )
    s_mean = train_states.mean(dim=0)
    s_std = torch.clamp(train_states.std(dim=0), min=1e-4)
    a_mean = train_actions.mean(dim=0)
    a_std = torch.clamp(train_actions.std(dim=0), min=1e-4)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, collate_fn=lambda x: x)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, collate_fn=lambda x: x)

    ensemble = RewardEnsemble(
        state_dim=state_dim, action_dim=action_dim, ensemble_size=ensemble_size
    ).to(dev)
    ensemble.set_normalizers(s_mean, s_std, a_mean, a_std)

    optimizers = [
        torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=2e-4)
        for m in ensemble.models
    ]

    for epoch in range(epochs):
        for m in ensemble.models:
            m.train()

        train_losses = [0.0] * ensemble_size
        n_batches = 0

        for batch in train_loader:
            s_cat, a_cat, len1, len2, total_n1, _, _, pref_vec = _pack_preference_batch(
                batch, dev
            )
            for m_idx, (model, opt) in enumerate(zip(ensemble.models, optimizers)):
                res_all = model(s_cat, a_cat)
                split1 = torch.split(res_all[:total_n1], len1)
                split2 = torch.split(res_all[total_n1:], len2)

                r1_pref_sum = torch.stack([seg.sum() for seg in split1])
                r2_pref_sum = torch.stack([seg.sum() for seg in split2])

                bt_l = bradley_terry_loss(r1_pref_sum, r2_pref_sum, pref_vec)
                # Strong zero-centering keeps compliant states positive and alkaline drift states negative (no survival-time hacking)
                zero_center_reg = 0.50 * (res_all.mean().pow(2))
                batch_loss = bt_l + zero_center_reg

                opt.zero_grad()
                batch_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                train_losses[m_idx] += float(batch_loss.item())
            n_batches += 1

    # Evaluate validation ranking accuracy purely from learned preference reward r_pref
    for m in ensemble.models:
        m.eval()

    val_correct = 0
    val_total = 0
    val_loss_sum = 0.0

    with torch.no_grad():
        for batch in val_loader:
            s_cat, a_cat, len1, len2, total_n1, _, _, pref_vec = _pack_preference_batch(
                batch, dev
            )
            r1_preds, r2_preds = [], []
            for m in ensemble.models:
                res_all = m(s_cat, a_cat)
                split1 = torch.split(res_all[:total_n1], len1)
                split2 = torch.split(res_all[total_n1:], len2)
                r1_preds.append(torch.stack([seg.sum() for seg in split1]))
                r2_preds.append(torch.stack([seg.sum() for seg in split2]))

            r1_mean = torch.stack(r1_preds, dim=0).mean(dim=0)
            r2_mean = torch.stack(r2_preds, dim=0).mean(dim=0)

            pred_choice = torch.where(r1_mean >= r2_mean, 0, 1)
            val_correct += int((pred_choice == pref_vec).sum().item())
            val_total += len(batch)

            label_sign = torch.where(pref_vec == 0, 1.0, -1.0)
            val_loss_sum += float(F.softplus(-label_sign * (r1_mean - r2_mean)).sum().item())

    val_acc = (val_correct / max(1, val_total)) * 100.0
    val_loss = val_loss_sum / max(1, val_total)

    # Save model checkpoint
    resolved_save_path = save_path if save_path is not None else os.path.join(save_dir, f"reward_ensemble_Ls_{segment_length_name}.pt")
    os.makedirs(os.path.dirname(os.path.abspath(resolved_save_path)), exist_ok=True)
    torch.save(
        {
            "ensemble_state_dict": ensemble.state_dict(),
            "segment_length": segment_length_name,
            "state_dim": state_dim,
            "action_dim": action_dim,
            "ensemble_size": ensemble_size,
            "alpha_res": alpha_res,
            "val_accuracy": val_acc,
            "val_loss": val_loss,
            "features_state": PREF_STATE_FEATURES,
            "features_action": PREF_ACTION_FEATURES,
        },
        resolved_save_path,
    )
    print(
        f"[Reward Training: L_s={segment_length_name:4s}] "
        f"Validation Accuracy: {val_acc:5.1f}% | Val BT-Loss: {val_loss:.4f} | Saved: {resolved_save_path}"
    )

    metrics = {
        "segment_length": segment_length_name,
        "val_accuracy": val_acc,
        "val_loss": val_loss,
        "save_path": resolved_save_path,
    }
    return ensemble, metrics


def train_reward_model(
    dataset: PreferenceDataset,
    epochs: int = 24,
    lr: float = 2e-3,
    batch_size: int = 32,
    state_dim: Optional[int] = None,
    action_dim: int = 5,
    ensemble_size: int = 3,
    save_path: str = "checkpoints/reward_ensemble.pt",
    alpha_res: float = 2.0,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> RewardEnsemble:
    """Wrapper training standalone normalized Bradley-Terry RewardEnsemble compatible with run_pipeline.py."""
    if state_dim is None and len(dataset) > 0:
        state_dim = int(dataset[0]["tau_1_states"].shape[-1])
    inferred_state_dim = state_dim or 10
    ensemble, _ = train_single_reward_ensemble(
        dataset=dataset,
        segment_length_name="comb",
        epochs=epochs,
        lr=lr,
        batch_size=batch_size,
        state_dim=inferred_state_dim,
        action_dim=action_dim,
        ensemble_size=ensemble_size,
        alpha_res=alpha_res,
        save_path=save_path,
        seed=seed,
        device=device,
    )
    return ensemble


def train_preference_ablation_suite(
    transitions_csv: Optional[str] = None,
    save_dir: str = "checkpoints",
    epochs: int = 24,
    num_pairs_per_horizon: int = 1200,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """
    Executes the full segment length ablation (L_s in {4, 8, 20, comb})
    using balanced 6h POMEReactorEnv closed-loop trajectories (with CSV fallback if empty).
    """
    print("=" * 80)
    print("PREFERENCE LEARNING SUITE: SEGMENT LENGTH ABLATION (L_s in {4, 8, 20, comb})")
    print("=" * 80)

    from preference.segment_sampler import load_runs_from_transitions_csv

    env_trajs = generate_diverse_env_trajectories(num_runs=60, seed=seed)
    csv_path = transitions_csv or os.path.join(CODE_DIR, "data", "synthetic_pome_transitions.csv")
    if env_trajs:
        combined_trajs = env_trajs
    elif os.path.exists(csv_path):
        csv_trajs = list(load_runs_from_transitions_csv(csv_path).values())[:10]
        for tr in csv_trajs:
            tr["states"] = tr["states"][::6]
            tr["actions"] = tr["actions"][::6]
            tr["violations"] = tr["violations"][::6]
            tr["d_cv"] = tr["d_cv"][::6]
            tr["costs"] = tr["costs"][::6] * 6.0
        combined_trajs = csv_trajs
    else:
        combined_trajs = []

    horizons = [4, 8, 20, "comb"]
    suite_results = {}

    for L_s in horizons:
        name = str(L_s)
        dataset_path = os.path.join(save_dir, f"preference_dataset_Ls_{name}.pt")
        print(f"\n[1/2] Sampling and labeling preference dataset for L_s={name} ({num_pairs_per_horizon} pairs)...")
        dataset = build_preference_dataset(
            trajectories=combined_trajs,
            num_pairs=num_pairs_per_horizon,
            segment_length=L_s,
            save_path=dataset_path,
            seed=seed,
        )
        print(f"[2/2] Training 3-model preference reward ensemble for L_s={name}...")
        _, metrics = train_single_reward_ensemble(
            dataset=dataset,
            segment_length_name=name,
            epochs=epochs,
            save_dir=save_dir,
            seed=seed,
        )
        suite_results[name] = metrics

    print("\n" + "=" * 80)
    print("PREFERENCE LEARNING ABLATION SUMMARY (LAPSE Benchmark)")
    print("=" * 80)
    for name, m in suite_results.items():
        print(f"Horizon L_s = {name:4s} -> Validation Ranking Accuracy: {m['val_accuracy']:.2f}% | Loss: {m['val_loss']:.4f}")
    return suite_results


class TriRewardEvaluator:
    """
    Unified Tri-Reward Interface providing:
      1. r_rig    : Rigorous techno-economic state reward (E + B + Q) - (CT + CO) - penalty
      2. r_pref   : Preference model ensemble prediction r_hat_pref(s, a)
      3. r_hybrid : r_rig + alpha * r_pref
    """

    def __init__(
        self,
        ensemble_checkpoint_path: Optional[str] = None,
        alpha: Optional[float] = None,
        device: Optional[torch.device] = None,
    ):
        self.alpha = 0.5 if alpha is None else alpha
        self.dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.ensemble = None

        if ensemble_checkpoint_path and os.path.exists(ensemble_checkpoint_path):
            ckpt = torch.load(ensemble_checkpoint_path, map_location=self.dev, weights_only=False)
            self.state_dim = ckpt.get("state_dim", 10)
            self.action_dim = ckpt.get("action_dim", 5)
            self.ensemble_size = ckpt.get("ensemble_size", 3)
            if alpha is None and "alpha_res" in ckpt:
                self.alpha = float(ckpt["alpha_res"])
            self.ensemble = RewardEnsemble(
                state_dim=self.state_dim, action_dim=self.action_dim, ensemble_size=self.ensemble_size
            ).to(self.dev)
            self.ensemble.load_state_dict(ckpt["ensemble_state_dict"])
            self.ensemble.eval()
        else:
            self.state_dim = 10
            self.action_dim = 5

    def r_rig(
        self,
        state_dict: Dict[str, float],
        action_vec: np.ndarray,
        next_state_dict: Optional[Dict[str, float]] = None,
        dt_hours: float = 6.0,
    ) -> float:
        curr_s = dict(state_dict)
        if "light_intensity" not in curr_s and len(action_vec) >= 5:
            curr_s["light_intensity"] = float(action_vec[4])
        ns = dict(next_state_dict) if next_state_dict is not None else dict(curr_s)
        b_curr = float(curr_s.get("biomass", curr_s.get("biomass_gL", 0.5)))
        b_next = float(ns.get("biomass", ns.get("biomass_gL", 0.5)))
        r_base, _ = compute_state_reward(
            s_curr_dict=curr_s,
            a_t=action_vec,
            s_next_dict=ns,
            biomass_curr=b_curr,
            biomass_next=b_next,
            dt_hours=dt_hours,
        )
        v_flag, _ = compute_step_violation_magnitude(ns)
        return float(r_base - 50.0 * v_flag)

    def r_pref(
        self,
        state_vec: np.ndarray,
        action_vec: np.ndarray,
    ) -> Tuple[float, float]:
        """Returns (mean_reward, epistemic_std)."""
        if self.ensemble is None:
            # Fallback prior if no model loaded
            return 0.0, 0.0

        s_t = torch.tensor(state_vec, dtype=torch.float32, device=self.dev).unsqueeze(0)
        a_t = torch.tensor(action_vec, dtype=torch.float32, device=self.dev).unsqueeze(0)
        with torch.no_grad():
            mu, std = self.ensemble(s_t, a_t)
        return float(mu.item()), float(std.item())

    def r_hybrid(
        self,
        state_dict: Dict[str, float],
        state_vec: np.ndarray,
        action_vec: np.ndarray,
        next_state_dict: Optional[Dict[str, float]] = None,
        alpha: Optional[float] = None,
    ) -> float:
        eff_alpha = alpha if alpha is not None else self.alpha
        r_r = self.r_rig(state_dict, action_vec, next_state_dict)
        r_p, _ = self.r_pref(state_vec, action_vec)
        return float(r_r + eff_alpha * r_p)

    def evaluate(
        self,
        state_dict: Dict[str, float],
        action_vec: np.ndarray,
        next_state_dict: Optional[Dict[str, float]] = None,
    ) -> Tuple[float, float, float]:
        """Convenience method returning (r_rig, r_pref, r_hybrid)."""
        ns = next_state_dict or state_dict
        r_r = self.r_rig(state_dict, action_vec, ns)

        s_vec = np.array([
            float(state_dict.get("cod", 4000.0)),
            float(state_dict.get("bod", 2000.0)),
            float(state_dict.get("toc", state_dict.get("total_organic_carbon", 1200.0))),
            float(state_dict.get("tss", state_dict.get("total_suspended_solids", 1500.0))),
            float(state_dict.get("ph", 7.5)),
            float(state_dict.get("do", state_dict.get("dissolved_oxygen", 4.0))),
            float(state_dict.get("tds", state_dict.get("total_dissolved_solids", 6000.0))),
            float(state_dict.get("dissolved_ammonia", state_dict.get("nh3", state_dict.get("ammonia", 50.0)))),
            float(state_dict.get("water_temp", state_dict.get("water_temperature", 30.0))),
            float(state_dict.get("biomass", state_dict.get("biomass_gL", 0.5))),
        ], dtype=np.float32)

        r_p, _ = self.r_pref(s_vec, action_vec)
        r_h = float(r_r + self.alpha * r_p)
        return float(r_r), float(r_p), float(r_h)


if __name__ == "__main__":
    train_preference_ablation_suite()
