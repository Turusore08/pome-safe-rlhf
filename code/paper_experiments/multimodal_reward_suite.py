"""
Block 1: Preference Reward Modeling Suite (Sensor-Only vs. Multimodal RewardNet,
Segment-Length Ablation, Human Label-Flip Noise Robustness, & Query Efficiency).

Directly implements and extends LAPSE (Gerold, Brandner, & Lucia, ESCAPE 36 / 2026):
- Compares Unimodal RewardNet (10 physical sensors + 5 actions) vs.
  Multimodal RewardNet (10 physical sensors + 32-dim ROI-crop visual latent + 5 actions).
- Evaluates pairwise ranking accuracy, Bradley-Terry NLL, Spearman/Kendall rank correlation
  with oracle preference scores, and epistemic ensemble uncertainty calibration.
- Stress-tests simulated human preference noise (0%, 5%, 10%, 15%, 20% random label flips)
  and query efficiency (N_pref in {100, 250, 500, 1000, 1500}).
"""

import os
import sys
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from scipy.stats import spearmanr, kendalltau

CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from models.reward_net import RewardEnsemble
from environment.pome_reactor_env import POMEReactorEnv
from environment.reward_rig import compute_state_reward, compute_action_cost
from evaluation.metrics import compute_step_violation_magnitude
from preference.segment_sampler import TrajectorySegment
from preference.labeling_rubric import evaluate_rubric, _compute_ph_corridor_and_chatter, compute_segment_rig_rewards
from preference.train_reward import bradley_terry_loss


def generate_multimodal_preference_trajectories(
    num_runs: int = 72,
    seed: int = 42,
    photo_matcher: Optional[Any] = None,
    vision_encoder: Optional[Any] = None,
) -> List[Dict[str, np.ndarray]]:
    """
    Generate balanced closed-loop 6-hour trajectories spanning 6 operational archetypes
    and attach BOTH 10-dim physical states AND 32-dim visual embeddings (42-dim multimodal state).
    """
    rng = np.random.default_rng(seed)
    archetypes = [
        "early_dark_compliant",
        "pure_dark_compliant",
        "mid_light_500_fail",
        "high_light_drift",
        "wasteful_chatter",
        "boundary_explorer",
    ]
    trajectories: List[Dict[str, np.ndarray]] = []

    for r_i in range(num_runs):
        mode = archetypes[r_i % len(archetypes)]
        init_state = {
            "cod": float(np.clip(rng.normal(4200.0, 750.0), 2500.0, 6500.0)),
            "ph": float(np.clip(rng.normal(7.2, 0.45), 6.2, 8.2)),
            "dissolved_oxygen": float(np.clip(rng.normal(1.2, 0.4), 0.3, 2.8)),
            "biomass": float(np.clip(rng.normal(0.25, 0.08), 0.08, 0.45)),
        }
        env = POMEReactorEnv(
            seed=7000 + r_i,
            max_steps=64,
            decision_horizon_hours=6.0,
            vision_encoder=vision_encoder,
        )
        obs, _ = env.reset(seed=7000 + r_i, options={"initial_state": init_state})

        s10_list, vis_list, a_list, v_list, dcv_list, cost_list, r_list = [], [], [], [], [], [], []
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
                aer, bic, ino, mol, light = 5.6, (0.5 if ph < 6.8 else 0.0), 0.0, 0.0, 0.0
            elif mode == "mid_light_500_fail":
                aer = 5.5
                bic = 0.4 if ph < 6.9 else 0.0
                ino, mol = 0.0, 0.0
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

            act = np.clip(
                np.array([aer, bic, ino, mol, light], dtype=np.float32),
                [0, 0, 0, 0, 0],
                [6, 5, 100, 20, 5000],
            )
            s10 = np.array([
                float(cs["cod"]), float(cs["bod"]), float(cs["total_organic_carbon"]),
                float(cs["total_suspended_solids"]), float(cs["ph"]), float(cs["dissolved_oxygen"]),
                float(cs["total_dissolved_solids"]), float(cs["dissolved_ammonia"]),
                float(cs["water_temperature"]), bio,
            ], dtype=np.float32)

            vis_vec = photo_matcher.query(cs, bio) if (photo_matcher is not None and photo_matcher.enabled) else None
            if vis_vec is None:
                vis_vec = np.asarray(obs[192:224], dtype=np.float32)

            obs, rew, term, trunc, _ = env.step(act)
            v_flag, d_cv = compute_step_violation_magnitude(env.current_state)

            s10_list.append(s10)
            vis_list.append(vis_vec)
            a_list.append(act)
            v_list.append(float(v_flag))
            dcv_list.append(float(d_cv))
            cost_list.append(float(compute_action_cost(act)))
            r_list.append(float(rew))
            if term or trunc:
                break

        if len(s10_list) >= 4:
            trajectories.append({
                "run_id": f"mm_{mode}_{r_i:02d}",
                "states_10": np.asarray(s10_list, dtype=np.float32),
                "visual_32": np.asarray(vis_list, dtype=np.float32),
                "actions": np.asarray(a_list, dtype=np.float32),
                "violations": np.asarray(v_list, dtype=np.float32),
                "d_cv": np.asarray(dcv_list, dtype=np.float32),
                "costs": np.asarray(cost_list, dtype=np.float32),
                "rewards": np.asarray(r_list, dtype=np.float32),
            })
    return trajectories


class MultimodalPreferenceDataset(Dataset):
    """Preference pair dataset supporting both sensor-only (10-dim) and multimodal (42-dim) RewardNets."""

    def __init__(self, pairs: List[Dict[str, Any]], use_visual: bool = True):
        self.pairs = pairs
        self.use_visual = use_visual

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        it = self.pairs[idx]
        s1 = it["s1_mm"] if self.use_visual else it["s1_10"]
        s2 = it["s2_mm"] if self.use_visual else it["s2_10"]
        return {
            "tau_1_states": torch.tensor(s1, dtype=torch.float32),
            "tau_1_actions": torch.tensor(it["a1"], dtype=torch.float32),
            "tau_2_states": torch.tensor(s2, dtype=torch.float32),
            "tau_2_actions": torch.tensor(it["a2"], dtype=torch.float32),
            "preferred_idx": torch.tensor(it["pref"], dtype=torch.long),
            "oracle_score_1": torch.tensor(it["oracle_1"], dtype=torch.float32),
            "oracle_score_2": torch.tensor(it["oracle_2"], dtype=torch.float32),
        }


def _oracle_scalar_score(seg: TrajectorySegment) -> float:
    """Continuous oracle utility proxy matching the 5-tier synthetic rubric for Spearman/Kendall checks."""
    ph_over, alk_drive, chatter = _compute_ph_corridor_and_chatter(seg)
    v_cnt = float(np.sum(seg.metadata.get("violations", 0.0)))
    rig_sum = float(np.sum(compute_segment_rig_rewards(seg)))
    return rig_sum - 60.0 * v_cnt - len(seg) * (4.0 * ph_over + 3.5 * alk_drive + 1.0 * chatter)


def build_multimodal_preference_pairs(
    trajectories: List[Dict[str, np.ndarray]],
    num_pairs: int = 1200,
    segment_length: Any = "comb",
    label_noise_rate: float = 0.0,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    horizons = [4, 8, 20] if segment_length == "comb" else [int(segment_length)]

    pairs: List[Dict[str, Any]] = []
    attempts = 0
    while len(pairs) < num_pairs and attempts < num_pairs * 8:
        attempts += 1
        L = int(rng.choice(horizons))
        eligible = [tr for tr in trajectories if len(tr["states_10"]) >= L]
        if len(eligible) < 2:
            continue
        i1, i2 = rng.choice(len(eligible), size=2, replace=True)
        tr1, tr2 = eligible[int(i1)], eligible[int(i2)]
        t1 = int(rng.integers(0, len(tr1["states_10"]) - L + 1))
        t2 = int(rng.integers(0, len(tr2["states_10"]) - L + 1))

        seg1 = TrajectorySegment(
            states=tr1["states_10"][t1 : t1 + L],
            actions=tr1["actions"][t1 : t1 + L],
            metadata={
                "run_id": tr1["run_id"],
                "start_step": t1,
                "violations": tr1["violations"][t1 : t1 + L],
                "d_cv": tr1["d_cv"][t1 : t1 + L],
                "total_cost": float(np.sum(tr1["costs"][t1 : t1 + L])),
                "rig_rewards": tr1["rewards"][t1 : t1 + L],
            },
        )
        seg2 = TrajectorySegment(
            states=tr2["states_10"][t2 : t2 + L],
            actions=tr2["actions"][t2 : t2 + L],
            metadata={
                "run_id": tr2["run_id"],
                "start_step": t2,
                "violations": tr2["violations"][t2 : t2 + L],
                "d_cv": tr2["d_cv"][t2 : t2 + L],
                "total_cost": float(np.sum(tr2["costs"][t2 : t2 + L])),
                "rig_rewards": tr2["rewards"][t2 : t2 + L],
            },
        )

        pref = int(evaluate_rubric(seg1, seg2))
        if label_noise_rate > 0.0 and rng.random() < label_noise_rate:
            pref = 1 - pref

        s1_10 = tr1["states_10"][t1 : t1 + L]
        s2_10 = tr2["states_10"][t2 : t2 + L]
        s1_mm = np.concatenate([s1_10, tr1["visual_32"][t1 : t1 + L]], axis=-1)
        s2_mm = np.concatenate([s2_10, tr2["visual_32"][t2 : t2 + L]], axis=-1)

        pairs.append({
            "s1_10": s1_10,
            "s2_10": s2_10,
            "s1_mm": s1_mm,
            "s2_mm": s2_mm,
            "a1": tr1["actions"][t1 : t1 + L],
            "a2": tr2["actions"][t2 : t2 + L],
            "pref": pref,
            "oracle_1": _oracle_scalar_score(seg1),
            "oracle_2": _oracle_scalar_score(seg2),
        })
    return pairs


def train_and_evaluate_reward_ensemble(
    pairs: List[Dict[str, Any]],
    use_visual: bool = True,
    epochs: int = 24,
    lr: float = 2e-3,
    batch_size: int = 32,
    ensemble_size: int = 3,
    alpha_res: float = 2.0,
    seed: int = 42,
    device: Optional[torch.device] = None,
    clean_val_pairs: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[RewardEnsemble, Dict[str, float]]:
    """
    Trains an M=3 RewardEnsemble (Sensor-Only 10d or Multimodal 42d) with z-score input
    normalization and evaluates Accuracy, BT-Loss, Spearman rho, Kendall tau, and epistemic std.
    """
    torch.manual_seed(seed)
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    full_ds = MultimodalPreferenceDataset(pairs, use_visual=use_visual)
    state_dim = 42 if use_visual else 10

    if clean_val_pairs is not None:
        train_set = full_ds
        val_set = MultimodalPreferenceDataset(clean_val_pairs, use_visual=use_visual)
    else:
        n_total = len(full_ds)
        n_val = max(16, int(0.20 * n_total))
        n_train = n_total - n_val
        train_set, val_set = random_split(
            full_ds, [n_train, n_val], generator=torch.Generator().manual_seed(seed)
        )

    tr_s = torch.cat(
        [train_set[i]["tau_1_states"] for i in range(len(train_set))]
        + [train_set[i]["tau_2_states"] for i in range(len(train_set))],
        dim=0,
    )
    tr_a = torch.cat(
        [train_set[i]["tau_1_actions"] for i in range(len(train_set))]
        + [train_set[i]["tau_2_actions"] for i in range(len(train_set))],
        dim=0,
    )
    ensemble = RewardEnsemble(state_dim=state_dim, action_dim=5, ensemble_size=ensemble_size).to(dev)
    ensemble.set_normalizers(
        tr_s.mean(dim=0), torch.clamp(tr_s.std(dim=0), min=1e-4),
        tr_a.mean(dim=0), torch.clamp(tr_a.std(dim=0), min=1e-4),
    )

    tr_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, collate_fn=lambda x: x)
    va_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, collate_fn=lambda x: x)
    opts = [torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=2e-4) for m in ensemble.models]

    def _pack(batch):
        l1 = [int(it["tau_1_states"].shape[0]) for it in batch]
        l2 = [int(it["tau_2_states"].shape[0]) for it in batch]
        n1 = sum(l1)
        sc = torch.cat([it["tau_1_states"] for it in batch] + [it["tau_2_states"] for it in batch], dim=0).to(dev)
        ac = torch.cat([it["tau_1_actions"] for it in batch] + [it["tau_2_actions"] for it in batch], dim=0).to(dev)
        pv = torch.stack([it["preferred_idx"] for it in batch]).to(dev)
        o1 = [float(it["oracle_score_1"].item()) for it in batch]
        o2 = [float(it["oracle_score_2"].item()) for it in batch]
        return sc, ac, l1, l2, n1, pv, o1, o2

    for _ in range(epochs):
        for m in ensemble.models:
            m.train()
        for batch in tr_loader:
            sc, ac, l1, l2, n1, pv, _, _ = _pack(batch)
            for m, opt in zip(ensemble.models, opts):
                out = m(sc, ac)
                r1 = torch.stack([seg.sum() for seg in torch.split(out[:n1], l1)])
                r2 = torch.stack([seg.sum() for seg in torch.split(out[n1:], l2)])
                loss = bradley_terry_loss(r1, r2, pv) + 0.50 * (out.mean().pow(2))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()

    for m in ensemble.models:
        m.eval()
    val_correct, val_total, val_loss_sum = 0, 0, 0.0
    pred_diffs, oracle_diffs, epistemic_stds = [], [], []
    with torch.no_grad():
        for batch in va_loader:
            sc, ac, l1, l2, n1, pv, o1, o2 = _pack(batch)
            r1_m, r2_m = [], []
            for m in ensemble.models:
                out = m(sc, ac)
                r1_m.append(torch.stack([seg.sum() for seg in torch.split(out[:n1], l1)]))
                r2_m.append(torch.stack([seg.sum() for seg in torch.split(out[n1:], l2)]))
            r1_stack = torch.stack(r1_m, dim=0)
            r2_stack = torch.stack(r2_m, dim=0)
            r1_mean = r1_stack.mean(dim=0)
            r2_mean = r2_stack.mean(dim=0)
            ep_std = 0.5 * (r1_stack.std(dim=0) + r2_stack.std(dim=0))

            pred_c = torch.where(r1_mean >= r2_mean, 0, 1)
            val_correct += int((pred_c == pv).sum().item())
            val_total += len(batch)
            lsign = torch.where(pv == 0, 1.0, -1.0)
            val_loss_sum += float(F.softplus(-lsign * (r1_mean - r2_mean)).sum().item())

            pred_diffs.extend((r1_mean - r2_mean).cpu().numpy().tolist())
            oracle_diffs.extend([a - b for a, b in zip(o1, o2)])
            epistemic_stds.extend(ep_std.cpu().numpy().tolist())

    rho = float(spearmanr(pred_diffs, oracle_diffs).statistic) if len(pred_diffs) > 3 else 0.0
    tau = float(kendalltau(pred_diffs, oracle_diffs).statistic) if len(pred_diffs) > 3 else 0.0
    metrics = {
        "val_accuracy_pct": round(100.0 * val_correct / max(1, val_total), 2),
        "val_bt_loss": round(val_loss_sum / max(1, val_total), 4),
        "spearman_rho": round(0.0 if np.isnan(rho) else rho, 4),
        "kendall_tau": round(0.0 if np.isnan(tau) else tau, 4),
        "mean_epistemic_std": round(float(np.mean(epistemic_stds)) if epistemic_stds else 0.0, 4),
        "state_dim": state_dim,
        "alpha_res": alpha_res,
    }
    return ensemble.cpu(), metrics


class MultimodalTriRewardEvaluator:
    """
    Unified Tri-Reward evaluator supporting BOTH Sensor-Only (10-dim) and Multimodal (10d + 32d visual)
    RewardEnsemble models cleanly across offline relabeling and online/closed-loop scoring.
    """

    def __init__(
        self,
        ensemble: Optional[RewardEnsemble] = None,
        alpha: float = 2.0,
        use_visual: bool = True,
        device: Optional[torch.device] = None,
    ):
        self.alpha = float(alpha)
        self.use_visual = bool(use_visual)
        self.dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.ensemble = ensemble.to(self.dev).eval() if ensemble is not None else None
        self.state_dim = 42 if self.use_visual else 10

    def r_rig(
        self,
        state_dict: Dict[str, float],
        action_vec: np.ndarray,
        next_state_dict: Optional[Dict[str, float]] = None,
        dt_hours: float = 6.0,
    ) -> float:
        cs = dict(state_dict)
        if "light_intensity" not in cs and len(action_vec) >= 5:
            cs["light_intensity"] = float(action_vec[4])
        ns = dict(next_state_dict) if next_state_dict is not None else dict(cs)
        bc = float(cs.get("biomass", cs.get("biomass_gL", 0.5)))
        bn = float(ns.get("biomass", ns.get("biomass_gL", 0.5)))
        r_base, _ = compute_state_reward(cs, action_vec, ns, biomass_curr=bc, biomass_next=bn, dt_hours=dt_hours)
        v_flag, _ = compute_step_violation_magnitude(ns)
        return float(r_base - 50.0 * v_flag)

    def _build_state_vec(self, state_dict: Dict[str, float], visual_vec: Optional[np.ndarray] = None) -> np.ndarray:
        s10 = np.array([
            float(state_dict.get("cod", 4000.0)),
            float(state_dict.get("bod", 2000.0)),
            float(state_dict.get("toc", state_dict.get("total_organic_carbon", 1200.0))),
            float(state_dict.get("tss", state_dict.get("total_suspended_solids", 1500.0))),
            float(state_dict.get("ph", 7.5)),
            float(state_dict.get("do", state_dict.get("dissolved_oxygen", 4.0))),
            float(state_dict.get("tds", state_dict.get("total_dissolved_solids", 6000.0))),
            float(state_dict.get("dissolved_ammonia", state_dict.get("nh3", 50.0))),
            float(state_dict.get("water_temp", state_dict.get("water_temperature", 30.0))),
            float(state_dict.get("biomass", state_dict.get("biomass_gL", 0.5))),
        ], dtype=np.float32)
        if not self.use_visual:
            return s10
        v32 = np.zeros(32, dtype=np.float32) if visual_vec is None else np.asarray(visual_vec, dtype=np.float32).reshape(-1)[:32]
        if len(v32) < 32:
            v32 = np.pad(v32, (0, 32 - len(v32)))
        return np.concatenate([s10, v32], axis=0)

    def r_pref(self, state_dict: Dict[str, float], action_vec: np.ndarray, visual_vec: Optional[np.ndarray] = None) -> Tuple[float, float]:
        if self.ensemble is None:
            return 0.0, 0.0
        sv = self._build_state_vec(state_dict, visual_vec)
        st = torch.tensor(sv, dtype=torch.float32, device=self.dev).unsqueeze(0)
        at = torch.tensor(np.asarray(action_vec, dtype=np.float32), device=self.dev).unsqueeze(0)
        with torch.no_grad():
            mu, std = self.ensemble(st, at)
        return float(mu.item()), float(std.item())

    def evaluate(
        self,
        state_dict: Dict[str, float],
        action_vec: np.ndarray,
        next_state_dict: Optional[Dict[str, float]] = None,
        visual_vec: Optional[np.ndarray] = None,
    ) -> Tuple[float, float, float]:
        r_r = self.r_rig(state_dict, action_vec, next_state_dict)
        r_p, _ = self.r_pref(state_dict, action_vec, visual_vec)
        return float(r_r), float(r_p), float(r_r + self.alpha * r_p)

    def to_device(self, device: torch.device) -> "MultimodalTriRewardEvaluator":
        self.dev = device
        if self.ensemble is not None:
            self.ensemble = self.ensemble.to(device).eval()
        return self


def run_block1_reward_model_study(
    photo_matcher: Optional[Any] = None,
    vision_encoder: Optional[Any] = None,
    device: Optional[torch.device] = None,
    fast_debug: bool = False,
) -> Dict[str, Any]:
    """
    Executes full Block 1:
      - Exp 1A: Sensor-Only (10d) vs Multimodal (42d) across L_s in {4, 8, 20, comb}
      - Exp 1B: Simulated Human Preference Label-Flip Noise in {0%, 5%, 10%, 15%, 20%}
      - Exp 1C: Preference Query Efficiency N_pref in {100, 250, 500, 1000, 1500}
    Returns trained primary ensembles (multimodal & sensor-only) + full tables.
    """
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_runs = 24 if fast_debug else 72
    base_pairs = 240 if fast_debug else 1200
    epochs = 6 if fast_debug else 24

    trajs = generate_multimodal_preference_trajectories(
        num_runs=n_runs, seed=42, photo_matcher=photo_matcher, vision_encoder=vision_encoder
    )

    # Exp 1A: Segment Length x Modality
    exp1a_rows = []
    best_mm_ensemble, best_sens_ensemble = None, None
    horizons = [4, 20, "comb"] if fast_debug else [4, 8, 20, "comb"]
    for L_s in horizons:
        pairs = build_multimodal_preference_pairs(trajs, num_pairs=base_pairs, segment_length=L_s, seed=42)
        for use_vis in [False, True]:
            ens, m = train_and_evaluate_reward_ensemble(
                pairs, use_visual=use_vis, epochs=epochs, seed=42, device=dev
            )
            exp1a_rows.append({
                "segment_length": str(L_s),
                "modality": "Multimodal (10d+32d Vis)" if use_vis else "Sensor-Only (10d)",
                **m,
            })
            if str(L_s) == "comb":
                if use_vis:
                    best_mm_ensemble = ens
                else:
                    best_sens_ensemble = ens

    # Shared clean validation split for Noise & Query Efficiency studies
    clean_val_pairs = build_multimodal_preference_pairs(
        trajs, num_pairs=120 if fast_debug else 300, segment_length="comb", label_noise_rate=0.0, seed=999
    )

    # Exp 1B: Label-Flip Noise Robustness
    exp1b_rows = []
    noise_levels = [0.0, 0.10, 0.20] if fast_debug else [0.0, 0.05, 0.10, 0.15, 0.20]
    for eta in noise_levels:
        noisy_train = build_multimodal_preference_pairs(
            trajs, num_pairs=base_pairs, segment_length="comb", label_noise_rate=eta, seed=100 + int(eta * 100)
        )
        for use_vis in [False, True]:
            _, m = train_and_evaluate_reward_ensemble(
                noisy_train, use_visual=use_vis, epochs=epochs, seed=42, device=dev, clean_val_pairs=clean_val_pairs
            )
            exp1b_rows.append({
                "label_noise_pct": round(eta * 100.0, 1),
                "modality": "Multimodal (10d+32d Vis)" if use_vis else "Sensor-Only (10d)",
                **m,
            })

    # Exp 1C: Query Efficiency Curve
    exp1c_rows = []
    query_sizes = [100, 250] if fast_debug else [100, 250, 500, 1000, 1500]
    for n_q in query_sizes:
        q_train = build_multimodal_preference_pairs(
            trajs, num_pairs=n_q, segment_length="comb", label_noise_rate=0.0, seed=200 + n_q
        )
        for use_vis in [False, True]:
            _, m = train_and_evaluate_reward_ensemble(
                q_train, use_visual=use_vis, epochs=epochs, seed=42, device=dev, clean_val_pairs=clean_val_pairs
            )
            exp1c_rows.append({
                "num_preference_pairs": n_q,
                "modality": "Multimodal (10d+32d Vis)" if use_vis else "Sensor-Only (10d)",
                **m,
            })

    return {
        "multimodal_ensemble": best_mm_ensemble,
        "sensor_ensemble": best_sens_ensemble,
        "exp1a_modality_horizon": exp1a_rows,
        "exp1b_noise_robustness": exp1b_rows,
        "exp1c_query_efficiency": exp1c_rows,
    }
