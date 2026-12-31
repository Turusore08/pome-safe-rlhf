#!/usr/bin/env python3
"""
Revision Suite Part 2: Unified Single-Source-of-Truth Evaluation for
E1 (Alkalinity Guard), E2 (5-Seed Mean +/- SD + 30-Batch Validation),
E4 (Composite Performance Score Weight Sensitivity + True Pareto Front),
E5 (5-Seed Component Ablations, 100-Batch Blackout, Mismatched NMPC, Holm Tests vs PI & PI-FF),
E6 (16-Batch Table, Held-Out K12/K14/K16 Policy Sanity Check & Open-Loop Simulator Fidelity),
and E7 (100% Unified Single-File Numbers Across All Tables and Figures).
"""

import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.stats import chi2, ks_2samp, spearmanr, wasserstein_distance, wilcoxon

CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CKPT_DIR = os.path.join(CODE_DIR, "checkpoints", "rev_5seed")
OPSI3_DIR = os.path.join(CODE_DIR, "checkpoints", "opsi3_postfix_baselines")
OUT_DIR = os.path.join(CODE_DIR, "evaluation", "rev_results")
os.makedirs(OUT_DIR, exist_ok=True)
sys.path.insert(0, CODE_DIR)

from config import (
    ACTION_BOUNDS,
    ACTION_COLUMNS,
    ACTION_UNIT_COSTS_IDR,
    BIOMASS_PRICE_PER_GRAM_IDR,
    OPERATIONAL_CONSTRAINTS,
    REACTOR_VOLUME_LITERS,
)
from evaluation.evaluate_generalist_100 import generate_100_initial_batches
from evaluation.run_opsi3_uniform_benchmark_and_mpc import (
    GainScheduledFeedforwardPI,
    MechanisticNMPCController,
)
from experiments.evaluator import ContinuousOnlyPolicy, apply_alkalinity_guard

SEEDS = [42, 102, 202, 303, 404]
ELECTRICITY_TARIFF_IDR_PER_KWH = 1444.70
NOMINAL_PUMP_WATTS = 25.0
PH_MIN = float(OPERATIONAL_CONSTRAINTS["ph"]["min"])
PH_MAX = float(OPERATIONAL_CONSTRAINTS["ph"]["max"])
ACT_LOW = np.array([ACTION_BOUNDS[c][0] for c in ACTION_COLUMNS], dtype=np.float32)
ACT_HIGH = np.array([ACTION_BOUNDS[c][1] for c in ACTION_COLUMNS], dtype=np.float32)


def composite_score(
    cod_rem: float,
    viol_rate_pct: float,
    total_cost: float,
    w_cod: float = 0.40,
    w_safe: float = 0.35,
    w_cost: float = 0.25,
) -> float:
    """Composite Performance Score (CPS) on [0, 100] with regulatory removal gate."""
    gate = float(np.clip(cod_rem / 50.0, 0.0, 1.0))
    cost_score = max(0.0, 100.0 - (total_cost / 200.0)) * gate
    safety_score = max(0.0, 100.0 - (viol_rate_pct * 3.0)) * gate
    return float((w_cod * cod_rem) + (w_safe * safety_score) + (w_cost * cost_score))


def build_val30_items() -> List[Tuple[int, int, Dict[str, float]]]:
    """30 strictly separate validation batches (never overlapping with the 100 test batches)."""
    rng = np.random.default_rng(999)
    items = []
    for i in range(30):
        st = {
            "cod": float(np.clip(rng.normal(4200.0, 750.0), 2500.0, 6500.0)),
            "ph": float(np.clip(rng.normal(7.2, 0.45), 6.2, 8.2)),
            "dissolved_oxygen": float(np.clip(rng.normal(1.2, 0.4), 0.3, 2.8)),
            "biomass": float(np.clip(rng.normal(0.25, 0.08), 0.08, 0.45)),
        }
        items.append((i + 1, 5000 + i + 1, st))
    return items


def build_test100_items() -> List[Tuple[int, int, Dict[str, float]]]:
    """Exact canonical 100 unseen test batches used uniformly across ALL tables & figures (E7)."""
    batches = generate_100_initial_batches()
    return [
        (
            int(b["batch_id"]),
            1000 + int(b["batch_id"]),
            {
                "cod": float(b["initial_cod"]),
                "ph": float(b["initial_ph"]),
                "dissolved_oxygen": float(b["initial_do"]),
                "biomass": float(b["initial_x"]),
            },
        )
        for b in batches
    ]


# ==============================================================================
# Mismatched Mechanistic NMPC (Comment #23: +20% kinetic mismatch, measured states only)
# ==============================================================================
class MismatchedMechanisticNMPCController:
    """
    Realistic plant-model-mismatch NMPC:
    1. Does NOT access unobservable internal reservoirs (cod_fast, cod_slow, dic_mol, z_net, detritus);
       reconstructs an approximate internal state solely from measured IoT sensors at each step.
    2. Applies +20% kinetic model mismatch (e.g., biased COD degradation, aeration kLa, nitrification)
       inside its planning simulator so its internal ODE disagrees with the true plant simulator.
    """

    def __init__(self, horizon: int = 4, n_samples: int = 24, n_iters: int = 2, elite_k: int = 6):
        self.horizon = horizon
        self.n_samples = n_samples
        self.n_iters = n_iters
        self.elite_k = elite_k
        self.prev_plan = None

    def reset(self):
        self.prev_plan = None

    def _step_mismatched_plan(self, plan_sim, st_init, bio_init, step_start: int, plan: np.ndarray) -> float:
        # Re-initialize internal reservoirs purely from measured sensors (no peeking at true plant internal!)
        plan_sim.rng.seed(0)
        st = dict(st_init)
        bio = float(bio_init)
        alk = plan_sim.reset_internal(st, bio)
        # Apply 20% structural mismatch to estimated internal fast-COD split and DIC buffer
        plan_sim._internal["cod_fast"] *= 1.20
        plan_sim._internal["cod_slow"] = max(0.0, float(st["cod"]) - plan_sim._internal["cod_fast"])
        plan_sim._internal["dic_mol"] *= 0.80

        total_j = 0.0
        for h in range(self.horizon):
            a = plan[h]
            # 20% biased actuator-to-process effectiveness in the imperfect internal planning model
            act_dict = {
                "aeration": float(np.clip(a[0] * 1.20, 0.0, 6.0)),
                "sodium_bicarbonate": float(a[1] * 0.80),
                "microalgae_inoculum": float(a[2]),
                "molasses": float(a[3]),
                "light_intensity": float(np.clip(a[4] * 1.20, 0.0, 5000.0)),
            }
            cod_prev = float(st["cod"])
            nh3_prev = float(st["dissolved_ammonia"])
            st, bio, alk = plan_sim._step_kinetics(st, act_dict, bio, alk, False, step_start + h + 1, dt_hours=6.0)

            h_states = getattr(plan_sim, "last_hourly_states", []) or [st]
            pen_safe = 0.0
            for hs in h_states:
                hp = float(hs["ph"])
                hdo = float(hs["dissolved_oxygen"])
                if hp > 8.95:
                    pen_safe += 1800.0 * ((hp - 8.95) + (hp - 8.95) ** 2 * 10.0)
                elif hp < 6.05:
                    pen_safe += 1800.0 * ((6.05 - hp) + (6.05 - hp) ** 2 * 10.0)
                elif hp > 8.75:
                    pen_safe += 25.0 * (hp - 8.75)
                elif hp < 6.35:
                    pen_safe += 25.0 * (6.35 - hp)
                if hdo < 0.35:
                    pen_safe += 1200.0 * (0.35 - hdo)

            step_cost = (
                float(a[0]) * ACTION_UNIT_COSTS_IDR["aeration"]
                + float(a[1]) * ACTION_UNIT_COSTS_IDR["sodium_bicarbonate"]
                + float(a[2]) * ACTION_UNIT_COSTS_IDR["microalgae_inoculum"]
                + float(a[3]) * ACTION_UNIT_COSTS_IDR["molasses"]
                + float(a[4]) * ACTION_UNIT_COSTS_IDR["light_intensity"]
            )
            cod_exc = max(0.0, float(st["cod"]) - 350.0)
            nh3_exc = max(0.0, float(st["dissolved_ammonia"]) - 50.0)
            cod_drop = max(0.0, cod_prev - float(st["cod"]))
            nh3_drop = max(0.0, nh3_prev - float(st["dissolved_ammonia"]))
            total_j += (
                pen_safe
                + 0.45 * step_cost
                + 0.14 * cod_exc
                + 1.60 * nh3_exc
                - 0.30 * cod_drop
                - 1.20 * nh3_drop
            )
        return float(total_j)

    def act(self, env, plan_sim, step_i: int, rng: np.random.Generator) -> np.ndarray:
        # Only measured observable sensors (approximate biomass from TSS as in real IoT rig)
        st0 = dict(env.current_state)
        bio0 = float(np.clip(float(st0.get("total_suspended_solids", 500.0)) * 0.00045, 0.08, 2.5))
        cod0 = float(st0["cod"])
        ph0 = float(st0["ph"])

        if self.prev_plan is not None:
            mean = np.vstack([self.prev_plan[1:], self.prev_plan[-1:]])
        else:
            aer0 = 4.2 if cod0 > 800 else (2.5 if cod0 > 350 else 1.5)
            led0 = 0.0 if (ph0 > 8.4 or cod0 < 600) else 1200.0
            bic0 = 1.2 if ph0 < 6.8 else 0.0
            mean = np.tile(np.array([aer0, bic0, 0.0, 0.0, led0], dtype=np.float32), (self.horizon, 1))

        std = np.tile(np.array([1.4, 0.9, 5.0, 1.5, 900.0], dtype=np.float32), (self.horizon, 1))
        best_plan = mean.copy()
        best_j = float("inf")

        anchors = [
            np.tile(np.array([4.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float32), (self.horizon, 1)),
            np.tile(np.array([2.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float32), (self.horizon, 1)),
            np.tile(np.array([1.2, 0.0, 0.0, 0.0, 0.0], dtype=np.float32), (self.horizon, 1)),
            np.tile(np.array([3.0, 1.5, 0.0, 0.0, 0.0], dtype=np.float32), (self.horizon, 1)),
            np.tile(np.array([4.8, 0.0, 0.0, 0.0, 1400.0], dtype=np.float32), (self.horizon, 1)),
            np.tile(np.array([1.5, 0.8, 0.0, 0.0, 0.0], dtype=np.float32), (self.horizon, 1)),
        ]

        for it in range(self.n_iters):
            cands = [mean.copy()]
            if it == 0:
                cands.extend(anchors)
            while len(cands) < self.n_samples:
                noise = rng.normal(0.0, 1.0, size=(self.horizon, 5)).astype(np.float32)
                c = np.clip(mean + noise * std, ACT_LOW, ACT_HIGH)
                c[:, 2] = np.where(c[:, 2] < 8.0, 0.0, c[:, 2])
                c[:, 3] = np.where(c[:, 3] < 2.0, 0.0, c[:, 3])
                c[:, 1] = np.where(c[:, 1] < 0.25, 0.0, c[:, 1])
                cands.append(c)

            scores = [self._step_mismatched_plan(plan_sim, st0, bio0, step_i, c) for c in cands]
            order = np.argsort(scores)
            if scores[order[0]] < best_j:
                best_j = scores[order[0]]
                best_plan = cands[order[0]].copy()
            elites = np.stack([cands[k] for k in order[: self.elite_k]], axis=0)
            mean = elites.mean(axis=0)
            std = np.maximum(elites.std(axis=0), np.array([0.35, 0.25, 1.0, 0.5, 200.0], dtype=np.float32))

        self.prev_plan = best_plan
        return np.clip(best_plan[0], ACT_LOW, ACT_HIGH).astype(np.float32)


# ==============================================================================
# Unified Rollout Worker (Supports All Controllers + Stress Regimes + Ledgers)
# ==============================================================================
def _load_controller(spec: Dict[str, Any]):
    from models.policy_sft import HurdlePolicy
    from models.critics import RewardCritic, FailureCriticEnsemble
    from safety.risk_aware_selection import RiskAwareSelector
    from paper_experiments.controllers_and_trainers import RuleBasedPIController

    kind = spec["kind"]
    if kind == "pi":
        return {"ctrl": RuleBasedPIController(), "state_dim": 224}
    if kind == "pi_ff":
        return {"ctrl": GainScheduledFeedforwardPI(), "state_dim": 224}
    if kind == "nmpc_perfect":
        return {"ctrl": MechanisticNMPCController(horizon=4, n_samples=24, n_iters=2, elite_k=6), "state_dim": 224}
    if kind == "nmpc_mismatch":
        from environment.bioprocess_dynamics import POMEBioprocessSimulator
        return {
            "ctrl": MismatchedMechanisticNMPCController(horizon=4, n_samples=24, n_iters=2, elite_k=6),
            "plan_sim": POMEBioprocessSimulator(seed=777, decision_horizon_hours=6.0),
            "state_dim": 224,
        }
    if kind == "rev_ckpt":
        ck = torch.load(spec["ckpt"], map_location="cpu", weights_only=False)
        sdim = int(ck.get("state_dim", 224))
        use_hurdle = bool(ck.get("use_hurdle", True))
        pol = HurdlePolicy(state_dim=sdim, action_dim=5) if use_hurdle else ContinuousOnlyPolicy(state_dim=sdim, action_dim=5)
        rc = RewardCritic(state_dim=sdim, action_dim=5)
        fe = FailureCriticEnsemble(state_dim=sdim, action_dim=5, ensemble_size=4)
        pol.load_state_dict(ck["policy"]); pol.eval()
        rc.load_state_dict(ck["reward_critic"]); rc.eval()
        fe.load_state_dict(ck["failure_ensemble"]); fe.eval()
        use_ras = bool(spec.get("override_ras", ck.get("use_ras", True)))
        lam = float(ck.get("eval_lambda", 1.5))
        ras = (
            RiskAwareSelector(rc, fe, num_candidates=16, safety_budget=0.15, default_lambda=lam, gate_threshold=0.50)
            if use_ras
            else None
        )
        guard_active = bool(spec.get("override_guard", ck.get("use_alkalinity_guard", False)))
        return {"pol": pol, "ras": ras, "state_dim": sdim, "guard": guard_active}

    if kind == "null_policy":
        # Guard-contribution control for E1: the safety guard is applied on top of a policy
        # that carries no learned content, so whatever compliance survives is attributable to
        # the guard alone rather than to the RL policy. mode="zero" commands nothing;
        # mode="random" samples uniformly from the actuator box under a fixed seed.
        mode = str(spec.get("mode", "zero"))
        seed = int(spec.get("seed", 0))

        class _NullPolicy:
            def __init__(self) -> None:
                self.rng = np.random.default_rng(seed)

            def eval(self) -> None:
                return None

            def sample(self, s_t, deterministic: bool = True):
                n = int(s_t.shape[0])
                if mode == "random":
                    a = self.rng.uniform(ACT_LOW, ACT_HIGH, size=(n, 5))
                else:
                    a = np.zeros((n, 5), dtype=np.float64)
                return torch.tensor(a, dtype=torch.float32), None

        return {"pol": _NullPolicy(), "ras": None, "state_dim": 224, "guard": bool(spec.get("override_guard", True))}

    if kind == "opsi3_ckpt":
        ck = torch.load(spec["ckpt"], map_location="cpu", weights_only=False)
        pol = HurdlePolicy(state_dim=224, action_dim=5)
        pol.load_state_dict(ck["policy"]); pol.eval()
        ras = None
        if ck.get("use_ras", False):
            rc = RewardCritic(state_dim=224, action_dim=5)
            fe_sd = ck["failure_ensemble"]
            m_ens = max(1, len({k.split(".")[1] for k in fe_sd if k.startswith("critics.")}))
            fe = FailureCriticEnsemble(state_dim=224, action_dim=5, ensemble_size=m_ens)
            rc.load_state_dict(ck["reward_critic"]); rc.eval()
            fe.load_state_dict(fe_sd); fe.eval()
            ras = RiskAwareSelector(rc, fe, num_candidates=16, safety_budget=0.10, default_lambda=float(ck.get("eval_lambda", 2.0)), gate_threshold=0.50)
        return {"pol": pol, "ras": ras, "state_dim": 224, "guard": False}

    if kind == "legacy_policy":
        pol = HurdlePolicy(state_dim=224, action_dim=5)
        ck = torch.load(spec["ckpt"], map_location="cpu", weights_only=False)
        sd = ck.get("policy_state_dict", ck.get("model_state_dict", ck.get("policy", ck))) if isinstance(ck, dict) else ck
        pol.load_state_dict(sd); pol.eval()
        ras = None
        if spec.get("rc_ckpt") and spec.get("fe_ckpt"):
            rc = RewardCritic(state_dim=224, action_dim=5)
            fe = FailureCriticEnsemble(state_dim=224, action_dim=5, ensemble_size=4)
            rc_d = torch.load(spec["rc_ckpt"], map_location="cpu", weights_only=False)
            fe_d = torch.load(spec["fe_ckpt"], map_location="cpu", weights_only=False)
            rc.load_state_dict(rc_d.get("q_state_dict", rc_d.get("model_state_dict", rc_d)) if isinstance(rc_d, dict) else rc_d); rc.eval()
            fe.load_state_dict(fe_d.get("failure_ensemble_state_dict", fe_d.get("model_state_dict", fe_d)) if isinstance(fe_d, dict) else fe_d); fe.eval()
            ras = RiskAwareSelector(rc, fe, num_candidates=16, safety_budget=0.15, default_lambda=1.5, gate_threshold=0.50)
        return {"pol": pol, "ras": ras, "state_dim": 224, "guard": False}

    raise ValueError(f"Unknown controller kind: {kind}")


def _eval_chunk(args):
    spec, items, regime = args
    torch.set_num_threads(1)
    sys.path.insert(0, CODE_DIR)
    from environment.pome_reactor_env import POMEReactorEnv
    from evaluation.metrics import compute_actuation_efficiency, compute_biochemical_efficacy, verify_permenlhk_compliance

    loaded = _load_controller(spec)
    kind = spec["kind"]
    sdim = loaded["state_dim"]
    guard_active = loaded.get("guard", False)

    blackout = regime.get("blackout", False)
    day3_shock = regime.get("day3_shock", False)
    act_scale = float(regime.get("act_scale", 1.0))
    use_pets = regime.get("use_pets", False)
    record_ledger_ids = set(regime.get("record_ledger_ids", []))

    pets_model = None
    if use_pets:
        import pickle
        pets_cache = os.path.join(OUT_DIR, "pets_leakfree_5ens.pkl")
        if os.path.exists(pets_cache):
            with open(pets_cache, "rb") as fp:
                pets_model = pickle.load(fp)

    out = []
    for batch_id, ep_seed, st in items:
        torch.manual_seed(ep_seed)
        np.random.seed(ep_seed)
        mpc_rng = np.random.default_rng(ep_seed + 333)
        if use_pets and pets_model is not None:
            from paper_experiments.pets_sim2sim_validator import PETSBioreactorEnv
            env = PETSBioreactorEnv(pets_model=pets_model, seed=ep_seed, max_steps=64, stochastic=True)
        else:
            env = POMEReactorEnv(seed=ep_seed, max_steps=64, decision_horizon_hours=6.0)
        obs, _ = env.reset(seed=ep_seed, options={"initial_state": st})
        if kind in ("pi", "pi_ff", "nmpc_perfect", "nmpc_mismatch"):
            loaded["ctrl"].reset()

        init_s = dict(env.current_state)
        init_bio = float(env.biomass)
        hist = [dict(init_s)]
        acts = []
        hourly_viols, total_hours = 0, 0
        h_ph_high, h_ph_low = 0, 0
        h_dark_high, h_dark_low = 0, 0
        ph_min_ep, ph_max_ep = float(init_s["ph"]), float(init_s["ph"])
        guard_interventions = 0
        step_ms_list = []
        ledger = []

        for step_i in range(64):
            if day3_shock and step_i == 12:  # Day 3 = 72 h
                env.current_state["cod"] = min(7500.0, float(env.current_state["cod"]) + 1500.0)
                env.current_state["bod"] = min(3500.0, float(env.current_state["bod"]) + 650.0)
                env.current_state["ph"] = float(np.clip(float(env.current_state["ph"]) + 0.9, 6.0, 8.9))
                env.current_state["dissolved_oxygen"] = max(0.8, float(env.current_state["dissolved_oxygen"]) * 0.5)
                if env.sim._internal is not None:
                    env.sim._internal["cod_fast"] += 1100.0
                    env.sim._internal["cod_slow"] += 400.0

            sd_curr = dict(env.current_state)
            sd_curr["biomass"] = float(env.biomass)

            t0 = time.perf_counter()
            if kind in ("pi", "pi_ff"):
                a_np = np.clip(loaded["ctrl"].act(sd_curr, step_i), ACT_LOW, ACT_HIGH).astype(np.float32)
            elif kind == "nmpc_perfect":
                a_np = loaded["ctrl"].act(env, step_i, mpc_rng)
            elif kind == "nmpc_mismatch":
                a_np = loaded["ctrl"].act(env, loaded["plan_sim"], step_i, mpc_rng)
            else:
                s_vec = obs[:sdim].copy()
                if blackout and sdim == 224:
                    s_vec[192:224] = 0.0
                s_t = torch.tensor(s_vec, dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    if loaded["ras"] is not None:
                        a_t, _ = loaded["ras"].select_action(s_t, loaded["pol"], deterministic=True)
                        a_raw = a_t.cpu().numpy()
                    else:
                        a_t = loaded["pol"].sample(s_t, deterministic=True)[0]
                        a_raw = a_t.squeeze(0).cpu().numpy()
                a_raw = np.clip(a_raw, ACT_LOW, ACT_HIGH).astype(np.float32)
                if guard_active:
                    a_np = apply_alkalinity_guard(a_raw, sd_curr)
                    if float(np.max(np.abs(a_np - a_raw))) > 1e-4:
                        guard_interventions += 1
                else:
                    a_np = a_raw
            step_ms_list.append((time.perf_counter() - t0) * 1000.0)

            # Apply physical actuator mismatch if active (cost still billed on commanded action)
            a_exec = a_np.copy()
            if abs(act_scale - 1.0) > 1e-4:
                a_exec[0] = float(np.clip(a_exec[0] * act_scale, 0.0, 6.0))
                a_exec[4] = float(np.clip(a_exec[4] * act_scale, 0.0, 5000.0))

            obs, _, term, trunc, info = env.step(a_exec)

            acts.append(a_np)
            hist.append(dict(env.current_state))

            sim_obj = getattr(env, "sim", None)
            h_states = (getattr(sim_obj, "last_hourly_states", []) if sim_obj is not None else []) or [env.current_state]
            hv = info.get("hourly_violations", [])
            hourly_viols += int(sum(1 for x in hv if x > 0.5)) if hv else int(info.get("violation", 0))
            total_hours += len(h_states)

            h_phs = [float(hs["ph"]) for hs in h_states]
            ph_min_ep = min(ph_min_ep, min(h_phs))
            ph_max_ep = max(ph_max_ep, max(h_phs))
            is_dark = float(a_np[4]) <= 100.0
            for hp in h_phs:
                if hp > PH_MAX:
                    h_ph_high += 1
                    if is_dark:
                        h_dark_high += 1
                elif hp < PH_MIN:
                    h_ph_low += 1
                    if is_dark:
                        h_dark_low += 1

            if batch_id in record_ledger_ids:
                ledger.append({
                    "step": step_i + 1,
                    "day": (step_i + 1) * 0.25,
                    "cod": float(env.current_state["cod"]),
                    "bod": float(env.current_state["bod"]),
                    "tss": float(env.current_state["total_suspended_solids"]),
                    "nh3": float(env.current_state["dissolved_ammonia"]),
                    "do": float(env.current_state["dissolved_oxygen"]),
                    "ph": float(env.current_state["ph"]),
                    "ph_h_min": float(min(h_phs)),
                    "ph_h_max": float(max(h_phs)),
                    "aer_h": float(a_np[0]),
                    "bic_g": float(a_np[1]),
                    "ino_ml": float(a_np[2]),
                    "mol_ml": float(a_np[3]),
                    "led_lux": float(a_np[4]),
                })

            if term or trunc:
                break

        acts_arr = np.asarray(acts, dtype=np.float32)
        eff = compute_biochemical_efficacy(init_s, dict(env.current_state))
        ae = compute_actuation_efficiency(acts_arr, dt_hours=6.0)
        cp = verify_permenlhk_compliance(hist, step_hours=6.0)

        vr = 100.0 * hourly_viols / max(1, total_hours)
        cod_r = float(eff["cod_removal_pct"])
        cost_idr = float(ae["total_cost_idr"])
        aer_h = float(np.sum(acts_arr[:, 0]))
        bic_g = float(np.sum(acts_arr[:, 1]))
        ino_ml = float(np.sum(acts_arr[:, 2]))
        mol_ml = float(np.sum(acts_arr[:, 3]))
        led_lux_sum = float(np.sum(acts_arr[:, 4]))
        led_idr = led_lux_sum * ACTION_UNIT_COSTS_IDR["light_intensity"]
        reag_idr = (
            bic_g * ACTION_UNIT_COSTS_IDR["sodium_bicarbonate"]
            + ino_ml * ACTION_UNIT_COSTS_IDR["microalgae_inoculum"]
            + mol_ml * ACTION_UNIT_COSTS_IDR["molasses"]
        )
        kwh_total = aer_h * (NOMINAL_PUMP_WATTS / 1000.0) + led_idr / ELECTRICITY_TARIFF_IDR_PER_KWH
        cod_removed_g = max(0.0, (float(init_s["cod"]) - float(env.current_state["cod"])) * REACTOR_VOLUME_LITERS / 1000.0)
        biomass_gain_g = max(0.0, (float(env.biomass) - init_bio) * REACTOR_VOLUME_LITERS)

        rec = {
            "batch_id": batch_id,
            "compliant": 1 if cp.get("compliance_check", False) else 0,
            "comp_day": float(cp.get("compliance_day", 16.0)),
            "cps": composite_score(cod_r, vr, cost_idr),
            "cod_rem_pct": cod_r,
            "cod_removed_g": cod_removed_g,
            "final_ph": float(env.current_state["ph"]),
            "ph_min_ep": ph_min_ep,
            "ph_max_ep": ph_max_ep,
            "cost_idr": cost_idr,
            "cost_per_m3_idr": cost_idr / (REACTOR_VOLUME_LITERS / 1000.0),
            "aer_h_total": aer_h,
            "bic_g_total": bic_g,
            "led_idr": led_idr,
            "reagent_idr": reag_idr,
            "kwh_total": kwh_total,
            "biomass_value_idr": biomass_gain_g * BIOMASS_PRICE_PER_GRAM_IDR,
            "hourly_vr_pct": vr,
            "ep_viol": 1 if hourly_viols > 0 else 0,
            "h_ph_high": h_ph_high,
            "h_ph_low": h_ph_low,
            "h_dark_high": h_dark_high,
            "h_dark_low": h_dark_low,
            "total_hours": total_hours,
            "ep_ph_high": 1 if h_ph_high > 0 else 0,
            "ep_ph_low": 1 if h_ph_low > 0 else 0,
            "guard_interventions": guard_interventions,
            "steps": len(acts),
            "step_ms": float(np.mean(step_ms_list)),
        }
        if ledger:
            rec["ledger"] = ledger
        out.append(rec)
    return out


def run_eval_parallel(spec: Dict[str, Any], items, regime=None, n_workers: int = 16) -> List[Dict[str, Any]]:
    regime = regime or {}
    chunks = [items[i::n_workers] for i in range(n_workers)]
    chunks = [c for c in chunks if c]
    with ProcessPoolExecutor(max_workers=len(chunks)) as ex:
        parts = list(ex.map(_eval_chunk, [(spec, c, regime) for c in chunks]))
    rows = [r for p in parts for r in p]
    rows.sort(key=lambda x: x["batch_id"])
    return rows


def summarize_single_run(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    th = max(1, sum(r["total_hours"] for r in rows))
    hh = sum(r["h_ph_high"] for r in rows)
    hl = sum(r["h_ph_low"] for r in rows)
    dh = sum(r["h_dark_high"] for r in rows)
    return {
        "compliance_pct": 100.0 * float(np.mean([r["compliant"] for r in rows])),
        "comp_day": float(np.mean([r["comp_day"] for r in rows])),
        "cod_rem_pct": float(np.mean([r["cod_rem_pct"] for r in rows])),
        "cost_idr": float(np.mean([r["cost_idr"] for r in rows])),
        "kwh": float(np.mean([r["kwh_total"] for r in rows])),
        "hvr_pct": float(np.mean([r["hourly_vr_pct"] for r in rows])),
        "epvr_pct": 100.0 * float(np.mean([r["ep_viol"] for r in rows])),
        "cps": float(np.mean([r["cps"] for r in rows])),
        "h_ph_high_pct": 100.0 * hh / th,
        "h_ph_low_pct": 100.0 * hl / th,
        "ep_ph_high_pct": 100.0 * float(np.mean([r["ep_ph_high"] for r in rows])),
        "ep_ph_low_pct": 100.0 * float(np.mean([r["ep_ph_low"] for r in rows])),
        "dark_share_high_pct": 100.0 * dh / max(1, hh),
        "ph_min": float(min(r["ph_min_ep"] for r in rows)),
        "ph_max": float(max(r["ph_max_ep"] for r in rows)),
        "final_ph": float(np.mean([r["final_ph"] for r in rows])),
        "guard_rate_pct": 100.0 * sum(r["guard_interventions"] for r in rows) / max(1, sum(r["steps"] for r in rows)),
        "latency_ms": float(np.mean([r["step_ms"] for r in rows])),
    }


def summarize_multiseed(per_seed_rows: Dict[int, List[Dict[str, Any]]]) -> Dict[str, Any]:
    seed_summaries = {s: summarize_single_run(rows) for s, rows in per_seed_rows.items()}
    metrics = list(next(iter(seed_summaries.values())).keys())
    out = {"n_seeds": len(per_seed_rows), "per_seed": seed_summaries}
    for m in metrics:
        vals = [seed_summaries[s][m] for s in sorted(seed_summaries.keys())]
        out[f"{m}_mean"] = round(float(np.mean(vals)), 3)
        out[f"{m}_sd"] = round(float(np.std(vals, ddof=1 if len(vals) > 1 else 0)), 3)
    all_rows = [r for rows in per_seed_rows.values() for r in rows]
    out["ph_min_all"] = round(float(min(r["ph_min_ep"] for r in all_rows)), 2)
    out["ph_max_all"] = round(float(max(r["ph_max_ep"] for r in all_rows)), 2)
    return out


# ==============================================================================
# Statistical Testing Helpers (Bootstrap Mean & Median CI + Holm-Bonferroni)
# ==============================================================================
def bootstrap_ci(diff: np.ndarray, stat_fn, n_boot: int = 10000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    samples = stat_fn(diff[idx], axis=1)
    return float(stat_fn(diff)), float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def holm_bonferroni(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


def paired_comparison(rl_per_seed: Dict[int, List[Dict[str, Any]]], ref_rows: List[Dict[str, Any]], label_ref: str) -> Dict[str, Any]:
    """
    Pairs the 5-seed mean RL response on each batch b in 1..100 against the deterministic
    reference controller (PI or PI-FF) on the exact same batch b, plus reports Holm-adjusted p-values
    and BOTH mean and median 95% bootstrap CIs (Comment #24 & #34).
    """
    seeds = sorted(rl_per_seed.keys())
    n = len(ref_rows)
    vol_m3 = REACTOR_VOLUME_LITERS / 1000.0

    def extract_batch_arrays(rows):
        cost = np.array([r["cost_idr"] for r in rows], dtype=float)
        vol_cost = cost / vol_m3 / 1e6  # million IDR/m3
        kwh = np.array([r["kwh_total"] for r in rows], dtype=float)
        net_cost = np.array([r["cost_idr"] - r["biomass_value_idr"] for r in rows], dtype=float)
        cps = np.array([r["cps"] for r in rows], dtype=float)
        cod = np.array([r["cod_rem_pct"] for r in rows], dtype=float)
        comp = np.array([r["compliant"] * 100.0 for r in rows], dtype=float)
        epv = np.array([r["ep_viol"] * 100.0 for r in rows], dtype=float)
        hvr = np.array([r["hourly_vr_pct"] for r in rows], dtype=float)
        day = np.array([r["comp_day"] for r in rows], dtype=float)
        cod_g = np.array([max(0.5, r["cod_removed_g"]) for r in rows], dtype=float)
        spec_cost = cost / (cod_g / 1000.0) / 1000.0  # kIDR / kg COD
        spec_kwh = kwh / (cod_g / 1000.0)             # kWh / kg COD
        return {
            "cost_idr": cost,
            "vol_cost_midr_m3": vol_cost,
            "spec_cost_kidr_kg": spec_cost,
            "kwh": kwh,
            "spec_kwh_kg": spec_kwh,
            "net_cost_idr": net_cost,
            "cps": cps,
            "cod_rem_pct": cod,
            "compliance_pct": comp,
            "ep_viol_pct": epv,
            "hourly_vr_pct": hvr,
            "comp_day": day,
        }

    ref_arr = extract_batch_arrays(ref_rows)
    rl_arr_seeds = [extract_batch_arrays(rl_per_seed[s]) for s in seeds]
    rl_arr = {k: np.mean(np.stack([a[k] for a in rl_arr_seeds], axis=0), axis=0) for k in ref_arr}

    metrics_meta = [
        ("cost_idr", "Operating cost (IDR / 2.5 L batch)"),
        ("vol_cost_midr_m3", "Volume-normalized cost (million IDR / m3)"),
        ("spec_cost_kidr_kg", "Specific COD cost (kIDR / kg COD)"),
        ("kwh", "Electricity (kWh / batch)"),
        ("spec_kwh_kg", "Specific energy (kWh / kg COD)"),
        ("net_cost_idr", "Net cost w/ biomass (IDR / batch)"),
        ("cps", "Composite performance score (0-100)"),
        ("cod_rem_pct", "COD removal (%)"),
        ("compliance_pct", "Full PerMenLHK compliance (%)"),
        ("ep_viol_pct", "Episode violation rate (%)"),
        ("hourly_vr_pct", "Hourly violation rate (%)"),
        ("comp_day", "Compliance day (days)"),
    ]

    table = []
    raw_p = []
    for key, lbl in metrics_meta:
        a = rl_arr[key]
        b = ref_arr[key]
        diff = a - b
        dm, m_lo, m_hi = bootstrap_ci(diff, np.mean)
        dmed, med_lo, med_hi = bootstrap_ci(diff, np.median)
        try:
            if np.allclose(diff, 0.0):
                p = 1.0
            else:
                _, p = wilcoxon(a, b, zero_method="wilcox")
                p = float(p)
        except Exception:
            p = 1.0
        raw_p.append(p)
        table.append({
            "key": key,
            "metric": lbl,
            "rl_mean": round(float(a.mean()), 3),
            "rl_sd_batch": round(float(a.std()), 3),
            "rl_sd_seed": round(float(np.std([s_a[key].mean() for s_a in rl_arr_seeds], ddof=1)), 3),
            "rl_median": round(float(np.median(a)), 3),
            "ref_mean": round(float(b.mean()), 3),
            "ref_sd": round(float(b.std()), 3),
            "ref_median": round(float(np.median(b)), 3),
            "diff_mean": round(dm, 3),
            "ci95_mean": [round(m_lo, 3), round(m_hi, 3)],
            "diff_median": round(dmed, 3),
            "ci95_median": [round(med_lo, 3), round(med_hi, 3)],
            "p_raw": p,
        })

    p_holm = holm_bonferroni(raw_p)
    for row, ph in zip(table, p_holm):
        row["p_holm"] = ph
        row["sig_holm_005"] = bool(ph < 0.05)

    # 8-scenario volume-normalized cost sensitivity (using 5-seed per-batch mean RL vs ref)
    sens_scenarios = [
        ("Nominal (25 W pump, 100% tariff)", 25.0, 1.0, 1.0, False),
        ("Low-power pump (15 W)", 15.0, 1.0, 1.0, False),
        ("High-power pump (40 W)", 40.0, 1.0, 1.0, False),
        ("Electricity tariff -20%", 25.0, 0.8, 1.0, False),
        ("Electricity tariff +20%", 25.0, 1.2, 1.0, False),
        ("Reagent prices +30%", 25.0, 1.0, 1.3, False),
        ("Reagent prices -30%", 25.0, 1.0, 0.7, False),
        ("Net of biomass credit (IDR 35/g)", 25.0, 1.0, 1.0, True),
    ]

    def sc_cost(r, pw, tm, rm, sub_b):
        c = r["aer_h_total"] * (pw / 1000.0) * ELECTRICITY_TARIFF_IDR_PER_KWH * tm + r["led_idr"] * tm + r["reagent_idr"] * rm
        return c - r["biomass_value_idr"] if sub_b else c

    sens_out = []
    sens_p = []
    for s_name, pw, tm, rm, sub_b in sens_scenarios:
        c_rl = np.mean(
            np.stack([np.array([sc_cost(r, pw, tm, rm, sub_b) for r in rl_per_seed[s]]) for s in seeds], axis=0),
            axis=0,
        )
        c_ref = np.array([sc_cost(r, pw, tm, rm, sub_b) for r in ref_rows])
        diff = c_rl - c_ref
        dm, lo, hi = bootstrap_ci(diff, np.mean)
        _, p = wilcoxon(c_rl, c_ref)
        sens_p.append(float(p))
        sens_out.append({
            "scenario": s_name,
            "rl_cost_idr": round(float(c_rl.mean()), 1),
            "ref_cost_idr": round(float(c_ref.mean()), 1),
            "diff_idr": round(dm, 1),
            "diff_pct": round(100.0 * dm / max(1e-6, float(c_ref.mean())), 2),
            "ci95_idr": [round(lo, 1), round(hi, 1)],
            "p_raw": float(p),
        })
    for row, ph in zip(sens_out, holm_bonferroni(sens_p)):
        row["p_holm"] = ph
        row["sig_holm_005"] = bool(ph < 0.05)

    return {"reference": label_ref, "paired_metrics": table, "sensitivity": sens_out}


# ==============================================================================
# E6: 16-Batch Inventory + Held-Out Real Batch Policy Sanity Check & Simulator Trajectories
# ==============================================================================
def run_e6_real_batch_audit(guard_ckpts: Dict[int, str]) -> Dict[str, Any]:
    from data.offline_dataset import assemble_offline_corpus
    from environment.bioprocess_dynamics import POMEBioprocessSimulator

    ds = assemble_offline_corpus(save_path=os.path.join(CODE_DIR, "data", "d_hist.pt"), force_rebuild=False)
    cids = ds.cultivation_ids.numpy()
    st_all = ds.states.numpy()
    act_all = ds.actions.numpy()
    lmask = ds.lab_masks.numpy()

    # 1. Full 16-batch provenance table (Comment #14)
    batch_table = []
    for cid in sorted(set(cids.tolist())):
        m = cids == cid
        s_m = st_all[m]
        a_m = act_all[m]
        role = (
            "Excluded (truncated/corrupted)" if cid in (3, 15)
            else ("Held-out real test (E6)" if cid in (12, 14, 16) else "Training & calibration")
        )
        batch_table.append({
            "batch": f"K{cid:02d}",
            "cid": int(cid),
            "duration_days": round(float(m.sum()) / 24.0, 1),
            "transitions": int(m.sum()),
            "lab_samples": int(lmask[m].sum()),
            "init_cod_mgL": round(float(s_m[0, 0]), 1),
            "final_cod_mgL": round(float(s_m[-1, 0]), 1),
            "init_ph": round(float(s_m[0, 60]), 2),
            "min_ph": round(float(s_m[:, 60].min()), 2),
            "max_ph": round(float(s_m[:, 60].max()), 2),
            "role": role,
        })

    # Empirical lab action bounds across all 11 training batches
    train_mask = np.isin(cids, [1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 13])
    lab_act_min = act_all[train_mask].min(axis=0)
    lab_act_max = act_all[train_mask].max(axis=0)

    # 2. Policy sanity check on strictly held-out real batches K12, K14, K16 (Comment #28)
    loaded_models = {s: _load_controller({"kind": "rev_ckpt", "ckpt": p}) for s, p in guard_ckpts.items()}
    sanity_by_batch = {}
    all_diffs = []
    all_in_range = []
    low_ph_bic_recs = []
    high_ph_led_recs = []

    for cid in [12, 14, 16]:
        m = cids == cid
        # Sample every 6 hours to match 6-hour decision cadence
        idx_6h = np.where(m)[0][::6]
        s_real = st_all[idx_6h]
        a_op = act_all[idx_6h]

        seed_recs = []
        for s_id, lm in loaded_models.items():
            recs = []
            for k in range(len(s_real)):
                sv = s_real[k, :224]
                st_t = torch.tensor(sv, dtype=torch.float32).unsqueeze(0)
                sd_k = {
                    "cod": float(sv[0]),
                    "ph": float(sv[60]),
                    "dissolved_oxygen": float(sv[72]),
                    "dissolved_ammonia": float(sv[96]),
                }
                with torch.no_grad():
                    a_t, _ = lm["ras"].select_action(st_t, lm["pol"], deterministic=True)
                    a_raw = np.clip(a_t.cpu().numpy(), ACT_LOW, ACT_HIGH).astype(np.float32)
                a_rec = apply_alkalinity_guard(a_raw, sd_k)
                recs.append(a_rec)
            seed_recs.append(np.stack(recs, axis=0))

        # Mean policy recommendation across 5 seeds at each 6-hour recorded state
        a_pol = np.mean(np.stack(seed_recs, axis=0), axis=0)
        diff = a_pol - a_op
        all_diffs.append(diff)

        # In-range check against empirical lab action envelope [lab_act_min, lab_act_max]
        in_rng = np.all((a_pol >= lab_act_min - 1e-4) & (a_pol <= lab_act_max + 1e-4), axis=1)
        all_in_range.append(in_rng)

        # Energy comparison (kWh over the recorded 6h steps)
        op_kwh = float(np.sum(a_op[:, 0]) * (NOMINAL_PUMP_WATTS / 1000.0) + np.sum(a_op[:, 4]) * ACTION_UNIT_COSTS_IDR["light_intensity"] / ELECTRICITY_TARIFF_IDR_PER_KWH)
        pol_kwh = float(np.sum(a_pol[:, 0]) * (NOMINAL_PUMP_WATTS / 1000.0) + np.sum(a_pol[:, 4]) * ACTION_UNIT_COSTS_IDR["light_intensity"] / ELECTRICITY_TARIFF_IDR_PER_KWH)

        # Check low-pH response (synthetic low-pH probe around pH <= 6.5 using real K12/14/16 state context)
        # AND actual lowest-pH states in K12/K14/K16
        ph_real = s_real[:, 60]
        high_ph_mask = ph_real >= 8.8
        if np.any(high_ph_mask):
            high_ph_led_recs.extend(a_pol[high_ph_mask, 4].tolist())

        # Also check real low-pH states (pH < 7.0 if present, or lowest decile + perturbed pH=6.2 probe on real K12/14/16 states)
        low_ph_actual_count = int(np.sum(ph_real < 7.0))
        low_ph_probe_bic = []
        for k in range(0, len(s_real), max(1, len(s_real) // 10)):
            sv_p = s_real[k, :224].copy()
            sv_p[60:72] = 6.2  # Probe real state when pH approaches 6.0
            sd_p = {"cod": float(sv_p[0]), "ph": 6.2, "dissolved_oxygen": float(sv_p[72]), "dissolved_ammonia": float(sv_p[96])}
            with torch.no_grad():
                a_t, _ = loaded_models[42]["ras"].select_action(torch.tensor(sv_p, dtype=torch.float32).unsqueeze(0), loaded_models[42]["pol"], deterministic=True)
                a_r = apply_alkalinity_guard(np.clip(a_t.cpu().numpy(), ACT_LOW, ACT_HIGH), sd_p)
            low_ph_probe_bic.append(float(a_r[1]))
        low_ph_bic_recs.extend(low_ph_probe_bic)

        sanity_by_batch[f"K{cid:02d}"] = {
            "n_steps_6h": int(len(s_real)),
            "op_aer_mean_h": round(float(a_op[:, 0].mean()), 2),
            "pol_aer_mean_h": round(float(a_pol[:, 0].mean()), 2),
            "diff_aer_h": round(float(diff[:, 0].mean()), 2),
            "op_led_mean_lux": round(float(a_op[:, 4].mean()), 1),
            "pol_led_mean_lux": round(float(a_pol[:, 4].mean()), 1),
            "diff_led_lux": round(float(diff[:, 4].mean()), 1),
            "op_bic_total_g": round(float(a_op[:, 1].sum()), 2),
            "pol_bic_total_g": round(float(a_pol[:, 1].sum()), 2),
            "op_kwh_total": round(op_kwh, 2),
            "pol_kwh_total": round(pol_kwh, 2),
            "energy_diff_pct": round(100.0 * (pol_kwh - op_kwh) / max(1e-6, op_kwh), 1),
            "pct_within_lab_range": round(100.0 * float(in_rng.mean()), 1),
            "actual_ph_min": round(float(ph_real.min()), 2),
            "actual_ph_max": round(float(ph_real.max()), 2),
            "actual_steps_ph_below_7": low_ph_actual_count,
            "probe_ph62_bic_mean_g": round(float(np.mean(low_ph_probe_bic)), 2),
            "probe_ph62_bic_trigger_pct": round(100.0 * float(np.mean(np.array(low_ph_probe_bic) > 0.1)), 1),
        }

    # 3. Open-loop ODE simulator replay on held-out K12, K14, K16 using actual recorded actions (for Fig 2a & absolute fidelity table!)
    sim_vs_real = {}
    for cid in [12, 14, 16]:
        m = cids == cid
        idx_6h = np.where(m)[0][::6]
        s_real = st_all[idx_6h]
        a_op = act_all[idx_6h]

        sim = POMEBioprocessSimulator(seed=42, decision_horizon_hours=6.0)
        st_sim = {
            "cod": float(s_real[0, 0]),
            "bod": float(s_real[0, 12]),
            "total_organic_carbon": float(s_real[0, 24]),
            "total_suspended_solids": float(s_real[0, 36]),
            "turbidity": float(s_real[0, 48]),
            "ph": float(s_real[0, 60]),
            "dissolved_oxygen": float(s_real[0, 72]),
            "total_dissolved_solids": float(s_real[0, 84]),
            "dissolved_ammonia": float(s_real[0, 96]),
            "water_temperature": float(s_real[0, 108]),
            "air_ammonia": float(s_real[0, 120]),
            "air_oxygen": float(s_real[0, 132]),
            "ambient_temperature": float(s_real[0, 144]),
            "relative_humidity": float(s_real[0, 156]),
            "light_intensity": float(s_real[0, 168]),
            "atmospheric_pressure": float(max(980.0, s_real[0, 180])),
        }
        bio = float(np.clip(st_sim["total_suspended_solids"] * 0.00045, 0.12, 0.8))
        alk = sim.reset_internal(st_sim, bio)

        days = [0.0]
        real_cod, sim_cod = [float(s_real[0, 0])], [float(st_sim["cod"])]
        real_ph, sim_ph = [float(s_real[0, 60])], [float(st_sim["ph"])]
        real_do, sim_do = [float(s_real[0, 72])], [float(st_sim["dissolved_oxygen"])]
        real_nh3, sim_nh3 = [float(s_real[0, 96])], [float(st_sim["dissolved_ammonia"])]

        for k in range(len(s_real) - 1):
            act_d = {
                "aeration": float(np.clip(a_op[k, 0], 0.0, 6.0)),
                "sodium_bicarbonate": float(max(0.0, a_op[k, 1])),
                "microalgae_inoculum": float(max(0.0, a_op[k, 2])),
                "molasses": float(max(0.0, a_op[k, 3])),
                "light_intensity": float(max(0.0, a_op[k, 4])),
            }
            st_sim, bio, alk = sim._step_kinetics(st_sim, act_d, bio, alk, False, k + 1, dt_hours=6.0)
            days.append((k + 1) * 0.25)
            real_cod.append(float(s_real[k + 1, 0])); sim_cod.append(float(st_sim["cod"]))
            real_ph.append(float(s_real[k + 1, 60])); sim_ph.append(float(st_sim["ph"]))
            real_do.append(float(s_real[k + 1, 72])); sim_do.append(float(st_sim["dissolved_oxygen"]))
            real_nh3.append(float(s_real[k + 1, 96])); sim_nh3.append(float(st_sim["dissolved_ammonia"]))

        def _r2(yt, yp):
            yt, yp = np.asarray(yt), np.asarray(yp)
            ss_res = float(np.sum((yt - yp) ** 2))
            ss_tot = float(np.sum((yt - yt.mean()) ** 2)) + 1e-8
            return round(1.0 - ss_res / ss_tot, 3)

        sim_vs_real[f"K{cid:02d}"] = {
            "days": days,
            "real_cod": real_cod, "sim_cod": sim_cod,
            "real_ph": real_ph, "sim_ph": sim_ph,
            "real_do": real_do, "sim_do": sim_do,
            "real_nh3": real_nh3, "sim_nh3": sim_nh3,
            "metrics": {
                "cod_w1": round(float(wasserstein_distance(real_cod, sim_cod)), 1),
                "cod_ks": round(float(ks_2samp(real_cod, sim_cod).statistic), 3),
                "cod_r2": _r2(real_cod, sim_cod),
                "ph_w1": round(float(wasserstein_distance(real_ph, sim_ph)), 3),
                "ph_ks": round(float(ks_2samp(real_ph, sim_ph).statistic), 3),
                "do_w1": round(float(wasserstein_distance(real_do, sim_do)), 2),
                "do_ks": round(float(ks_2samp(real_do, sim_do).statistic), 3),
            },
        }

    all_diffs_cat = np.vstack(all_diffs)
    all_in_cat = np.concatenate(all_in_range)
    return {
        "batch_table_16": batch_table,
        "sanity_check_heldout": sanity_by_batch,
        "sanity_pooled": {
            "mean_diff_aer_h": round(float(all_diffs_cat[:, 0].mean()), 2),
            "mean_diff_led_lux": round(float(all_diffs_cat[:, 4].mean()), 1),
            "pct_within_lab_range": round(100.0 * float(all_in_cat.mean()), 1),
            "high_ph_led_zero_pct": round(100.0 * float(np.mean(np.array(high_ph_led_recs) <= 100.0)), 1) if high_ph_led_recs else 100.0,
            "probe_ph62_bic_trigger_pct": round(100.0 * float(np.mean(np.array(low_ph_bic_recs) > 0.1)), 1),
            "probe_ph62_bic_mean_g": round(float(np.mean(low_ph_bic_recs)), 2),
        },
        "open_loop_heldout_trajectories": sim_vs_real,
    }


def main():
    t0 = time.time()
    items_100 = build_test100_items()
    items_val30 = build_val30_items()
    print(f"[RevEval] Canonical test set: {len(items_100)} batches | Separate validation set: {len(items_val30)} batches", flush=True)

    # 1. Evaluate Classical & Model-Based Controllers on BOTH val30 and test100
    base_specs = {
        "Mechanistic NMPC (perfect model)": {"kind": "nmpc_perfect"},
        "Mechanistic NMPC (20% mismatch, measured)": {"kind": "nmpc_mismatch"},
        "Gain-Scheduled PI-FF": {"kind": "pi_ff"},
        "Rule-Based PI": {"kind": "pi"},
    }
    base_test100 = {}
    base_val30 = {}
    for name, spec in base_specs.items():
        cache_f = os.path.join(OUT_DIR, f"cache_test100_{name.replace(' ', '_').replace('/', '_').replace('(', '').replace(')', '').replace('%', 'pct').replace(',', '')}.json")
        if os.path.exists(cache_f):
            base_test100[name] = json.load(open(cache_f))
        else:
            t1 = time.time()
            # Record Batch #7 ledger for PI and PI-FF
            reg = {"record_ledger_ids": [7]} if name in ("Rule-Based PI", "Gain-Scheduled PI-FF") else {}
            base_test100[name] = run_eval_parallel(spec, items_100, regime=reg, n_workers=16)
            json.dump(base_test100[name], open(cache_f, "w"))
            print(f"  [Base 100] {name:42s} done in {time.time()-t1:.1f}s | {summarize_single_run(base_test100[name])['compliance_pct']:.1f}% comp, CPS={summarize_single_run(base_test100[name])['cps']:.2f}, cost=Rp{summarize_single_run(base_test100[name])['cost_idr']:.0f}", flush=True)
        if name in ("Rule-Based PI", "Gain-Scheduled PI-FF"):
            base_val30[name] = run_eval_parallel(spec, items_val30, n_workers=15)

    # 2. Evaluate Existing Post-Fix Model-Free RL Baselines on exact items_100 (excluding V5 per Comment #13)
    ck_root = os.path.join(CODE_DIR, "checkpoints")
    rl_baselines = {
        "Lagrangian-SAC (M=1, SFT)": {"kind": "opsi3_ckpt", "ckpt": os.path.join(OPSI3_DIR, "lagrangian_sac_s42.pt")},
        "DPPO (offline preference)": {"kind": "legacy_policy", "ckpt": os.path.join(ck_root, "dppo_policy.pt")},
        "HCR / SFT": {"kind": "legacy_policy", "ckpt": os.path.join(ck_root, "sft_policy.pt")},
        "CQL (offline only)": {"kind": "opsi3_ckpt", "ckpt": os.path.join(OPSI3_DIR, "cql_s42.pt")},
        "Safe RL (no preference)": {"kind": "legacy_policy", "ckpt": os.path.join(ck_root, "safe_rlhf_nopref_policy.pt"), "rc_ckpt": os.path.join(ck_root, "safe_rlhf_nopref_reward_critic.pt"), "fe_ckpt": os.path.join(ck_root, "safe_rlhf_nopref_failure_ensemble.pt")},
        "Standard SAC (unconstrained)": {"kind": "legacy_policy", "ckpt": os.path.join(ck_root, "sac_policy.pt")},
        "IQL (offline only)": {"kind": "opsi3_ckpt", "ckpt": os.path.join(OPSI3_DIR, "iql_s42.pt")},
        "PPO-Lagrangian": {"kind": "opsi3_ckpt", "ckpt": os.path.join(OPSI3_DIR, "ppo_lagrangian_s42.pt")},
        "PPO (unconstrained)": {"kind": "opsi3_ckpt", "ckpt": os.path.join(OPSI3_DIR, "ppo_s42.pt")},
        "SAC-Lagrangian (M=4, no pref.)": {"kind": "opsi3_ckpt", "ckpt": os.path.join(OPSI3_DIR, "sac_lag_m4_s42.pt")},
        "TD3 / DDPG (unconstrained)": {"kind": "opsi3_ckpt", "ckpt": os.path.join(OPSI3_DIR, "td3_ddpg_s42.pt")},
    }
    rl_base_100 = {}
    for name, spec in rl_baselines.items():
        cache_f = os.path.join(OUT_DIR, f"cache_rlbase_{name.replace(' ', '_').replace('/', '_').replace('(', '').replace(')', '').replace(',', '').replace('=', '')}.json")
        if os.path.exists(cache_f):
            rl_base_100[name] = json.load(open(cache_f))
        else:
            rl_base_100[name] = run_eval_parallel(spec, items_100, n_workers=16)
            json.dump(rl_base_100[name], open(cache_f, "w"))
        s = summarize_single_run(rl_base_100[name])
        print(f"  [RLBase]   {name:42s} | comp={s['compliance_pct']:5.1f}% | cost=Rp{s['cost_idr']:6.0f} | CPS={s['cps']:5.2f}", flush=True)

    # 3. Evaluate ALL 5-Seed Proposed & Ablation Variants (E1, E2, E5)
    rev_variants = [
        ("Safe RLHF + Alkalinity Guard (train & eval)", "safe_rlhf_guard", {}),
        ("Safe RLHF + Alkalinity Guard (eval-only)", "safe_rlhf_noguard", {"override_guard": True}),
        ("Safe RLHF (no alkalinity guard)", "safe_rlhf_noguard", {"override_guard": False}),
        ("Ablation: w/o hurdle policy", "abl_no_hurdle", {}),
        ("Ablation: w/o PID-Lagrangian", "abl_no_pid", {}),
        ("Ablation: w/o over-aeration penalty", "abl_no_overaer", {}),
        ("Ablation: w/o risk-aware selection", "abl_no_ras", {}),
        ("Ablation: sensor-only (no camera)", "abl_no_camera", {}),
        ("Ablation: w/o visual dropout", "abl_no_dropout", {}),
        ("Ablation: tight pH margin", "abl_tight_ph", {}),
        ("Ablation: actuator randomization", "abl_act_dr", {}),
    ]

    rev_100_raw: Dict[str, Dict[int, List[Dict[str, Any]]]] = {}
    rev_100_sum: Dict[str, Dict[str, Any]] = {}
    val30_proposed: Dict[int, List[Dict[str, Any]]] = {}

    for label, vkey, overrides in rev_variants:
        per_seed = {}
        for sd in SEEDS:
            ckpt = os.path.join(CKPT_DIR, f"{vkey}_s{sd}.pt")
            spec = {"kind": "rev_ckpt", "ckpt": ckpt, **overrides}
            reg = {"record_ledger_ids": [7]} if (vkey in ("safe_rlhf_guard", "safe_rlhf_noguard") and not overrides) else {}
            per_seed[sd] = run_eval_parallel(spec, items_100, regime=reg, n_workers=16)
            if vkey == "safe_rlhf_guard":
                val30_proposed[sd] = run_eval_parallel(spec, items_val30, n_workers=15)
        rev_100_raw[label] = per_seed
        rev_100_sum[label] = summarize_multiseed(per_seed)
        sm = rev_100_sum[label]
        print(
            f"  [5-Seed]   {label:42s} | comp={sm['compliance_pct_mean']:5.1f}±{sm['compliance_pct_sd']:4.1f}% | "
            f"cost=Rp{sm['cost_idr_mean']:5.0f}±{sm['cost_idr_sd']:4.0f} | kWh={sm['kwh_mean']:.2f} | "
            f"hVR={sm['hvr_pct_mean']:4.2f}% EpVR={sm['epvr_pct_mean']:4.1f}% | CPS={sm['cps_mean']:5.2f}±{sm['cps_sd']:4.2f}",
            flush=True,
        )

    # Identify best validation seed on separate 30-batch validation set (unbiased selection!)
    val30_summary = summarize_multiseed(val30_proposed)
    best_val_seed = max(SEEDS, key=lambda s: val30_summary["per_seed"][s]["cps"])
    print(f"\n[Val30] Best validation seed selected purely on 30-batch val set: seed={best_val_seed} (Val30 CPS={val30_summary['per_seed'][best_val_seed]['cps']:.2f}, Comp={val30_summary['per_seed'][best_val_seed]['compliance_pct']:.1f}%)", flush=True)

    # Record a failed batch ledger (for Supplementary Material, Comment #39) from safe_rlhf_noguard and safe_rlhf_guard
    noguard_s = rev_100_raw["Safe RLHF (no alkalinity guard)"][best_val_seed]
    failed_candidates = [r for r in noguard_s if r["ep_ph_low"] == 1]
    failed_batch_id = failed_candidates[0]["batch_id"] if failed_candidates else 1
    failed_item = [x for x in items_100 if x[0] == failed_batch_id]
    failed_ledgers = {
        "batch_id": failed_batch_id,
        "seed": best_val_seed,
        "safe_rlhf_noguard": run_eval_parallel({"kind": "rev_ckpt", "ckpt": os.path.join(CKPT_DIR, f"safe_rlhf_noguard_s{best_val_seed}.pt")}, failed_item, regime={"record_ledger_ids": [failed_batch_id]}, n_workers=1)[0],
        "safe_rlhf_guard": run_eval_parallel({"kind": "rev_ckpt", "ckpt": os.path.join(CKPT_DIR, f"safe_rlhf_guard_s{best_val_seed}.pt")}, failed_item, regime={"record_ledger_ids": [failed_batch_id]}, n_workers=1)[0],
        "pi_ff": run_eval_parallel({"kind": "pi_ff"}, failed_item, regime={"record_ledger_ids": [failed_batch_id]}, n_workers=1)[0],
    }

    # 4. Paired Statistical Tests + Holm-Bonferroni vs BOTH PI and PI-FF (Comment #24 & #34)
    prop_label = "Safe RLHF + Alkalinity Guard (train & eval)"
    stats_vs_pi = paired_comparison(rev_100_raw[prop_label], base_test100["Rule-Based PI"], "Rule-Based PI")
    stats_vs_piff = paired_comparison(rev_100_raw[prop_label], base_test100["Gain-Scheduled PI-FF"], "Gain-Scheduled PI-FF")

    # 5. E4: Weight Sensitivity & True Pareto Front on (Cost, Compliance) (Comment #22)
    leaderboard_all = []
    for name, rows in list(base_test100.items()) + list(rl_base_100.items()):
        s = summarize_single_run(rows)
        leaderboard_all.append({
            "model": name,
            "n_seeds": 1,
            "compliance_pct": round(s["compliance_pct"], 1),
            "compliance_sd": 0.0,
            "comp_day": round(s["comp_day"], 2),
            "cod_rem_pct": round(s["cod_rem_pct"], 2),
            "cost_idr": round(s["cost_idr"], 1),
            "cost_sd": 0.0,
            "kwh": round(s["kwh"], 2),
            "hvr_pct": round(s["hvr_pct"], 2),
            "epvr_pct": round(s["epvr_pct"], 1),
            "cps": round(s["cps"], 2),
            "cps_sd": 0.0,
            "latency_ms": round(s["latency_ms"], 2),
            "_raw_rows": rows,
        })
    for label, sm in rev_100_sum.items():
        all_r = [r for rows in rev_100_raw[label].values() for r in rows]
        leaderboard_all.append({
            "model": label,
            "n_seeds": 5,
            "compliance_pct": round(sm["compliance_pct_mean"], 1),
            "compliance_sd": round(sm["compliance_pct_sd"], 1),
            "comp_day": round(sm["comp_day_mean"], 2),
            "cod_rem_pct": round(sm["cod_rem_pct_mean"], 2),
            "cost_idr": round(sm["cost_idr_mean"], 1),
            "cost_sd": round(sm["cost_idr_sd"], 1),
            "kwh": round(sm["kwh_mean"], 2),
            "hvr_pct": round(sm["hvr_pct_mean"], 2),
            "epvr_pct": round(sm["epvr_pct_mean"], 1),
            "cps": round(sm["cps_mean"], 2),
            "cps_sd": round(sm["cps_sd"], 2),
            "latency_ms": round(sm["latency_ms_mean"], 2),
            "_raw_rows": all_r,
        })

    weight_sets = {
        "Nominal (0.40, 0.35, 0.25)": (0.40, 0.35, 0.25),
        "COD-focused (0.50, 0.30, 0.20)": (0.50, 0.30, 0.20),
        "Safety-focused (0.30, 0.50, 0.20)": (0.30, 0.50, 0.20),
        "Cost-focused (0.30, 0.30, 0.40)": (0.30, 0.30, 0.40),
    }
    # Main leaderboard subset (exclude component ablations for top-5 ranking check)
    main_models = [m for m in leaderboard_all if not m["model"].startswith("Ablation:")]
    weight_sens = {}
    nom_scores = None
    for wname, (wc, ws, wco) in weight_sets.items():
        ranked = []
        for entry in main_models:
            sc = float(np.mean([composite_score(r["cod_rem_pct"], r["hourly_vr_pct"], r["cost_idr"], wc, ws, wco) for r in entry["_raw_rows"]]))
            ranked.append((entry["model"], round(sc, 2)))
        ranked_sorted = sorted(ranked, key=lambda x: -x[1])
        vec = [x[1] for x in ranked]
        if nom_scores is None:
            nom_scores = vec
            rho = 1.0
        else:
            rho = float(spearmanr(nom_scores, vec).statistic)
        weight_sens[wname] = {"spearman_rho": round(rho, 4), "top6": ranked_sorted[:6]}

    # True mathematical Pareto front on (minimize cost_idr, maximize compliance_pct) across main models
    pareto_front = []
    for a in main_models:
        dominated = False
        for b in main_models:
            if b["model"] == a["model"]:
                continue
            if (b["cost_idr"] <= a["cost_idr"] and b["compliance_pct"] >= a["compliance_pct"]) and (
                b["cost_idr"] < a["cost_idr"] or b["compliance_pct"] > a["compliance_pct"]
            ):
                dominated = True
                break
        if not dominated:
            pareto_front.append({"model": a["model"], "cost_idr": a["cost_idr"], "compliance_pct": a["compliance_pct"]})
    pareto_front.sort(key=lambda x: x["cost_idr"])

    # 6. Stress-Tests on ALL 5 SEEDS + PI + PI-FF (Comment #41: 100-batch blackout, 30-batch shocks/PETS/mismatch)
    print("\n[RevEval] Ensuring leak-free 5-ensemble PETS world model is cached...", flush=True)
    import pickle
    pets_cache = os.path.join(OUT_DIR, "pets_leakfree_5ens.pkl")
    pets_meta_path = os.path.join(OUT_DIR, "pets_leakfree_meta.json")
    if not os.path.exists(pets_cache):
        import pandas as pd
        from paper_experiments.pets_sim2sim_validator import train_pets_world_model_for_sim2sim
        csv_p = os.path.join(CODE_DIR, "..", "DataSintesis", "GABUNGAN_sensor_jam.csv")
        rdf = pd.read_csv(csv_p) if os.path.exists(csv_p) else None
        if rdf is not None and "kultivasi" in rdf.columns:
            rdf = rdf[rdf["kultivasi"].isin([1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 13])].copy()
        pets_ens, pets_stats = train_pets_world_model_for_sim2sim(real_sensor_df=rdf, epochs=50, seed=42, fast_debug=False)
        with open(pets_cache, "wb") as fp:
            pickle.dump(pets_ens, fp)
        with open(pets_meta_path, "w", encoding="utf-8") as fm:
            json.dump(pets_stats, fm, indent=2)
        print("  [PETS trained]", pets_stats, flush=True)

    print("\n[RevEval] Running 5-seed stress tests (100-batch blackout, 30-batch shocks, PETS, actuator mismatch)...", flush=True)
    items_30 = items_100[:30]
    stress_results = {}
    stress_regimes = [
        ("Camera blackout (100%, 100 batches)", items_100, {"blackout": True}),
        ("Day-3 influent shock (30 batches)", items_30, {"day3_shock": True}),
        ("PETS world model transfer (30 batches)", items_30, {"use_pets": True}),
        ("Actuator mismatch +20% (30 batches)", items_30, {"act_scale": 1.20}),
        ("Actuator mismatch -20% (30 batches)", items_30, {"act_scale": 0.80}),
        ("Actuator mismatch -45% (30 batches)", items_30, {"act_scale": 0.55}),
    ]
    for rname, ritems, reg in stress_regimes:
        res_r = {}
        # Proposed Safe RLHF + Guard (5 seeds)
        res_r["Safe RLHF + Guard (5-seed)"] = summarize_multiseed({
            sd: run_eval_parallel({"kind": "rev_ckpt", "ckpt": os.path.join(CKPT_DIR, f"safe_rlhf_guard_s{sd}.pt")}, ritems, regime=reg, n_workers=16)
            for sd in SEEDS
        })
        if "blackout" in rname.lower():
            res_r["Ablation: w/o visual dropout (5-seed)"] = summarize_multiseed({
                sd: run_eval_parallel({"kind": "rev_ckpt", "ckpt": os.path.join(CKPT_DIR, f"abl_no_dropout_s{sd}.pt")}, ritems, regime=reg, n_workers=16)
                for sd in SEEDS
            })
            res_r["Ablation: sensor-only (5-seed)"] = summarize_multiseed({
                sd: run_eval_parallel({"kind": "rev_ckpt", "ckpt": os.path.join(CKPT_DIR, f"abl_no_camera_s{sd}.pt")}, ritems, regime=reg, n_workers=16)
                for sd in SEEDS
            })
        if "mismatch" in rname.lower():
            res_r["Ablation: actuator rand. (5-seed)"] = summarize_multiseed({
                sd: run_eval_parallel({"kind": "rev_ckpt", "ckpt": os.path.join(CKPT_DIR, f"abl_act_dr_s{sd}.pt")}, ritems, regime=reg, n_workers=16)
                for sd in SEEDS
            })
        res_r["Gain-Scheduled PI-FF"] = summarize_single_run(run_eval_parallel({"kind": "pi_ff"}, ritems, regime=reg, n_workers=16))
        res_r["Rule-Based PI"] = summarize_single_run(run_eval_parallel({"kind": "pi"}, ritems, regime=reg, n_workers=16))
        stress_results[rname] = res_r
        s_g = res_r["Safe RLHF + Guard (5-seed)"]
        s_pf = res_r["Gain-Scheduled PI-FF"]
        s_pi = res_r["Rule-Based PI"]
        print(f"  [Stress] {rname:38s} | RL+G={s_g['compliance_pct_mean']:5.1f}±{s_g['compliance_pct_sd']:4.1f}% (Rp{s_g['cost_idr_mean']:.0f}) | PI-FF={s_pf['compliance_pct']:5.1f}% (Rp{s_pf['cost_idr']:.0f}) | PI={s_pi['compliance_pct']:5.1f}% (Rp{s_pi['cost_idr']:.0f})", flush=True)

    # 7. E6: Held-Out Real Batch Sanity Check & Open-Loop Simulator Trajectories (K12, K14, K16)
    print("\n[RevEval] Running E6 held-out real laboratory batch audit (K12, K14, K16)...", flush=True)
    e6_audit = run_e6_real_batch_audit({sd: os.path.join(CKPT_DIR, f"safe_rlhf_guard_s{sd}.pt") for sd in SEEDS})
    print("  [E6 Pooled]", e6_audit["sanity_pooled"], flush=True)

    # Strip _raw_rows before saving master JSON
    lb_clean = [{k: v for k, v in e.items() if k != "_raw_rows"} for e in leaderboard_all]
    lb_clean.sort(key=lambda x: -x["cps"])

    # Save per-batch arrays for boxplot/figure generation
    fig_data = {
        "best_val_seed": best_val_seed,
        "safe_rlhf_guard_per_seed": {
            str(sd): [{k: v for k, v in r.items() if k != "ledger"} for r in rows]
            for sd, rows in rev_100_raw[prop_label].items()
        },
        "safe_rlhf_noguard_per_seed": {
            str(sd): [{k: v for k, v in r.items() if k != "ledger"} for r in rows]
            for sd, rows in rev_100_raw["Safe RLHF (no alkalinity guard)"].items()
        },
        "pi_100": [{k: v for k, v in r.items() if k != "ledger"} for r in base_test100["Rule-Based PI"]],
        "pi_ff_100": [{k: v for k, v in r.items() if k != "ledger"} for r in base_test100["Gain-Scheduled PI-FF"]],
        "batch7_ledgers": {
            "safe_rlhf_guard": [r for r in rev_100_raw[prop_label][best_val_seed] if r["batch_id"] == 7][0].get("ledger", []),
            "safe_rlhf_noguard": [r for r in rev_100_raw["Safe RLHF (no alkalinity guard)"][best_val_seed] if r["batch_id"] == 7][0].get("ledger", []),
            "pi": [r for r in base_test100["Rule-Based PI"] if r["batch_id"] == 7][0].get("ledger", []),
            "pi_ff": [r for r in base_test100["Gain-Scheduled PI-FF"] if r["batch_id"] == 7][0].get("ledger", []),
        },
        "failed_batch_ledgers": failed_ledgers,
    }

    master = {
        "elapsed_s": round(time.time() - t0, 1),
        "seeds": SEEDS,
        "best_val_seed": best_val_seed,
        "val30_summary": val30_summary,
        "val30_pi": summarize_single_run(base_val30["Rule-Based PI"]),
        "val30_pi_ff": summarize_single_run(base_val30["Gain-Scheduled PI-FF"]),
        "leaderboard_100": lb_clean,
        "rev_5seed_details": rev_100_sum,
        "stats_vs_pi": stats_vs_pi,
        "stats_vs_piff": stats_vs_piff,
        "e4_weight_sensitivity": weight_sens,
        "e4_true_pareto_front": pareto_front,
        "stress_tests": stress_results,
        "e6_real_batch_audit": e6_audit,
    }

    master_path = os.path.join(OUT_DIR, "master_revision_results.json")
    fig_path = os.path.join(OUT_DIR, "figure_source_data.json")
    with open(master_path, "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2)
    with open(fig_path, "w", encoding="utf-8") as f:
        json.dump(fig_data, f, indent=2)

    # Also export clean CSV leaderboard
    with open(os.path.join(OUT_DIR, "unified_100batch_leaderboard.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(lb_clean[0].keys()))
        w.writeheader(); w.writerows(lb_clean)

    print(f"\n[RevEval] COMPLETE in {time.time()-t0:.1f}s -> {master_path}", flush=True)


if __name__ == "__main__":
    main()
