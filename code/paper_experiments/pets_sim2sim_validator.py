"""
Block 6: Sim-to-Sim Cross-Validation on 5-Ensemble PyTorch PETS World Model
& Parametric Plant-Model Mismatch Stress Testing (+/-20% biokinetic drift).

Addresses the primary reviewer concern in Chemical/Bioprocess Control:
"Does the learned RLHF policy overfit to the training digital twin, or does it
transfer safely to an independently learned neural dynamics model (PETS) fitted
to real K1-K16 bioreactor telemetry and under +/-20% plant-model mismatch?"
"""

import os
import sys
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score

CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from config import (
    SENSOR_COLUMNS,
    ACTION_COLUMNS,
    ACTION_BOUNDS,
    RAW_POME_INIT,
    BIOLOGICAL_SAFETY_LIMITS,
    BIOLOGICAL_CRASH_LIMITS,
    REACTOR_VOLUME_LITERS,
    AERATOR_FLOW_LS,
    NAHCO3_STOCK_G_PER_ML,
    MOLASSES_RAW_TO_WINDOW_SCALE,
)
from models.pets_world_model import PETSWorldModelEnsemble, PETSConfig, STATE_FEATURES
from environment.pome_reactor_env import POMEReactorEnv
from environment.bioprocess_dynamics import POMEVisionGenerator
from environment.reward_rig import compute_rig_reward, compute_compliance_gap
from data.windowing import compute_step_window_features


def build_pets_training_transitions(
    real_sensor_df: Optional[pd.DataFrame] = None,
    n_mech_supplement: int = 20,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """
    Constructs 6-hour (s_t, a_t -> s_{t+1}) transitions in 12-dim PETS state space
    from real K1-K16 hourly telemetry (preferred) + diverse physical rollouts to cover
    dark-aeration & extreme dosing regimes for stable closed-loop neural rollout.
    """
    states_list, acts_list, next_list = [], [], []
    source_tag = "hybrid_real_plus_calibrated"

    # 1. Extract real K1-K16 6-hour transitions when GABUNGAN_sensor_jam.csv is present
    if real_sensor_df is not None and len(real_sensor_df) > 20:
        col_map = {
            "cod": "1_cod(mg/L)", "bod": "1_bod(mg/L)", "toc": "1_toc(mg/L)",
            "tss": "1_tss(mg/L)", "ph": "1_ph", "do": "1_do(mg/L)",
            "tds": "1_tds(ppm)", "nh3": "1_nh3(mg/L)", "water_temp": "1_temp_air(C)",
            "air_temp": "2_temp(C)", "humidity": "2_humidity(%)", "solar_radiation": "2_light(Lux)",
        }

        def _col_np(frame: pd.DataFrame, cname: str) -> np.ndarray:
            if cname in frame.columns:
                return pd.to_numeric(frame[cname], errors="coerce").interpolate().bfill().ffill().fillna(0.0).to_numpy(dtype=np.float32)
            return np.zeros(len(frame), dtype=np.float32)

        for _, cdf in real_sensor_df.groupby("kultivasi"):
            cdf = cdf.sort_values("dt").reset_index(drop=True)
            if len(cdf) < 12:
                continue
            mat = np.zeros((len(cdf), 12), dtype=np.float32)
            for j, feat in enumerate(STATE_FEATURES):
                rc = col_map.get(feat)
                if rc:
                    mat[:, j] = _col_np(cdf, rc)
            aer = np.clip((_col_np(cdf, "Aerator_RU (L/s)") / max(AERATOR_FLOW_LS, 1e-6)) * 6.0, 0.0, 6.0)
            bic = np.clip(_col_np(cdf, "Pump1_NaHCO3 (mL)") * NAHCO3_STOCK_G_PER_ML, 0.0, 5.0)
            ino = np.clip(_col_np(cdf, "Pump3_Microalgae (mL)"), 0.0, 100.0)
            mol = np.clip(_col_np(cdf, "Pump2_Molase (mL)") * MOLASSES_RAW_TO_WINDOW_SCALE, 0.0, 20.0)
            lgt_raw = _col_np(cdf, "Lampu (lux)")
            if np.all(lgt_raw == 0.0):
                lgt_raw = _col_np(cdf, "2_light(Lux)")
            lgt = np.clip(lgt_raw, 0.0, 5000.0)
            amat = np.stack([aer, bic, ino, mol, lgt], axis=1).astype(np.float32)

            # 6-hour stride transitions matching RL decision horizon
            for t in range(0, len(cdf) - 6, 3):
                states_list.append(mat[t])
                acts_list.append(amat[t])
                next_list.append(mat[t + 6])

    # 2. Supplement with diverse action-space excitations so PETS learns counterfactual light/aeration physics
    rng = np.random.default_rng(seed)
    env = POMEReactorEnv(seed=seed, max_steps=64, decision_horizon_hours=6.0)

    def _to_pets_vec(sd: Dict[str, float]) -> np.ndarray:
        return np.array([
            float(sd.get("cod", 4000.0)), float(sd.get("bod", 1800.0)), float(sd.get("total_organic_carbon", 1200.0)),
            float(sd.get("total_suspended_solids", 1500.0)), float(sd.get("ph", 7.2)), float(sd.get("dissolved_oxygen", 2.0)),
            float(sd.get("total_dissolved_solids", 2100.0)), float(sd.get("dissolved_ammonia", 150.0)),
            float(sd.get("water_temperature", 31.0)), float(sd.get("ambient_temperature", 29.5)),
            float(sd.get("relative_humidity", 75.0)), float(sd.get("light_intensity", 1200.0)),
        ], dtype=np.float32)

    for r_i in range(n_mech_supplement):
        init_s = {
            "cod": float(np.clip(rng.normal(4200.0, 800.0), 2400.0, 6500.0)),
            "ph": float(np.clip(rng.normal(7.2, 0.5), 6.2, 8.3)),
            "dissolved_oxygen": float(np.clip(rng.normal(1.3, 0.5), 0.3, 3.0)),
            "biomass": float(np.clip(rng.normal(0.25, 0.08), 0.08, 0.48)),
        }
        env.reset(seed=seed + 300 + r_i, options={"initial_state": init_s})
        for step in range(64):
            sv = _to_pets_vec(env.current_state)
            mode = r_i % 4
            if mode == 0:
                act = np.array([rng.uniform(4.5, 6.0), 0.5 if env.current_state["ph"] < 7.0 else 0.0, 20.0 if step == 0 else 0.0, 0.0, 0.0 if env.current_state["ph"] > 8.1 else rng.uniform(1000, 2200)], dtype=np.float32)
            elif mode == 1:
                act = np.array([rng.uniform(3.0, 6.0), 0.0, 0.0, 0.0, rng.uniform(1500, 4500)], dtype=np.float32)
            elif mode == 2:
                act = np.array([rng.uniform(4.0, 6.0), rng.uniform(0.0, 2.0) if step % 4 == 0 else 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            else:
                act = np.array([rng.uniform(0.5, 6.0), rng.uniform(0.0, 3.0) if rng.random() < 0.2 else 0.0, rng.uniform(0, 40) if rng.random() < 0.1 else 0.0, rng.uniform(0, 8) if rng.random() < 0.15 else 0.0, rng.uniform(0, 4000)], dtype=np.float32)
            _, _, term, trunc, _ = env.step(act)
            nsv = _to_pets_vec(env.current_state)
            states_list.append(sv); acts_list.append(act); next_list.append(nsv)
            if term or trunc:
                break

    if real_sensor_df is None or len(real_sensor_df) <= 20:
        source_tag = "calibrated_digital_twin_transitions"

    return (
        np.asarray(states_list, dtype=np.float32),
        np.asarray(acts_list, dtype=np.float32),
        np.asarray(next_list, dtype=np.float32),
        source_tag,
    )


def train_pets_world_model_for_sim2sim(
    real_sensor_df: Optional[pd.DataFrame] = None,
    epochs: int = 60,
    seed: int = 42,
    fast_debug: bool = False,
) -> Tuple[PETSWorldModelEnsemble, Dict[str, Any]]:
    """Trains 5-Ensemble PyTorch PETSWorldModelEnsemble and evaluates held-out 1-step R2/NRMSE."""
    n_sup = 12 if fast_debug else 45
    ep = 10 if fast_debug else epochs
    S, A, NS, src_tag = build_pets_training_transitions(real_sensor_df, n_mech_supplement=n_sup, seed=seed)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(S))
    n_val = max(32, int(0.15 * len(S)))
    tr_idx, va_idx = perm[n_val:], perm[:n_val]

    cfg = PETSConfig(epochs=ep, num_ensemble_models=5, hidden_dims=[256, 256, 256])
    pets = PETSWorldModelEnsemble(cfg)
    fit_info = pets.fit(S[tr_idx], A[tr_idx], NS[tr_idx], epochs=ep, seed=seed)

    pred_va, unc = pets.predict_next_state(S[va_idx], A[va_idx], deterministic=True)
    true_va = NS[va_idx]
    # Focus R2 / NRMSE on key 9 water-quality channels
    r2_wq = float(r2_score(true_va[:, :9], pred_va[:, :9], multioutput="uniform_average"))
    per_var_r2 = {}
    for idx_v, name_v in enumerate(["cod", "bod", "toc", "tss", "ph", "do", "tds", "nh3", "water_temp"]):
        per_var_r2[name_v] = round(float(r2_score(true_va[:, idx_v], pred_va[:, idx_v])), 4)

    stats = {
        "source": src_tag,
        "n_train": int(len(tr_idx)),
        "n_val": int(len(va_idx)),
        "torch_trained": bool(fit_info.get("torch_trained", False)),
        "val_r2_water_quality": round(r2_wq, 4),
        "val_mean_epistemic_std": round(float(np.mean(unc["epistemic_std"][:, :9])), 4),
        "per_var_r2": per_var_r2,
    }
    return pets, stats


class PETSBioreactorEnv:
    """
    Independent Learned Neural World-Model Bioreactor Environment (5-Ensemble PETS).
    Exposes identical reset/step/current_state/biomass API as POMEReactorEnv so any trained
    RL / Safe-RLHF policy can be cross-validated ZERO-SHOT for Sim-to-Sim Transfer!
    """

    def __init__(
        self,
        pets_model: PETSWorldModelEnsemble,
        seed: int = 42,
        max_steps: int = 64,
        vision_encoder: Optional[Any] = None,
        stochastic: bool = True,
    ):
        self.pets = pets_model
        self.rng = np.random.default_rng(seed)
        self.max_steps = max_steps
        self.stochastic = stochastic
        self.compliance_hold_steps = 4
        self.vision_gen = POMEVisionGenerator(visual_dim=32, seed=seed, vision_encoder=vision_encoder)
        self.current_state: Dict[str, float] = {}
        self.sensor_history: List[Dict[str, float]] = []
        self.biomass: float = 0.25
        self.step_count: int = 0
        self.compliant_consecutive_steps: int = 0
        self.is_terminal_violation: bool = False

    def _dict_to_pets_vec(self, sd: Dict[str, float]) -> np.ndarray:
        return np.array([
            sd["cod"], sd["bod"], sd["total_organic_carbon"], sd["total_suspended_solids"],
            sd["ph"], sd["dissolved_oxygen"], sd["total_dissolved_solids"], sd["dissolved_ammonia"],
            sd["water_temperature"], sd["ambient_temperature"], sd["relative_humidity"], sd["light_intensity"],
        ], dtype=np.float32)

    def _get_obs(self, is_violated: bool = False) -> np.ndarray:
        win = compute_step_window_features(self.sensor_history, SENSOR_COLUMNS, window_size=4)
        _, vis = self.vision_gen.generate_visual_state(
            cod=self.current_state.get("cod", 4000.0),
            ph=self.current_state.get("ph", 7.0),
            turbidity=self.current_state.get("turbidity", 500.0),
            step=self.step_count,
            is_violated=is_violated,
        )
        return np.nan_to_num(np.concatenate([win, vis]).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.current_state = dict(RAW_POME_INIT)
        self.biomass = 0.25
        if options and "initial_state" in options:
            ov = options["initial_state"]
            for k, v in ov.items():
                if k in self.current_state:
                    self.current_state[k] = float(v)
            if "cod" in ov and "bod" not in ov:
                self.current_state["bod"] = 0.48 * self.current_state["cod"]
            if "cod" in ov and "total_organic_carbon" not in ov:
                self.current_state["total_organic_carbon"] = 0.316 * self.current_state["cod"]
            if "biomass" in ov:
                self.biomass = float(ov["biomass"])
        self.sensor_history = [dict(self.current_state)]
        self.step_count = 0
        self.compliant_consecutive_steps = 0
        self.is_terminal_violation = False
        return self._get_obs(), {"step": 0, "env_type": "PETS_WorldModel"}

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self.step_count += 1
        a_low = np.array([ACTION_BOUNDS[c][0] for c in ACTION_COLUMNS], dtype=np.float32)
        a_high = np.array([ACTION_BOUNDS[c][1] for c in ACTION_COLUMNS], dtype=np.float32)
        a_clip = np.clip(np.asarray(action, dtype=np.float32), a_low, a_high)

        s_prev = dict(self.current_state)
        b_prev = float(self.biomass)

        sv = self._dict_to_pets_vec(s_prev)[None, :]
        av = a_clip[None, :]
        nsv, unc = self.pets.predict_next_state(sv, av, deterministic=not self.stochastic, rng=self.rng)
        ns = nsv[0]
        ep_unc = float(np.mean(unc["epistemic_std"][0, :9]))

        # Physically realistic bounds on neural rollout
        next_state = dict(s_prev)
        next_state["cod"] = float(np.clip(ns[0], 15.0, 9000.0))
        next_state["bod"] = float(np.clip(ns[1], 5.0, 5000.0))
        next_state["total_organic_carbon"] = float(np.clip(ns[2], 5.0, 3500.0))
        next_state["total_suspended_solids"] = float(np.clip(ns[3], 20.0, 4000.0))
        next_state["ph"] = float(np.clip(ns[4], 4.5, 11.5))
        next_state["dissolved_oxygen"] = float(np.clip(ns[5], 0.05, 18.0))
        next_state["total_dissolved_solids"] = float(np.clip(ns[6], 200.0, 6000.0))
        next_state["dissolved_ammonia"] = float(np.clip(ns[7], 1.0, 450.0))
        next_state["water_temperature"] = float(np.clip(ns[8], 20.0, 39.5))
        next_state["ambient_temperature"] = float(np.clip(ns[9], 22.0, 36.0))
        next_state["relative_humidity"] = float(np.clip(ns[10], 40.0, 98.0))
        next_state["light_intensity"] = float(a_clip[4])
        next_state["turbidity"] = float(np.clip(0.52 * next_state["total_suspended_solids"], 10.0, 2500.0))

        # Estimate biomass trajectory consistently with COD consumption & inoculum
        dcod = max(0.0, s_prev["cod"] - next_state["cod"])
        self.biomass = float(np.clip(b_prev + 0.00028 * dcod + 0.004 * a_clip[2] / REACTOR_VOLUME_LITERS, 0.05, 3.0))
        self.current_state = next_state
        self.sensor_history.append(dict(next_state))

        # Tier-2 safety check
        # Hard absorbing crash vs non-absorbing regulatory pH constraint [6.0, 9.0]
        c_lim = BIOLOGICAL_SAFETY_LIMITS
        crash_lim = BIOLOGICAL_CRASH_LIMITS
        is_crash = (
            next_state["ph"] < crash_lim["ph"]["min"]
            or next_state["ph"] > crash_lim["ph"]["max"]
            or next_state["dissolved_oxygen"] < crash_lim["dissolved_oxygen"]["min"]
            or next_state["water_temperature"] < crash_lim["water_temperature"]["min"]
            or next_state["water_temperature"] > crash_lim["water_temperature"]["max"]
        )
        ph_excess = max(0.0, c_lim["ph"]["min"] - next_state["ph"]) + max(0.0, next_state["ph"] - c_lim["ph"]["max"])
        r_rig, info_r = compute_rig_reward(
            s_prev, a_clip, next_state, biomass_curr=b_prev, biomass_next=self.biomass, dt_hours=6.0
        )
        if is_crash:
            self.is_terminal_violation = True
            return self._get_obs(is_violated=True), float(-50.0 + r_rig), True, False, {
                "violation": True, "epistemic_uncertainty": ep_unc, **info_r
            }

        ph_pen = (10.0 + 15.0 * ph_excess) if ph_excess > 0.0 else 0.0
        _, is_ok = compute_compliance_gap(next_state)
        self.compliant_consecutive_steps = self.compliant_consecutive_steps + 1 if is_ok else 0
        term = bool(self.compliant_consecutive_steps >= self.compliance_hold_steps)
        trunc = bool(self.step_count >= self.max_steps and not term)
        return self._get_obs(is_violated=(ph_excess > 0.0)), float(r_rig - ph_pen), term, trunc, {
            "violation": bool(ph_excess > 0.0), "epistemic_uncertainty": ep_unc, **info_r
        }


class PerturbedPOMEReactorEnv(POMEReactorEnv):
    """
    Parametric Plant-Model Mismatch & Sensor-Drift Stress Environment.
    Supports kinetic/actuator mismatch (`mismatch_scale`), influent COD shock (`cod_shock_scale`),
    and pH sensor bias drift (`ph_sensor_bias`) to stress-test PI vs Safe RLHF without re-tuning.
    """

    def __init__(
        self,
        mismatch_scale: float = 0.80,
        ph_sensor_bias: float = 0.0,
        cod_shock_scale: float = 1.0,
        seed: int = 42,
        max_steps: int = 64,
        vision_encoder: Optional[Any] = None,
    ):
        super().__init__(seed=seed, max_steps=max_steps, decision_horizon_hours=6.0, vision_encoder=vision_encoder)
        self.mismatch_scale = float(mismatch_scale)
        self.ph_sensor_bias = float(ph_sensor_bias)
        self.cod_shock_scale = float(cod_shock_scale)

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        opts = dict(options) if options else {}
        if self.cod_shock_scale != 1.0:
            init_s = dict(opts.get("initial_state", {}))
            base_cod = float(init_s.get("cod", RAW_POME_INIT["cod"]))
            init_s["cod"] = base_cod * self.cod_shock_scale
            opts["initial_state"] = init_s
        obs, info = super().reset(seed=seed, options=opts if opts else None)
        if self.ph_sensor_bias != 0.0:
            self._true_ph = float(self.current_state["ph"])
            self.current_state["ph"] = float(np.clip(self._true_ph + self.ph_sensor_bias, 4.0, 11.5))
        return obs, info

    def step(self, action: np.ndarray):
        if self.ph_sensor_bias != 0.0 and hasattr(self, "_true_ph"):
            self.current_state["ph"] = self._true_ph
        a_pert = np.asarray(action, dtype=np.float32).copy()
        a_pert[0] = float(np.clip(a_pert[0] * self.mismatch_scale, 0.0, 6.0))
        a_pert[4] = float(np.clip(a_pert[4] * (2.0 - self.mismatch_scale), 0.0, 5000.0))
        obs, rew, term, trunc, info = super().step(a_pert)
        if self.ph_sensor_bias != 0.0:
            self._true_ph = float(self.current_state["ph"])
            info["true_ph"] = self._true_ph
            self.current_state["ph"] = float(np.clip(self._true_ph + self.ph_sensor_bias, 4.0, 11.5))
        return obs, rew, term, trunc, info
