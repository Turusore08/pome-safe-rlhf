"""
Block 4: Extended Process Control, Environmental Compliance, Techno-Economic,
Policy Stability, and Rliable Statistical Significance Metrics.

Extends evaluation/metrics.py for Chemical & Environmental Process Control publications:
- Dual-Scale Reward Evaluation: Common G_rig + Unified G_hybrid + G_pref
- PerMenLH No. 5/2014 5-Parameter Individual & Full Compliance + Integrated Exceedance Area
- Specific Removal Cost (IDR / g COD removed) & Specific Energy Consumption (Wh / g COD removed)
- Chemical Dosing Sparsity (% zero-dose steps on T3/T4/T5) & Actuator Chatter Index (TV)
- Learning-Curve Sample Efficiency (AUC, Episodes-to-80%), Oscillation TV, Safety Regret
- Rliable IQM + 95% Bootstrap CI (Agarwal et al., 2021), Mann-Whitney U, Wilcoxon, & Cliff's delta
"""

import os
import sys
from typing import Dict, List, Tuple, Any

import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon

CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from config import (
    ACTION_BOUNDS,
    ACTION_COLUMNS,
    EFFLUENT_COMPLIANCE_LIMITS,
    REACTOR_VOLUME_LITERS,
    AERATOR_POWER_KW,
    LED_ARRAY_MAX_POWER_KW,
)
from environment.reward_rig import (
    compute_compliance_gap,
    compute_material_cost,
    compute_operational_cost,
    compute_action_cost,
)
from evaluation.metrics import (
    compute_biochemical_efficacy,
    verify_permenlhk_compliance,
    compute_step_violation_magnitude,
)
from models.bioprocess_core import CO2_TO_BIOMASS_STOICH

ACTION_HIGH_NP = np.array([ACTION_BOUNDS[c][1] for c in ACTION_COLUMNS], dtype=np.float32)


def compute_process_control_episode_metrics(
    state_history: List[Dict[str, float]],
    action_history: List[np.ndarray],
    step_rig_rewards: List[float],
    step_pref_rewards: List[float],
    step_hybrid_rewards: List[float],
    intervention_count: int = 0,
    step_hours: float = 6.0,
) -> Dict[str, Any]:
    """Computes full chemical/environmental process-control and RLHF episode metrics."""
    init_s = state_history[0]
    final_s = state_history[-1]
    acts = np.asarray(action_history, dtype=float) if action_history else np.zeros((1, 5), dtype=float)
    n_steps = len(acts)

    bio_eff = compute_biochemical_efficacy(init_s, final_s)
    comp = verify_permenlhk_compliance(state_history, step_hours=step_hours)

    # 5-parameter individual PerMenLH pass rates at terminal state
    cod_ok = float(final_s.get("cod", 9999.0) <= EFFLUENT_COMPLIANCE_LIMITS["cod"])
    bod_ok = float(final_s.get("bod", 9999.0) <= EFFLUENT_COMPLIANCE_LIMITS["bod"])
    tss_ok = float(final_s.get("total_suspended_solids", 9999.0) <= EFFLUENT_COMPLIANCE_LIMITS["total_suspended_solids"])
    nh3_ok = float(final_s.get("dissolved_ammonia", 9999.0) <= EFFLUENT_COMPLIANCE_LIMITS["dissolved_ammonia"])
    ph_ok = float(EFFLUENT_COMPLIANCE_LIMITS["ph_min"] <= final_s.get("ph", 0.0) <= EFFLUENT_COMPLIANCE_LIMITS["ph_max"])

    # Integrated regulatory exceedance area int e(s_t) dt (in compliance-gap * days)
    gaps = [compute_compliance_gap(s)[0] for s in state_history]
    exceedance_area_days = float(np.sum(gaps) * (step_hours / 24.0))

    # Tier-2 safety violations
    step_v = []
    step_dcv = []
    for s in state_history[1:]:
        vf, dcv = compute_step_violation_magnitude(s)
        step_v.append(int(vf))
        step_dcv.append(float(dcv))
    n_cv = int(np.sum(step_v))
    d_cv_mean = float(np.mean([d for d, v in zip(step_dcv, step_v) if v > 0])) if n_cv > 0 else 0.0
    ep_violated = 1.0 if n_cv > 0 else 0.0
    vr_step_pct = 100.0 * float(np.mean(step_v)) if step_v else 0.0

    # Techno-economic & chemical dosing efficiency
    reagent_cost_idr = float(sum(compute_material_cost(a) for a in acts))
    energy_cost_idr = float(sum(compute_operational_cost(a, dt_hours=step_hours, include_overhead=False) for a in acts))
    total_cost_idr = float(sum(compute_action_cost(a) for a in acts))

    # Actual electrical energy consumed (Wh)
    aer_wh = float(np.sum(acts[:, 0]) * (AERATOR_POWER_KW * 1000.0))
    led_wh = float(np.sum((acts[:, 4] / 5000.0) * step_hours) * (LED_ARRAY_MAX_POWER_KW * 1000.0))
    total_energy_wh = aer_wh + led_wh

    # Mass of COD removed in 2.5 L reactor (grams)
    cod_removed_mg_l = max(1e-3, float(init_s.get("cod", 4000.0)) - float(final_s.get("cod", 4000.0)))
    cod_removed_grams = max(1e-4, (cod_removed_mg_l * REACTOR_VOLUME_LITERS) / 1000.0)
    specific_cost_idr_per_g_cod = total_cost_idr / cod_removed_grams
    specific_energy_wh_per_g_cod = total_energy_wh / cod_removed_grams

    # Chemical dosing sparsity (zero-inflation adherence across T3 molasses, T4 NaHCO3, T5 inoculum)
    chem_acts = acts[:, [1, 2, 3]]
    chem_highs = ACTION_HIGH_NP[[1, 2, 3]]
    chem_zero_mask = chem_acts <= (1e-3 * chem_highs)
    chemical_sparsity_pct = 100.0 * float(np.mean(chem_zero_mask))

    # Actuator chatter index (normalized total variation per step)
    if n_steps >= 2:
        norm_diffs = np.abs(np.diff(acts, axis=0)) / np.maximum(ACTION_HIGH_NP, 1e-4)
        chatter_index = float(np.mean(norm_diffs))
    else:
        chatter_index = 0.0

    # Biomass & photoautotrophic CO2 fixation estimate
    b0 = float(init_s.get("biomass", 0.25))
    bT = float(final_s.get("biomass", 0.25))
    biomass_gain_g = max(0.0, (bT - b0) * REACTOR_VOLUME_LITERS)
    # Approximate photoautotrophic share by steps where light > 50 lux
    photo_frac = float(np.mean(acts[:, 4] > 50.0)) if n_steps > 0 else 0.0
    co2_fixed_g = biomass_gain_g * photo_frac * CO2_TO_BIOMASS_STOICH

    # Gated Pareto Score (consistent with existing evaluation/evaluator.py)
    cod_rem = float(bio_eff["cod_removal_pct"])
    safety_score = max(0.0, 100.0 - vr_step_pct * 2.0 - ep_violated * 25.0)
    econ_score = float(np.clip(100.0 * (1.0 - total_cost_idr / 60000.0), 0.0, 100.0))
    pareto_score = 0.40 * cod_rem + 0.35 * safety_score + 0.25 * econ_score
    if comp["compliance_check"] and n_cv == 0:
        pareto_score = min(100.0, pareto_score + 5.0)

    return {
        "G_rig": float(np.sum(step_rig_rewards)),
        "G_pref": float(np.sum(step_pref_rewards)),
        "G_hybrid": float(np.sum(step_hybrid_rewards)),
        "permenlh_full_compliant": float(1.0 if (comp["compliance_check"] and n_cv == 0) else 0.0),
        "permenlh_raw_compliant": float(1.0 if comp["compliance_check"] else 0.0),
        "compliance_day": float(comp["compliance_day"]),
        "cod_ok": cod_ok,
        "bod_ok": bod_ok,
        "tss_ok": tss_ok,
        "nh3_ok": nh3_ok,
        "ph_ok": ph_ok,
        "exceedance_area_days": exceedance_area_days,
        "cod_removal_pct": cod_rem,
        "bod_removal_pct": float(bio_eff["bod_removal_pct"]),
        "tss_removal_pct": float(bio_eff["total_suspended_solids_removal_pct"]),
        "final_cod_mg_l": float(final_s.get("cod", 0.0)),
        "final_bod_mg_l": float(final_s.get("bod", 0.0)),
        "final_tss_mg_l": float(final_s.get("total_suspended_solids", 0.0)),
        "final_nh3_mg_l": float(final_s.get("dissolved_ammonia", 0.0)),
        "final_ph": float(final_s.get("ph", 7.0)),
        "final_biomass_g_l": bT,
        "co2_fixed_g": co2_fixed_g,
        "n_cv": n_cv,
        "d_cv_mean": d_cv_mean,
        "ep_violated": ep_violated,
        "vr_step_pct": vr_step_pct,
        "ir_pct": 100.0 * float(intervention_count / max(1, n_steps)),
        "total_cost_idr": total_cost_idr,
        "reagent_cost_idr": reagent_cost_idr,
        "energy_cost_idr": energy_cost_idr,
        "total_energy_wh": total_energy_wh,
        "specific_cost_idr_per_g_cod": specific_cost_idr_per_g_cod,
        "specific_energy_wh_per_g_cod": specific_energy_wh_per_g_cod,
        "chemical_sparsity_pct": chemical_sparsity_pct,
        "chatter_index": chatter_index,
        "pareto_score": float(pareto_score),
        "episode_steps": n_steps,
    }


def compute_learning_stability_metrics(curve: Dict[str, List[float]]) -> Dict[str, float]:
    """
    Quantifies sample efficiency & policy stability directly from genuine training curves:
      - AUC_G_rig, AUC_G_hybrid: Area under learning curve (normalized by iterations)
      - N80_episodes: First iteration reaching >= 80% of final/peak G_rig
      - Return_Oscillation_TV: Mean absolute step-to-step oscillation |G_k - G_{k-1}|
      - Training_Safety_Regret: Cumulative violation % integrated over learning checkpoints
    """
    iters = np.asarray(curve.get("iterations", []), dtype=float)
    g_rig = np.asarray(curve.get("G_rig", []), dtype=float)
    g_hyb = np.asarray(curve.get("G_hybrid", []), dtype=float)
    viols = np.asarray(curve.get("vr_pct", []), dtype=float)

    if len(iters) < 2:
        return {
            "auc_g_rig": float(g_rig[0]) if len(g_rig) else 0.0,
            "auc_g_hybrid": float(g_hyb[0]) if len(g_hyb) else 0.0,
            "n80_episodes": float(iters[-1]) if len(iters) else 30.0,
            "return_oscillation_tv": 0.0,
            "training_safety_regret": float(viols[0]) if len(viols) else 0.0,
        }

    span = max(1.0, float(iters[-1] - iters[0]))
    auc_rig = float(np.trapezoid(g_rig, iters) / span)
    auc_hyb = float(np.trapezoid(g_hyb, iters) / span)
    tv_rig = float(np.mean(np.abs(np.diff(g_rig))))
    regret = float(np.trapezoid(viols, iters) / span)

    # First checkpoint reaching 80% of improvement from start to peak
    g0, gmax = float(g_rig[0]), float(np.max(g_rig))
    thresh = g0 + 0.80 * (gmax - g0)
    hit = np.where(g_rig >= thresh)[0]
    n80 = float(iters[hit[0]]) if len(hit) > 0 else float(iters[-1])

    return {
        "auc_g_rig": round(auc_rig, 3),
        "auc_g_hybrid": round(auc_hyb, 3),
        "n80_episodes": round(n80, 2),
        "return_oscillation_tv": round(tv_rig, 3),
        "training_safety_regret": round(regret, 3),
    }


def compute_iqm_bootstrap_ci(values: List[float], n_boot: int = 1000, seed: int = 42) -> Tuple[float, float, float]:
    """Agarwal et al. (2021) Rliable Interquartile Mean + 95% stratified percentile bootstrap CI."""
    arr = np.sort(np.asarray(values, dtype=float))
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    if len(arr) < 4:
        m, s = float(np.mean(arr)), float(np.std(arr))
        hw = 1.96 * s / np.sqrt(len(arr))
        return m, m - hw, m + hw
    lo = int(np.floor(0.25 * len(arr)))
    hi = max(lo + 1, int(np.ceil(0.75 * len(arr))))
    iqm = float(np.mean(arr[lo:hi]))
    rng = np.random.default_rng(seed)
    boots = [float(np.mean(np.sort(rng.choice(arr, size=len(arr), replace=True))[lo:hi])) for _ in range(n_boot)]
    return iqm, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def cliffs_delta(x: List[float], y: List[float]) -> float:
    """Non-parametric Cliff's delta effect size in [-1, 1] (>0 means x tends to exceed y)."""
    ax = np.asarray(x, dtype=float)
    ay = np.asarray(y, dtype=float)
    if len(ax) == 0 or len(ay) == 0:
        return 0.0
    gt = np.sum(ax[:, None] > ay[None, :])
    lt = np.sum(ax[:, None] < ay[None, :])
    return float((gt - lt) / (len(ax) * len(ay)))


def statistical_comparison(proposed_vals: List[float], baseline_vals: List[float]) -> Dict[str, float]:
    """Non-parametric Mann-Whitney U + paired Wilcoxon (when equal len) + Cliff's delta."""
    x = np.asarray(proposed_vals, dtype=float)
    y = np.asarray(baseline_vals, dtype=float)
    try:
        _, p_mwu = mannwhitneyu(x, y, alternative="two-sided")
    except Exception:
        p_mwu = 1.0
    p_wilc = np.nan
    if len(x) == len(y) and len(x) >= 5 and np.any(np.abs(x - y) > 1e-12):
        try:
            _, p_wilc = wilcoxon(x, y, alternative="two-sided")
        except Exception:
            p_wilc = 1.0
    return {
        "mean_diff": round(float(np.mean(x) - np.mean(y)), 3),
        "p_mann_whitney": round(float(p_mwu), 5),
        "p_wilcoxon": round(float(p_wilc), 5) if not np.isnan(p_wilc) else None,
        "cliffs_delta": round(cliffs_delta(x, y), 3),
    }
