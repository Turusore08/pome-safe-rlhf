#!/usr/bin/env python3
"""
Opsi 2: Batch #7 Case Study (V6.1 vs Rule-Based PI) & Full Multi-Seed Safety Audit (#07, #08)
=============================================================================================
1. Re-runs Batch #7 (batches[6] from Block 5) with V6.1 (s=202, s=42, s=102) and Rule-Based PI,
   recording every 6h step AND every 1h substep (exact mid-episode pH > 9.0 / pH < 6.0 duration
   and magnitude).
2. Runs Opsi C upgraded to V6.1 across 20 unseen batches (batches[0:20]) for ALL 3 seeds
   (s=42, s=102, s=202) and Rule-Based PI, plus full 100-batch Block-5 safety & distribution audit
   for V6.1 (s=42, s=102, s=202) and Rule-Based PI.
3. Quantifies the exact biochemical mechanism behind pH excursions when LED = 0 lux (CO2 stripping
   under high aeration, fast-COD alkalinity recovery, NaHCO3 buffer, and late-stage nitrification
   acidification).
"""

import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EVAL_DIR = os.path.join(CODE_DIR, "evaluation")
sys.path.insert(0, CODE_DIR)

from config import (  # noqa: E402
    ACTION_BOUNDS,
    ACTION_COLUMNS,
    ACTION_UNIT_COSTS_IDR,
    BIOMASS_PRICE_PER_GRAM_IDR,
    OPERATIONAL_CONSTRAINTS,
    REACTOR_VOLUME_LITERS,
)
from evaluation.evaluate_generalist_100 import generate_100_initial_batches  # noqa: E402

ELECTRICITY_TARIFF_IDR_PER_KWH = 1444.70
NOMINAL_PUMP_WATTS = 25.0
IOT_COST_PER_STEP_IDR = 15.0
PH_MIN = float(OPERATIONAL_CONSTRAINTS["ph"]["min"])  # 6.0
PH_MAX = float(OPERATIONAL_CONSTRAINTS["ph"]["max"])  # 9.0


def _official_pareto(cod_rem: float, viol_rate_pct: float, total_cost: float) -> float:
    gate = float(np.clip(cod_rem / 50.0, 0.0, 1.0))
    cost_score = max(0.0, 100.0 - (total_cost / 200.0)) * gate
    safety_score = max(0.0, 100.0 - (viol_rate_pct * 3.0)) * gate
    return float((0.40 * cod_rem) + (0.35 * safety_score) + (0.25 * cost_score))


def _load_v61(ckpt_path: str):
    from models.policy_sft import HurdlePolicy
    from models.critics import RewardCritic, FailureCriticEnsemble

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    pol = HurdlePolicy(state_dim=224, action_dim=5)
    rc = RewardCritic(state_dim=224, action_dim=5)
    fe = FailureCriticEnsemble(state_dim=224, action_dim=5, ensemble_size=4)
    pol.load_state_dict(ck["policy"])
    pol.eval()
    rc.load_state_dict(ck["reward_critic"])
    rc.eval()
    fe.load_state_dict(ck["failure_ensemble"])
    fe.eval()
    return pol, rc, fe, float(ck.get("eval_lambda", 1.5))


def _run_episode(
    mode: str,
    ckpt_path: str,
    batch_id: int,
    ep_seed: int,
    st: Dict[str, float],
    record_steps: bool = False,
) -> Dict[str, Any]:
    from environment.pome_reactor_env import POMEReactorEnv
    from safety.risk_aware_selection import RiskAwareSelector
    from paper_experiments.controllers_and_trainers import RuleBasedPIController
    from evaluation.metrics import (
        compute_biochemical_efficacy,
        compute_actuation_efficiency,
        verify_permenlhk_compliance,
    )

    act_low = np.array([ACTION_BOUNDS[c][0] for c in ACTION_COLUMNS], dtype=np.float32)
    act_high = np.array([ACTION_BOUNDS[c][1] for c in ACTION_COLUMNS], dtype=np.float32)

    pol, rc, fe, lam = _load_v61(ckpt_path) if mode == "rl" else (None, None, None, 1.5)
    torch.manual_seed(ep_seed)
    np.random.seed(ep_seed)

    env = POMEReactorEnv(seed=ep_seed, max_steps=64, decision_horizon_hours=6.0)
    obs, _ = env.reset(seed=ep_seed, options={"initial_state": st})
    pi = RuleBasedPIController() if mode == "pi" else None
    if pi is not None:
        pi.reset()
    ras = (
        RiskAwareSelector(
            rc,
            fe,
            num_candidates=16,
            safety_budget=0.15,
            default_lambda=lam,
            gate_threshold=0.50,
        )
        if mode == "rl"
        else None
    )

    init_s = dict(env.current_state)
    init_bio = float(env.biomass)
    hist = [dict(init_s)]
    acts = []
    step_logs = []

    total_hours = 0
    hourly_viols_total = 0
    hours_ph_high = 0
    hours_ph_low = 0
    hours_dark_ph_high = 0
    hours_dark_ph_low = 0
    hours_dark_ph_rising_above_9 = 0
    steps_led_on_when_ph_high = 0
    steps_ph_high_before = 0

    max_ph = float(init_s["ph"])
    min_ph = float(init_s["ph"])
    ph_high_excesses = []
    ph_low_deficits = []

    # Mechanism tracking for dark pH excursions
    dark_high_events = []
    dark_low_events = []
    phase_steps = []

    cum_action_cost = 0.0
    cum_iot_cost = 0.0

    for step_i in range(64):
        s_before = dict(env.current_state)
        bio_before = float(env.biomass)
        internal_before = dict(env.sim._internal) if getattr(env.sim, "_internal", None) else {}

        if mode == "pi":
            sd = dict(env.current_state)
            sd["biomass"] = float(env.biomass)
            a_np = np.clip(pi.act(sd, step_i), act_low, act_high).astype(np.float32)
        else:
            with torch.no_grad():
                a_t, _ = ras.select_action(
                    torch.tensor(obs[:224], dtype=torch.float32).unsqueeze(0),
                    pol,
                    deterministic=True,
                )
            a_np = np.clip(a_t.cpu().numpy(), act_low, act_high).astype(np.float32)

        obs, _, term, trunc, info = env.step(a_np)
        s_after = dict(env.current_state)
        bio_after = float(env.biomass)
        internal_after = dict(env.sim._internal) if getattr(env.sim, "_internal", None) else {}

        acts.append(a_np)
        hist.append(s_after)

        aer_h = float(a_np[0])
        nahco3_g = float(a_np[1])
        inoc_ml = float(a_np[2])
        mol_ml = float(a_np[3])
        lux = float(a_np[4])

        step_elec_idr = (
            aer_h * ACTION_UNIT_COSTS_IDR["aeration"]
            + lux * ACTION_UNIT_COSTS_IDR["light_intensity"]
        )
        step_reag_idr = (
            nahco3_g * ACTION_UNIT_COSTS_IDR["sodium_bicarbonate"]
            + inoc_ml * ACTION_UNIT_COSTS_IDR["microalgae_inoculum"]
            + mol_ml * ACTION_UNIT_COSTS_IDR["molasses"]
        )
        cum_action_cost += step_elec_idr + step_reag_idr
        cum_iot_cost += IOT_COST_PER_STEP_IDR

        if s_before["ph"] > PH_MAX:
            steps_ph_high_before += 1
            if lux > 100.0:
                steps_led_on_when_ph_high += 1

        h_states = getattr(env.sim, "last_hourly_states", []) or [s_after]
        hv = info.get("hourly_violations", [])
        step_h_high = 0
        step_h_low = 0
        step_ph_max = float(s_before["ph"])
        step_ph_min = float(s_before["ph"])
        prev_h_ph = float(s_before["ph"])

        for idx_h, hs in enumerate(h_states):
            h_ph = float(hs.get("ph", s_after["ph"]))
            step_ph_max = max(step_ph_max, h_ph)
            step_ph_min = min(step_ph_min, h_ph)
            max_ph = max(max_ph, h_ph)
            min_ph = min(min_ph, h_ph)
            total_hours += 1

            is_v = (hv[idx_h] > 0.5) if idx_h < len(hv) else (h_ph > PH_MAX or h_ph < PH_MIN)
            if is_v:
                hourly_viols_total += 1
            if h_ph > PH_MAX:
                hours_ph_high += 1
                step_h_high += 1
                ph_high_excesses.append(h_ph - PH_MAX)
                if lux <= 100.0:
                    hours_dark_ph_high += 1
                    if h_ph > prev_h_ph:
                        hours_dark_ph_rising_above_9 += 1
            elif h_ph < PH_MIN:
                hours_ph_low += 1
                step_h_low += 1
                ph_low_deficits.append(PH_MIN - h_ph)
                if lux <= 100.0:
                    hours_dark_ph_low += 1
            prev_h_ph = h_ph

        # Track mechanistic drivers for steps where dark pH crossed >9.0 or <6.0
        d_cod = float(s_before["cod"] - s_after["cod"])
        d_nh3 = float(s_before["dissolved_ammonia"] - s_after["dissolved_ammonia"])
        d_dic = float(internal_after.get("dic_mol", 0.0) - internal_before.get("dic_mol", 0.0))
        d_znet = float(internal_after.get("z_net", 0.0) - internal_before.get("z_net", 0.0))
        if lux <= 100.0 and step_h_high > 0:
            dark_high_events.append({
                "step": step_i + 1,
                "day": (step_i + 1) * 0.25,
                "aer_h": aer_h,
                "nahco3_g": nahco3_g,
                "inoc_ml": inoc_ml,
                "d_cod": d_cod,
                "d_dic_mmol": d_dic * 1000.0,
                "d_znet_meq": d_znet * 1000.0,
                "ph_before": float(s_before["ph"]),
                "ph_after": float(s_after["ph"]),
                "ph_max": step_ph_max,
                "hours_high": step_h_high,
            })
        if lux <= 100.0 and step_h_low > 0:
            dark_low_events.append({
                "step": step_i + 1,
                "day": (step_i + 1) * 0.25,
                "aer_h": aer_h,
                "nahco3_g": nahco3_g,
                "d_cod": d_cod,
                "d_nh3": d_nh3,
                "d_dic_mmol": d_dic * 1000.0,
                "d_znet_meq": d_znet * 1000.0,
                "ph_before": float(s_before["ph"]),
                "ph_after": float(s_after["ph"]),
                "ph_min": step_ph_min,
                "hours_low": step_h_low,
            })

        day_end = (step_i + 1) * 0.25
        phase_idx = 1 if day_end <= 4.0 else (2 if day_end <= 8.0 else (3 if day_end <= 12.0 else 4))
        phase_steps.append({
            "phase": phase_idx,
            "aer_h": aer_h,
            "lux": lux,
            "nahco3_g": nahco3_g,
            "inoc_ml": inoc_ml,
            "mol_ml": mol_ml,
            "cod_end": float(s_after["cod"]),
            "ph_end": float(s_after["ph"]),
            "do_end": float(s_after["dissolved_oxygen"]),
            "hours_high": step_h_high,
            "hours_low": step_h_low,
            "hours_total": len(h_states),
            "led_on_when_ph_high": 1 if (s_before["ph"] > PH_MAX and lux > 100.0) else 0,
        })

        if record_steps:
            step_ok = (
                s_after["cod"] <= 350.0
                and s_after["bod"] <= 100.0
                and s_after["total_suspended_solids"] <= 250.0
                and s_after["dissolved_ammonia"] <= 50.0
                and PH_MIN <= s_after["ph"] <= PH_MAX
            )
            step_logs.append({
                "step": step_i + 1,
                "jam_mulai": step_i * 6,
                "jam_selesai": (step_i + 1) * 6,
                "hari_ke": round(day_end, 2),
                "cod_awal": round(float(s_before["cod"]), 1),
                "cod_akhir": round(float(s_after["cod"]), 1),
                "bod_akhir": round(float(s_after["bod"]), 1),
                "tss_akhir": round(float(s_after["total_suspended_solids"]), 1),
                "nh3_akhir": round(float(s_after["dissolved_ammonia"]), 1),
                "ph_awal": round(float(s_before["ph"]), 2),
                "ph_akhir": round(float(s_after["ph"]), 2),
                "ph_min_jam": round(step_ph_min, 2),
                "ph_max_jam": round(step_ph_max, 2),
                "do_akhir": round(float(s_after["dissolved_oxygen"]), 2),
                "biomassa_akhir": round(bio_after, 3),
                "t1_aerasi_jam": round(aer_h, 2),
                "t1_aerasi_menit_per_jam": round(aer_h * 10.0, 1),
                "t2_lampu_lux": round(lux, 1),
                "t3_molase_ml": round(mol_ml, 2),
                "t4_nahco3_g": round(nahco3_g, 2),
                "t5_inokulum_ml": round(inoc_ml, 1),
                "biaya_listrik_idr": round(step_elec_idr, 1),
                "biaya_nutrien_idr": round(step_reag_idr, 1),
                "biaya_aksi_kumulatif_idr": round(cum_action_cost, 1),
                "biaya_total_dengan_iot_idr": round(cum_action_cost + cum_iot_cost, 1),
                "jam_ph_diatas_9": step_h_high,
                "jam_ph_dibawah_6": step_h_low,
                "ekses_ph_maks": round(max(0.0, step_ph_max - PH_MAX, PH_MIN - step_ph_min), 3),
                "status_step": "LULUS_BAKU_MUTU" if step_ok else ("PELANGGARAN_PH" if (step_h_high + step_h_low) > 0 else "PROSES_AMAN"),
            })

        if term or trunc:
            break

    acts_arr = np.asarray(acts, dtype=np.float32)
    eff = compute_biochemical_efficacy(init_s, dict(env.current_state))
    ae = compute_actuation_efficiency(acts_arr, dt_hours=6.0)
    cp = verify_permenlhk_compliance(hist, step_hours=6.0)

    vr = 100.0 * hourly_viols_total / max(1, total_hours)
    cod_r = float(eff["cod_removal_pct"])
    cost_idr = float(ae["total_cost_idr"])

    aer_h_total = float(np.sum(acts_arr[:, 0]))
    nahco3_total = float(np.sum(acts_arr[:, 1]))
    inoc_total = float(np.sum(acts_arr[:, 2]))
    mol_total = float(np.sum(acts_arr[:, 3]))
    lux_total = float(np.sum(acts_arr[:, 4]))
    led_idr = lux_total * ACTION_UNIT_COSTS_IDR["light_intensity"]
    kwh_total = aer_h_total * (NOMINAL_PUMP_WATTS / 1000.0) + led_idr / ELECTRICITY_TARIFF_IDR_PER_KWH

    return {
        "batch_id": batch_id,
        "n_steps": len(acts),
        "total_hours": total_hours,
        "compliant": 1 if cp.get("compliance_check", False) else 0,
        "comp_day": float(cp.get("compliance_day", 16.0)),
        "pareto": _official_pareto(cod_r, vr, cost_idr),
        "cod_init": float(init_s["cod"]),
        "cod_final": float(env.current_state["cod"]),
        "cod_rem_pct": cod_r,
        "bod_final": float(env.current_state["bod"]),
        "tss_final": float(env.current_state["total_suspended_solids"]),
        "nh3_final": float(env.current_state["dissolved_ammonia"]),
        "ph_init": float(init_s["ph"]),
        "ph_final": float(env.current_state["ph"]),
        "do_final": float(env.current_state["dissolved_oxygen"]),
        "biomass_init": init_bio,
        "biomass_final": float(env.biomass),
        "cost_idr": cost_idr,
        "cost_with_iot_idr": cost_idr + len(acts) * IOT_COST_PER_STEP_IDR,
        "cost_per_m3_idr": cost_idr / (REACTOR_VOLUME_LITERS / 1000.0),
        "kwh_total": kwh_total,
        "aer_h_total": aer_h_total,
        "nahco3_g_total": nahco3_total,
        "inoc_ml_total": inoc_total,
        "mol_ml_total": mol_total,
        "hourly_vr_pct": vr,
        "ep_viol": 1 if hourly_viols_total > 0 else 0,
        "hours_ph_high": hours_ph_high,
        "hours_ph_low": hours_ph_low,
        "hours_ph_high_pct": 100.0 * hours_ph_high / max(1, total_hours),
        "hours_ph_low_pct": 100.0 * hours_ph_low / max(1, total_hours),
        "hours_ph_out_pct": 100.0 * (hours_ph_high + hours_ph_low) / max(1, total_hours),
        "ep_ph_high": 1 if hours_ph_high > 0 else 0,
        "ep_ph_low": 1 if hours_ph_low > 0 else 0,
        "ep_ph_out": 1 if (hours_ph_high + hours_ph_low) > 0 else 0,
        "max_ph": max_ph,
        "min_ph": min_ph,
        "max_ph_excess": max(0.0, max_ph - PH_MAX),
        "max_ph_deficit": max(0.0, PH_MIN - min_ph),
        "mean_ph_excess_when_high": float(np.mean(ph_high_excesses)) if ph_high_excesses else 0.0,
        "mean_ph_deficit_when_low": float(np.mean(ph_low_deficits)) if ph_low_deficits else 0.0,
        "hours_dark_ph_high": hours_dark_ph_high,
        "hours_dark_ph_low": hours_dark_ph_low,
        "hours_dark_ph_rising_above_9": hours_dark_ph_rising_above_9,
        "steps_ph_high_before": steps_ph_high_before,
        "steps_led_on_when_ph_high": steps_led_on_when_ph_high,
        "dark_high_events": dark_high_events,
        "dark_low_events": dark_low_events,
        "phase_steps": phase_steps,
        "step_logs": step_logs,
    }


def _worker_chunk(args):
    mode, ckpt_path, items = args
    torch.set_num_threads(1)
    sys.path.insert(0, CODE_DIR)
    return [_run_episode(mode, ckpt_path, bid, es, st, record_steps=False) for bid, es, st in items]


def run_parallel_eval(mode: str, ckpt_path: str, items: List[Tuple[int, int, Dict[str, float]]], n_workers: int = 8):
    chunks = [items[i::n_workers] for i in range(n_workers)]
    chunks = [c for c in chunks if c]
    with ProcessPoolExecutor(max_workers=len(chunks)) as ex:
        parts = list(ex.map(_worker_chunk, [(mode, ckpt_path, c) for c in chunks]))
    rows = [r for p in parts for r in p]
    rows.sort(key=lambda x: x["batch_id"])
    return rows


def summarize_safety(label: str, scope: str, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    tot_h = sum(r["total_hours"] for r in rows)
    tot_h_high = sum(r["hours_ph_high"] for r in rows)
    tot_h_low = sum(r["hours_ph_low"] for r in rows)
    tot_h_dark_high = sum(r["hours_dark_ph_high"] for r in rows)
    tot_h_dark_rise = sum(r["hours_dark_ph_rising_above_9"] for r in rows)
    tot_h_dark_low = sum(r["hours_dark_ph_low"] for r in rows)
    tot_steps_ph_high = sum(r["steps_ph_high_before"] for r in rows)
    tot_steps_led_on_high = sum(r["steps_led_on_when_ph_high"] for r in rows)

    high_eps = [r for r in rows if r["ep_ph_high"] == 1]
    low_eps = [r for r in rows if r["ep_ph_low"] == 1]

    return {
        "scope": scope,
        "model": label,
        "n_episodes": n,
        "compliance_pct": round(100.0 * np.mean([r["compliant"] for r in rows]), 1),
        "comp_day_mean": round(float(np.mean([r["comp_day"] for r in rows])), 2),
        "pareto_mean": round(float(np.mean([r["pareto"] for r in rows])), 2),
        "cod_rem_mean": round(float(np.mean([r["cod_rem_pct"] for r in rows])), 2),
        "cost_mean_idr": round(float(np.mean([r["cost_idr"] for r in rows])), 1),
        "cost_median_idr": round(float(np.median([r["cost_idr"] for r in rows])), 1),
        "hourly_vr_mean_pct": round(float(np.mean([r["hourly_vr_pct"] for r in rows])), 2),
        "ep_viol_pct": round(100.0 * np.mean([r["ep_viol"] for r in rows]), 1),
        "hours_ph_high_pct": round(100.0 * tot_h_high / max(1, tot_h), 2),
        "hours_ph_low_pct": round(100.0 * tot_h_low / max(1, tot_h), 2),
        "hours_ph_out_pct": round(100.0 * (tot_h_high + tot_h_low) / max(1, tot_h), 2),
        "ep_ph_high_pct": round(100.0 * len(high_eps) / n, 1),
        "ep_ph_low_pct": round(100.0 * len(low_eps) / n, 1),
        "ep_ph_out_pct": round(100.0 * np.mean([r["ep_ph_out"] for r in rows]), 1),
        "max_ph_overall": round(float(max(r["max_ph"] for r in rows)), 2),
        "min_ph_overall": round(float(min(r["min_ph"] for r in rows)), 2),
        "mean_max_excess_high": round(float(np.mean([r["max_ph_excess"] for r in high_eps])), 3) if high_eps else 0.0,
        "mean_max_deficit_low": round(float(np.mean([r["max_ph_deficit"] for r in low_eps])), 3) if low_eps else 0.0,
        "dark_share_of_ph_high_pct": round(100.0 * tot_h_dark_high / max(1, tot_h_high), 1) if tot_h_high > 0 else 0.0,
        "dark_rising_ph_high_hours": tot_h_dark_rise,
        "dark_ph_low_hours": tot_h_dark_low,
        "led_on_when_ph_high_pct": round(100.0 * tot_steps_led_on_high / max(1, tot_steps_ph_high), 2) if tot_steps_ph_high > 0 else 0.0,
    }


def main():
    t0 = time.time()
    batches = generate_100_initial_batches()
    items_100 = [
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
    items_20 = items_100[:20]
    b7_id, b7_seed, b7_st = items_100[6]  # Batch #7 (1-indexed)
    print(f"[Opsi 2] Batch #7 initial state (batch_id={b7_id}): {b7_st}")

    ckpts = {
        42: os.path.join(CODE_DIR, "checkpoints", "v61_6h_s42.pt"),
        102: os.path.join(CODE_DIR, "checkpoints", "v61_6h_s102.pt"),
        202: os.path.join(CODE_DIR, "checkpoints", "v61_6h_s202.pt"),
    }

    # 1. Detailed Batch #7 rollouts: V6.1 (s=202, s=42, s=102) & Rule-Based PI
    print("[Opsi 2] Running detailed Batch #7 rollouts...")
    b7_v61_202 = _run_episode("rl", ckpts[202], b7_id, b7_seed, b7_st, record_steps=True)
    b7_v61_42 = _run_episode("rl", ckpts[42], b7_id, b7_seed, b7_st, record_steps=True)
    b7_v61_102 = _run_episode("rl", ckpts[102], b7_id, b7_seed, b7_st, record_steps=True)
    b7_pi = _run_episode("pi", "", b7_id, b7_seed, b7_st, record_steps=True)

    for fn, ep in [
        ("opsi2_batch7_v61_s202_step_ledger.csv", b7_v61_202),
        ("opsi2_batch7_pi_step_ledger.csv", b7_pi),
    ]:
        out_p = os.path.join(EVAL_DIR, fn)
        with open(out_p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ep["step_logs"][0].keys()))
            w.writeheader()
            w.writerows(ep["step_logs"])
        print(f"  Saved {fn} ({len(ep['step_logs'])} steps)")

    # 2. Full 100-batch Block-5 rollouts across ALL 3 V6.1 seeds + PI
    print("[Opsi 2] Running 100-batch Block-5 safety & distribution audit (V6.1 s=42, 102, 202 + PI)...")
    res_100: Dict[str, List[Dict[str, Any]]] = {}
    for s in (42, 102, 202):
        res_100[f"V6.1_s{s}"] = run_parallel_eval("rl", ckpts[s], items_100)
        print(f"  Done V6.1 s={s} (100 batches)")
    res_100["PI"] = run_parallel_eval("pi", "", items_100)
    print("  Done Rule-Based PI (100 batches)")

    # Extract 20-batch Opsi C slices (exact first 20 batches of Block 5, matching original Opsi C!)
    res_20 = {k: v[:20] for k, v in res_100.items()}

    # 3. Safety summary table (both 20-batch 3-seed Opsi C AND 100-batch Block 5)
    summary_rows = []
    # 20-batch Opsi C
    v61_20_all3 = res_20["V6.1_s42"] + res_20["V6.1_s102"] + res_20["V6.1_s202"]
    summary_rows.append(summarize_safety("Safe RLHF V6.1 (3-Seed Gabungan)", "Opsi_C_20Batch_3Seed", v61_20_all3))
    for s in (42, 102, 202):
        summary_rows.append(summarize_safety(f"Safe RLHF V6.1 (seed {s})", "Opsi_C_20Batch_PerSeed", res_20[f"V6.1_s{s}"]))
    summary_rows.append(summarize_safety("Rule-Based PI (Acuan)", "Opsi_C_20Batch_3Seed", res_20["PI"]))

    # 100-batch Block 5
    v61_100_all3 = res_100["V6.1_s42"] + res_100["V6.1_s102"] + res_100["V6.1_s202"]
    summary_rows.append(summarize_safety("Safe RLHF V6.1 (3-Seed Gabungan)", "Block5_100Batch_3Seed", v61_100_all3))
    for s in (42, 102, 202):
        summary_rows.append(summarize_safety(f"Safe RLHF V6.1 (seed {s})", "Block5_100Batch_PerSeed", res_100[f"V6.1_s{s}"]))
    summary_rows.append(summarize_safety("Rule-Based PI (Acuan)", "Block5_100Batch_3Seed", res_100["PI"]))

    sum_csv = os.path.join(EVAL_DIR, "opsi2_safety_audit_summary.csv")
    with open(sum_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    # 4. Per-batch 100-batch distribution table (for boxplots & transparency)
    per_batch_fields = [
        "model", "batch_id", "compliant", "comp_day", "pareto", "cod_rem_pct",
        "cost_idr", "cost_per_m3_idr", "kwh_total", "ph_final", "max_ph", "min_ph",
        "hourly_vr_pct", "ep_viol", "hours_ph_high", "hours_ph_low",
        "hours_ph_high_pct", "hours_ph_low_pct", "max_ph_excess", "max_ph_deficit",
    ]
    pb_csv = os.path.join(EVAL_DIR, "opsi2_100batch_per_batch_safety.csv")
    with open(pb_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=per_batch_fields)
        w.writeheader()
        for m_key, label in [
            ("V6.1_s202", "V6.1 (seed 202)"),
            ("V6.1_s42", "V6.1 (seed 42)"),
            ("V6.1_s102", "V6.1 (seed 102)"),
            ("PI", "Rule-Based PI"),
        ]:
            for r in res_100[m_key]:
                row = {k: r[k] for k in per_batch_fields if k != "model"}
                row["model"] = label
                w.writerow(row)

    # 5. 4-Phase summary (20 batches x 3 seeds V6.1 vs PI, plus V6.1 s=202)
    phase_rows = []
    for label, ep_list in [
        ("Safe RLHF V6.1 (3-Seed, 60 ep)", v61_20_all3),
        ("Safe RLHF V6.1 (seed 202, 20 ep)", res_20["V6.1_s202"]),
        ("Rule-Based PI (20 ep)", res_20["PI"]),
    ]:
        all_ps = [ps for r in ep_list for ps in r["phase_steps"]]
        for ph in (1, 2, 3, 4):
            sub = [x for x in all_ps if x["phase"] == ph]
            if not sub:
                continue
            tot_h = sum(x["hours_total"] for x in sub)
            phase_rows.append({
                "model": label,
                "phase": f"Fase {ph} (Hari {(ph-1)*4+1}-{ph*4})",
                "n_steps": len(sub),
                "aer_h_mean": round(float(np.mean([x["aer_h"] for x in sub])), 2),
                "lux_mean": round(float(np.mean([x["lux"] for x in sub])), 1),
                "nahco3_g_mean": round(float(np.mean([x["nahco3_g"] for x in sub])), 3),
                "inoc_ml_mean": round(float(np.mean([x["inoc_ml"] for x in sub])), 2),
                "cod_mean": round(float(np.mean([x["cod_end"] for x in sub])), 1),
                "ph_mean": round(float(np.mean([x["ph_end"] for x in sub])), 2),
                "do_mean": round(float(np.mean([x["do_end"] for x in sub])), 2),
                "hours_ph_high_pct": round(100.0 * sum(x["hours_high"] for x in sub) / max(1, tot_h), 2),
                "hours_ph_low_pct": round(100.0 * sum(x["hours_low"] for x in sub) / max(1, tot_h), 2),
                "led_on_when_ph_high_steps": int(sum(x["led_on_when_ph_high"] for x in sub)),
            })
    ph_csv = os.path.join(EVAL_DIR, "opsi2_v61_phase_summary_3seed.csv")
    with open(ph_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(phase_rows[0].keys()))
        w.writeheader()
        w.writerows(phase_rows)

    # 6. Mechanistic dark-pH excursion analysis (from 300 V6.1 100-batch episodes + 100 PI episodes)
    dark_high_v61 = [ev for r in v61_100_all3 for ev in r["dark_high_events"]]
    dark_low_v61 = [ev for r in v61_100_all3 for ev in r["dark_low_events"]]
    dark_high_s202 = [ev for r in res_100["V6.1_s202"] for ev in r["dark_high_events"]]
    dark_low_s202 = [ev for r in res_100["V6.1_s202"] for ev in r["dark_low_events"]]

    def _agg_mech(evs, kind):
        if not evs:
            return {"count_steps": 0}
        res = {
            "count_steps": len(evs),
            "mean_day": round(float(np.mean([e["day"] for e in evs])), 2),
            "mean_aer_h_per_6h": round(float(np.mean([e["aer_h"] for e in evs])), 2),
            "mean_nahco3_g": round(float(np.mean([e["nahco3_g"] for e in evs])), 3),
            "mean_d_cod_mgL": round(float(np.mean([e["d_cod"] for e in evs])), 1),
            "mean_d_dic_mmolL": round(float(np.mean([e["d_dic_mmol"] for e in evs])), 3),
            "mean_d_znet_meqL": round(float(np.mean([e["d_znet_meq"] for e in evs])), 3),
            "mean_ph_after": round(float(np.mean([e["ph_after"] for e in evs])), 2),
        }
        if kind == "high":
            res["pct_steps_aer_ge_4h"] = round(100.0 * np.mean([e["aer_h"] >= 4.0 for e in evs]), 1)
            res["pct_steps_with_nahco3"] = round(100.0 * np.mean([e["nahco3_g"] > 0.05 for e in evs]), 1)
            res["pct_steps_with_inoc"] = round(100.0 * np.mean([e["inoc_ml"] > 0.1 for e in evs]), 1)
            res["pct_steps_dic_dropped"] = round(100.0 * np.mean([e["d_dic_mmol"] < 0.0 for e in evs]), 1)
            res["pct_steps_znet_rose"] = round(100.0 * np.mean([e["d_znet_meq"] > 0.0 for e in evs]), 1)
            res["max_ph_seen"] = round(float(max(e["ph_max"] for e in evs)), 2)
        else:
            res["mean_d_nh3_mgL"] = round(float(np.mean([e["d_nh3"] for e in evs])), 2)
            res["pct_steps_znet_dropped"] = round(100.0 * np.mean([e["d_znet_meq"] < 0.0 for e in evs]), 1)
            res["min_ph_seen"] = round(float(min(e["ph_min"] for e in evs)), 2)
        return res

    batch7_comp = {}
    for lbl, ep in [
        ("V6.1_s202", b7_v61_202),
        ("V6.1_s42", b7_v61_42),
        ("V6.1_s102", b7_v61_102),
        ("PI", b7_pi),
    ]:
        batch7_comp[lbl] = {
            k: ep[k]
            for k in (
                "n_steps", "total_hours", "compliant", "comp_day", "pareto",
                "cod_init", "cod_final", "cod_rem_pct", "bod_final", "tss_final",
                "nh3_final", "ph_init", "ph_final", "do_final", "biomass_init",
                "biomass_final", "cost_idr", "cost_with_iot_idr", "cost_per_m3_idr",
                "kwh_total", "aer_h_total", "nahco3_g_total", "inoc_ml_total",
                "mol_ml_total", "hourly_vr_pct", "hours_ph_high", "hours_ph_low",
                "max_ph", "min_ph", "max_ph_excess", "max_ph_deficit",
                "hours_dark_ph_high", "hours_dark_ph_rising_above_9",
                "steps_led_on_when_ph_high",
            )
        }

    # Compute percentile rank of Batch #7 within the 100-batch distribution
    for lbl, m_key, ep in [("V6.1_s202", "V6.1_s202", b7_v61_202), ("PI", "PI", b7_pi)]:
        costs_100 = [r["cost_idr"] for r in res_100[m_key]]
        paretos_100 = [r["pareto"] for r in res_100[m_key]]
        batch7_comp[lbl]["cost_percentile_in_100"] = round(100.0 * float(np.mean([c <= ep["cost_idr"] for c in costs_100])), 1)
        batch7_comp[lbl]["pareto_percentile_in_100"] = round(100.0 * float(np.mean([p <= ep["pareto"] for p in paretos_100])), 1)

    mech_json = {
        "batch7_initial_state": b7_st,
        "batch7_comparison": batch7_comp,
        "dark_ph_high_v61_3seed_300ep": _agg_mech(dark_high_v61, "high"),
        "dark_ph_low_v61_3seed_300ep": _agg_mech(dark_low_v61, "low"),
        "dark_ph_high_v61_s202_100ep": _agg_mech(dark_high_s202, "high"),
        "dark_ph_low_v61_s202_100ep": _agg_mech(dark_low_s202, "low"),
    }
    with open(os.path.join(EVAL_DIR, "opsi2_ph_mechanism_analysis.json"), "w") as f:
        json.dump(mech_json, f, indent=2)

    print(f"\n[Opsi 2] Completed in {time.time() - t0:.1f}s!")
    print("\n=== BATCH #7 COMPARISON (V6.1 vs PI) ===")
    for k, v in batch7_comp.items():
        print(
            f"{k:10s} | comp={v['compliant']} day={v['comp_day']:.2f} | COD={v['cod_final']:.1f} ({v['cod_rem_pct']:.1f}%) "
            f"| pH_end={v['ph_final']:.2f} [min={v['min_ph']:.2f}, max={v['max_ph']:.2f}] "
            f"| h>9={v['hours_ph_high']}h h<6={v['hours_ph_low']}h | cost=Rp{v['cost_idr']:.0f} (IoT: Rp{v['cost_with_iot_idr']:.0f}) | Pareto={v['pareto']:.2f}"
        )
    print("\n=== SAFETY SUMMARY TABLE ===")
    for r in summary_rows:
        print(
            f"{r['scope']:24s} | {r['model']:32s} | comp={r['compliance_pct']:5.1f}% | "
            f"h>9={r['hours_ph_high_pct']:5.2f}% h<6={r['hours_ph_low_pct']:5.2f}% | "
            f"ep>9={r['ep_ph_high_pct']:5.1f}% ep<6={r['ep_ph_low_pct']:5.1f}% epOut={r['ep_ph_out_pct']:5.1f}% | "
            f"maxpH={r['max_ph_overall']:.2f} minpH={r['min_ph_overall']:.2f} | darkHighShare={r['dark_share_of_ph_high_pct']:.1f}%"
        )
    print("\n=== MECHANISM: DARK pH EXCURSIONS (V6.1 3-SEED 300 EP) ===")
    print("Dark pH > 9.0:", json.dumps(mech_json["dark_ph_high_v61_3seed_300ep"]))
    print("Dark pH < 6.0:", json.dumps(mech_json["dark_ph_low_v61_3seed_300ep"]))


if __name__ == "__main__":
    main()
