#!/usr/bin/env python3
"""
Opsi 1: Paired Statistical Testing (Wilcoxon, McNemar, 95% Bootstrap CI)
& Industrial Cost / Sensitivity Analysis (#01, #04, #09)
========================================================================
Runs deterministic per-batch paired evaluation of V6.1 (s=202) vs Rule-Based PI
on the exact 100 unseen Block-5 batches using official evaluator.py rules.
"""

import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from scipy.stats import wilcoxon, chi2

CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EVAL_DIR = os.path.join(CODE_DIR, "evaluation")
sys.path.insert(0, CODE_DIR)

from config import (
    ACTION_BOUNDS,
    ACTION_COLUMNS,
    ACTION_UNIT_COSTS_IDR,
    BIOMASS_PRICE_PER_GRAM_IDR,
    REACTOR_VOLUME_LITERS,
)

ELECTRICITY_TARIFF_IDR_PER_KWH = 1444.70  # Permen ESDM No. 7/2024
NOMINAL_PUMP_WATTS = 25.0                 # 25 W aeration blower -> 25/1000 * 1444.70 = 36.12 IDR/h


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
    pol.load_state_dict(ck["policy"]); pol.eval()
    rc.load_state_dict(ck["reward_critic"]); rc.eval()
    fe.load_state_dict(ck["failure_ensemble"]); fe.eval()
    return pol, rc, fe, float(ck.get("eval_lambda", 1.5))


def _run_chunk(args):
    mode, ckpt_path, items = args
    torch.set_num_threads(1)
    sys.path.insert(0, CODE_DIR)
    from environment.pome_reactor_env import POMEReactorEnv
    from safety.risk_aware_selection import RiskAwareSelector
    from paper_experiments.controllers_and_trainers import RuleBasedPIController
    from evaluation.metrics import compute_biochemical_efficacy, compute_actuation_efficiency, verify_permenlhk_compliance

    act_low = np.array([ACTION_BOUNDS[c][0] for c in ACTION_COLUMNS], dtype=np.float32)
    act_high = np.array([ACTION_BOUNDS[c][1] for c in ACTION_COLUMNS], dtype=np.float32)
    pol, rc, fe, lam = _load_v61(ckpt_path) if mode == "rl" else (None, None, None, 1.5)

    out = []
    for batch_id, ep_seed, st in items:
        torch.manual_seed(ep_seed)
        np.random.seed(ep_seed)
        env = POMEReactorEnv(seed=ep_seed, max_steps=64, decision_horizon_hours=6.0)
        obs, _ = env.reset(seed=ep_seed, options={"initial_state": st})
        pi = RuleBasedPIController() if mode == "pi" else None
        if pi is not None:
            pi.reset()
        ras = RiskAwareSelector(rc, fe, num_candidates=16, safety_budget=0.15, default_lambda=lam, gate_threshold=0.50) if mode == "rl" else None

        init_s = dict(env.current_state)
        init_bio = float(env.biomass)
        hist = [dict(init_s)]
        acts = []
        hourly_viols, total_hours = 0, 0

        for step_i in range(64):
            if mode == "pi":
                sd = dict(env.current_state); sd["biomass"] = float(env.biomass)
                a_np = np.clip(pi.act(sd, step_i), act_low, act_high).astype(np.float32)
            else:
                with torch.no_grad():
                    a_t, _ = ras.select_action(torch.tensor(obs[:224], dtype=torch.float32).unsqueeze(0), pol, deterministic=True)
                a_np = np.clip(a_t.cpu().numpy(), act_low, act_high).astype(np.float32)

            obs, _, term, trunc, info = env.step(a_np)
            acts.append(a_np)
            hist.append(dict(env.current_state))
            hv = info.get("hourly_violations", [])
            hourly_viols += int(sum(1 for x in hv if x > 0.5)) if hv else int(info.get("violation", 0))
            total_hours += len(hv) if hv else 6
            if term or trunc:
                break

        acts_arr = np.asarray(acts, dtype=np.float32)
        eff = compute_biochemical_efficacy(init_s, dict(env.current_state))
        ae = compute_actuation_efficiency(acts_arr, dt_hours=6.0)
        cp = verify_permenlhk_compliance(hist, step_hours=6.0)

        vr = 100.0 * hourly_viols / max(1, total_hours)
        cod_r = float(eff["cod_removal_pct"])
        cost_idr = float(ae["total_cost_idr"])
        cod_removed_g = max(0.0, (float(init_s["cod"]) - float(env.current_state["cod"])) * REACTOR_VOLUME_LITERS / 1000.0)
        biomass_gain_g = max(0.0, (float(env.biomass) - init_bio) * REACTOR_VOLUME_LITERS)

        # Raw actuator totals for exact energy & sensitivity analysis
        aer_h_total = float(np.sum(acts_arr[:, 0]))
        nahco3_g_total = float(np.sum(acts_arr[:, 1]))
        inoc_ml_total = float(np.sum(acts_arr[:, 2]))
        mol_ml_total = float(np.sum(acts_arr[:, 3]))
        lux_steps_total = float(np.sum(acts_arr[:, 4]))

        reagent_idr = (
            nahco3_g_total * ACTION_UNIT_COSTS_IDR["sodium_bicarbonate"]
            + inoc_ml_total * ACTION_UNIT_COSTS_IDR["microalgae_inoculum"]
            + mol_ml_total * ACTION_UNIT_COSTS_IDR["molasses"]
        )
        aer_idr = aer_h_total * ACTION_UNIT_COSTS_IDR["aeration"]
        led_idr = lux_steps_total * ACTION_UNIT_COSTS_IDR["light_intensity"]
        kwh_aer = aer_h_total * (NOMINAL_PUMP_WATTS / 1000.0)
        kwh_led = led_idr / ELECTRICITY_TARIFF_IDR_PER_KWH
        kwh_total = kwh_aer + kwh_led

        out.append({
            "batch_id": batch_id,
            "compliant": 1 if cp.get("compliance_check", False) else 0,
            "comp_day": float(cp.get("compliance_day", 16.0)),
            "pareto": _official_pareto(cod_r, vr, cost_idr),
            "cod_rem_pct": cod_r,
            "cod_removed_g": cod_removed_g,
            "final_ph": float(env.current_state["ph"]),
            "hourly_vr_pct": vr,
            "ep_viol": 1 if hourly_viols > 0 else 0,
            "cost_idr": cost_idr,
            "aer_idr": aer_idr,
            "led_idr": led_idr,
            "reagent_idr": reagent_idr,
            "aer_h_total": aer_h_total,
            "kwh_total": kwh_total,
            "biomass_gain_g": biomass_gain_g,
            "biomass_value_idr": biomass_gain_g * BIOMASS_PRICE_PER_GRAM_IDR,
        })
    return out


def bootstrap_ci_diff(a, b, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def mcnemar_test(a_bin, b_bin):
    a_bin = np.asarray(a_bin, dtype=int)
    b_bin = np.asarray(b_bin, dtype=int)
    n01 = int(np.sum((a_bin == 0) & (b_bin == 1)))
    n10 = int(np.sum((a_bin == 1) & (b_bin == 0)))
    if n01 + n10 == 0:
        return 1.0, n10, n01
    stat = (abs(n01 - n10) - 1.0) ** 2 / (n01 + n10)
    pval = float(chi2.sf(stat, df=1))
    return pval, n10, n01


def calc_cost_under_scenario(rec, pump_w=25.0, tariff_mult=1.0, reagent_mult=1.0, subtract_biomass=False):
    aer_cost = rec["aer_h_total"] * (pump_w / 1000.0) * ELECTRICITY_TARIFF_IDR_PER_KWH * tariff_mult
    led_cost = rec["led_idr"] * tariff_mult
    reag_cost = rec["reagent_idr"] * reagent_mult
    total = aer_cost + led_cost + reag_cost
    if subtract_biomass:
        total -= rec["biomass_value_idr"]
    return total


def main():
    t0 = time.time()
    rng_g = np.random.default_rng(42)
    gen_batches = [{
        "cod": float(np.clip(rng_g.normal(4200.0, 750.0), 2500.0, 6500.0)),
        "ph": float(np.clip(rng_g.normal(7.2, 0.45), 6.2, 8.2)),
        "dissolved_oxygen": float(np.clip(rng_g.normal(1.2, 0.4), 0.3, 2.8)),
        "biomass": float(np.clip(rng_g.normal(0.25, 0.08), 0.08, 0.45)),
    } for _ in range(100)]

    items = [(i + 1, 2001 + i, gen_batches[i]) for i in range(100)]
    ckpt_v61 = os.path.join(CODE_DIR, "checkpoints", "v61_6h_s202.pt")
    n_w = 8

    with ProcessPoolExecutor(max_workers=n_w) as ex:
        res_v61 = [r for c in ex.map(_run_chunk, [("rl", ckpt_v61, items[i::n_w]) for i in range(n_w)]) for r in c]
        res_pi = [r for c in ex.map(_run_chunk, [("pi", "", items[i::n_w]) for i in range(n_w)]) for r in c]

    res_v61.sort(key=lambda x: x["batch_id"])
    res_pi.sort(key=lambda x: x["batch_id"])

    # Save per-batch paired CSV
    paired_csv = os.path.join(EVAL_DIR, "opsi1_paired_100batch_v61_vs_pi.csv")
    with open(paired_csv, "w", newline="", encoding="utf-8") as f:
        fields = ["batch_id"] + [f"v61_{k}" for k in res_v61[0] if k != "batch_id"] + [f"pi_{k}" for k in res_pi[0] if k != "batch_id"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for a, b in zip(res_v61, res_pi):
            row = {"batch_id": a["batch_id"]}
            for k, v in a.items():
                if k != "batch_id":
                    row[f"v61_{k}"] = v
            for k, v in b.items():
                if k != "batch_id":
                    row[f"pi_{k}"] = v
            w.writerow(row)

    # 1. Paired statistical tests (V6.1 - PI)
    stat_rows = []
    for metric, label in [
        ("cost_idr", "Biaya Operasi per Batch 2,5 L (Rp)"),
        ("pareto", "Skor Pareto Resmi (0–100)"),
        ("cod_rem_pct", "Penurunan COD (%)"),
        ("hourly_vr_pct", "Tingkat Pelanggaran per Jam (%)"),
        ("comp_day", "Hari Kepatuhan (hari)"),
        ("kwh_total", "Konsumsi Energi Listrik (kWh/batch)"),
    ]:
        a = np.array([r[metric] for r in res_v61], dtype=float)
        b = np.array([r[metric] for r in res_pi], dtype=float)
        diff_mean, ci_lo, ci_hi = bootstrap_ci_diff(a, b)
        try:
            w_stat, p_val = wilcoxon(a, b, zero_method="wilcox")
        except ValueError:
            w_stat, p_val = 0.0, 1.0
        stat_rows.append({
            "metric": label,
            "v61_mean": round(float(a.mean()), 3),
            "v61_sd": round(float(a.std()), 3),
            "v61_median": round(float(np.median(a)), 3),
            "pi_mean": round(float(b.mean()), 3),
            "pi_sd": round(float(b.std()), 3),
            "pi_median": round(float(np.median(b)), 3),
            "diff_v61_minus_pi": round(diff_mean, 3),
            "ci95_low": round(ci_lo, 3),
            "ci95_high": round(ci_hi, 3),
            "test_type": "Wilcoxon berpasangan",
            "p_value": float(f"{p_val:.4e}"),
            "significant_005": "Ya" if p_val < 0.05 else "Tidak",
        })

    for bmetric, blabel in [
        ("compliant", "Kepatuhan Penuh PerMenLH (%)"),
        ("ep_viol", "Tingkat Pelanggaran Episode (%)"),
    ]:
        a = np.array([r[bmetric] * 100.0 for r in res_v61], dtype=float)
        b = np.array([r[bmetric] * 100.0 for r in res_pi], dtype=float)
        diff_mean, ci_lo, ci_hi = bootstrap_ci_diff(a, b)
        p_mc, n10, n01 = mcnemar_test([r[bmetric] for r in res_v61], [r[bmetric] for r in res_pi])
        stat_rows.append({
            "metric": blabel,
            "v61_mean": round(float(a.mean()), 2),
            "v61_sd": round(float(a.std()), 2),
            "v61_median": round(float(np.median(a)), 2),
            "pi_mean": round(float(b.mean()), 2),
            "pi_sd": round(float(b.std()), 2),
            "pi_median": round(float(np.median(b)), 2),
            "diff_v61_minus_pi": round(diff_mean, 2),
            "ci95_low": round(ci_lo, 2),
            "ci95_high": round(ci_hi, 2),
            "test_type": f"McNemar (V6.1+/PI-={n10}, V6.1-/PI+={n01})",
            "p_value": float(f"{p_mc:.4e}"),
            "significant_005": "Ya" if p_mc < 0.05 else "Tidak",
        })

    # 2. Industrial-scale economics (Rp/m3, Rp/kg COD, kWh/kg COD, Net cost after biomass credit)
    vol_m3 = REACTOR_VOLUME_LITERS / 1000.0  # 0.0025 m3
    def ind_metrics(recs):
        rp_m3 = np.array([r["cost_idr"] / vol_m3 for r in recs])
        valid = [r for r in recs if r["cod_removed_g"] > 0.5]
        rp_kg_cod = np.array([r["cost_idr"] / (r["cod_removed_g"] / 1000.0) for r in valid])
        kwh_kg_cod = np.array([r["kwh_total"] / (r["cod_removed_g"] / 1000.0) for r in valid])
        net_idr = np.array([r["cost_idr"] - r["biomass_value_idr"] for r in recs])
        net_rp_m3 = net_idr / vol_m3
        bio_val = np.array([r["biomass_value_idr"] for r in recs])
        return {
            "rp_per_m3_mean": round(float(rp_m3.mean()), 0),
            "rp_per_m3_sd": round(float(rp_m3.std()), 0),
            "rp_per_kg_cod_mean": round(float(rp_kg_cod.mean()), 0),
            "rp_per_kg_cod_median": round(float(np.median(rp_kg_cod)), 0),
            "kwh_per_kg_cod_mean": round(float(kwh_kg_cod.mean()), 2),
            "kwh_per_kg_cod_median": round(float(np.median(kwh_kg_cod)), 2),
            "biomass_credit_idr_mean": round(float(bio_val.mean()), 1),
            "net_cost_idr_mean": round(float(net_idr.mean()), 1),
            "net_rp_per_m3_mean": round(float(net_rp_m3.mean()), 0),
        }

    ind_v61 = ind_metrics(res_v61)
    ind_pi = ind_metrics(res_pi)

    # 3. Sensitivity analysis (pump power, electricity tariff, reagent prices, net of biomass)
    sens_scenarios = [
        ("Nominal (Pompa 25 W, Tarif 100%, Bahan 100%)", 25.0, 1.0, 1.0, False),
        ("Pompa Hemat 15 W (Tarif 100%, Bahan 100%)", 15.0, 1.0, 1.0, False),
        ("Pompa Berat 40 W (Tarif 100%, Bahan 100%)", 40.0, 1.0, 1.0, False),
        ("Tarif Listrik -20% (Pompa 25 W)", 25.0, 0.8, 1.0, False),
        ("Tarif Listrik +20% (Pompa 25 W)", 25.0, 1.2, 1.0, False),
        ("Harga Bahan Kimia +30% (Pompa 25 W)", 25.0, 1.0, 1.3, False),
        ("Harga Bahan Kimia -30% (Pompa 25 W)", 25.0, 1.0, 0.7, False),
        ("Biaya Bersih Dikurangi Kredit Biomassa (Rp35/g)", 25.0, 1.0, 1.0, True),
    ]
    sens_rows = []
    for s_name, pw, tm, rm, sub_b in sens_scenarios:
        c_v61 = np.array([calc_cost_under_scenario(r, pw, tm, rm, sub_b) for r in res_v61])
        c_pi = np.array([calc_cost_under_scenario(r, pw, tm, rm, sub_b) for r in res_pi])
        dm, lo, hi = bootstrap_ci_diff(c_v61, c_pi)
        _, pval = wilcoxon(c_v61, c_pi)
        pct = 100.0 * dm / max(1e-6, float(c_pi.mean()))
        sens_rows.append({
            "scenario": s_name,
            "v61_cost_idr": round(float(c_v61.mean()), 1),
            "pi_cost_idr": round(float(c_pi.mean()), 1),
            "diff_idr": round(dm, 1),
            "diff_pct": round(pct, 2),
            "ci95_low_idr": round(lo, 1),
            "ci95_high_idr": round(hi, 1),
            "wilcoxon_p": float(f"{pval:.4e}"),
            "v61_cheaper_sig": "Ya" if (dm < 0 and pval < 0.05) else "Tidak",
        })

    # Write outputs
    stats_csv = os.path.join(EVAL_DIR, "opsi1_wilcoxon_bootstrap_stats.csv")
    with open(stats_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(stat_rows[0].keys()))
        w.writeheader(); w.writerows(stat_rows)

    sens_csv = os.path.join(EVAL_DIR, "opsi1_cost_sensitivity.csv")
    with open(sens_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sens_rows[0].keys()))
        w.writeheader(); w.writerows(sens_rows)

    econ_json = os.path.join(EVAL_DIR, "opsi1_industrial_economics.json")
    with open(econ_json, "w", encoding="utf-8") as f:
        json.dump({"v61": ind_v61, "pi": ind_pi, "stats": stat_rows, "sensitivity": sens_rows}, f, indent=2)

    print(f"=== OPSI 1 STATS & INDUSTRIAL ECONOMICS DONE in {time.time()-t0:.1f}s ===")
    print("\n--- PAIRED STATS (N=100 BATCHES, V6.1 vs PI) ---")
    for r in stat_rows:
        print(f"  {r['metric']:38s} | V6.1={r['v61_mean']:8.2f} (med {r['v61_median']:7.2f}) | PI={r['pi_mean']:8.2f} | diff={r['diff_v61_minus_pi']:+8.2f} [{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}] | p={r['p_value']:.3e} ({r['significant_005']})")
    print("\n--- INDUSTRIAL COST UNITS ---")
    print("  V6.1:", ind_v61)
    print("  PI  :", ind_pi)
    print("\n--- COST SENSITIVITY (N=100 BATCHES) ---")
    for r in sens_rows:
        print(f"  {r['scenario']:48s} | V6.1=Rp{r['v61_cost_idr']:6.0f} | PI=Rp{r['pi_cost_idr']:6.0f} | diff={r['diff_idr']:+7.1f} ({r['diff_pct']:+.2f}%) | p={r['wilcoxon_p']:.3e} ({r['v61_cheaper_sig']})")


if __name__ == "__main__":
    main()
