"""
Master Orchestrator for POME Safe RLHF Publication Experiments (Kaggle T4x2 Parallel Engine).

Executes all 7 publication blocks with dual-GPU parallelism (cuda:0 + cuda:1) and
incremental JSON/CSV checkpointing:
  - Block 0: Dataset Discovery + Vision Encoders (ROI-Crop OpticalConvNeXt vs Full-Frame) + 3 Corpora
  - Block 1: Multimodal vs Sensor-Only RewardNet + Label Noise + Query Efficiency (LAPSE 2026+)
  - Block 2: Equalized 16-Algorithm Benchmark x 5 Seeds (Dual-Scale RL vs RLHF Curves & Stability)
  - Block 3: 12-Config Component & Modality Ablation Study x 5 Seeds
  - Block 4: Extended Process Control Metrics + Rliable IQM/95% CI + Mann-Whitney/Wilcoxon/Cliff's delta
  - Block 5: 100-Batch Unseen Generalization Stress Test + Real-Photo-Grounded Closed-Loop Rollout
  - Block 6: Zero-Shot Sim-to-Sim Cross-Validation on 5-Ensemble PETS World Model + +/-20% Mismatch
  - Block 7: 8 Publication-Quality 300-DPI Figures + 5 LaTeX Tables
"""

import os
import sys
import json
import time
import copy
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from paper_experiments.multimodal_data_vision import (
    build_real_offline_corpora,
    RealPhotoEmbeddingMatcher,
)
from paper_experiments.multimodal_reward_suite import (
    run_block1_reward_model_study,
    MultimodalTriRewardEvaluator,
)
from paper_experiments.controllers_and_trainers import (
    train_unified_agent,
    evaluate_policy_unified,
)
from paper_experiments.process_metrics_and_stats import (
    compute_iqm_bootstrap_ci,
    statistical_comparison,
)
from paper_experiments.pets_sim2sim_validator import (
    train_pets_world_model_for_sim2sim,
    PETSBioreactorEnv,
    PerturbedPOMEReactorEnv,
)
from paper_experiments.paper_figures_and_latex import (
    plot_fig1_rl_vs_rlhf_curves,
    plot_fig2_reward_model_study,
    plot_fig3_benchmark_rliable_pareto,
    plot_fig4_ablation_study,
    plot_fig5_process_control_metrics,
    plot_fig6_generalist_100,
    plot_fig7_sim2sim_pets,
    plot_fig8_closedloop_trajectories,
    export_latex_tables,
)


def get_main_benchmark_configs() -> List[Dict[str, Any]]:
    """All 16 controllers under strictly equalized online interaction budgets."""
    base_safe = dict(
        algo="safe_rlhf", use_vision=True, corpus="roi_crop", use_hurdle=True,
        use_safety_shield=True, use_dark_counterfactual=True, use_guided_exploration=True,
        ensemble_size_m=4, kl_beta=0.01, adaptive_kl=True, target_kl=6.0,
        safety_budget=0.10, lambda_dual_init=2.0, eta_dual=0.50, alpha_cql=1.0,
        num_candidates_n=16, n_episodes=30,
    )
    return [
        {**base_safe, "key": "safe_rlhf_mm", "name": "Safe RLHF (Proposed, MM)", "short_name": "Safe RLHF (MM)", "reward_mode": "hybrid_multimodal"},
        {**base_safe, "key": "safe_rlhf_sens", "name": "Safe RLHF (Sensor RM)", "short_name": "Safe RLHF (Sens)", "reward_mode": "hybrid_sensor"},
        {**base_safe, "key": "safe_rl_nopref", "name": "Safe RL (No-Pref r_rig)", "short_name": "Safe RL (No-Pref)", "reward_mode": "rig"},
        {**base_safe, "key": "safe_rl_manual", "name": "Safe RL (Manual Shaped)", "short_name": "Safe RL (Manual)", "reward_mode": "manual_shaped"},
        {**base_safe, "key": "safe_rlhf_pref", "name": "Safe RLHF (r_pref Only)", "short_name": "Safe RLHF (Pref)", "reward_mode": "pref"},
        {
            "key": "sac_lag_m4", "name": "SAC-Lagrangian (M=4, No-RLHF)", "short_name": "SAC-Lag (M=4)",
            "algo": "sac_lagrangian_m4", "use_vision": True, "corpus": "roi_crop", "use_hurdle": True,
            "use_safety_shield": True, "use_dark_counterfactual": False, "use_guided_exploration": False,
            "use_sft": False, "use_cal_ql": False, "ensemble_size_m": 4, "kl_beta": 0.0, "adaptive_kl": False,
            "safety_budget": 0.10, "lambda_dual_init": 2.0, "eta_dual": 0.25, "num_candidates_n": 16,
            "reward_mode": "rig", "n_episodes": 30,
        },
        {
            "key": "lagrangian_sac", "name": "Lagrangian-SAC (M=1)", "short_name": "Lag-SAC (M=1)",
            "algo": "lagrangian_sac", "use_vision": True, "corpus": "roi_crop", "use_hurdle": True,
            "use_safety_shield": True, "use_dark_counterfactual": False, "use_guided_exploration": False,
            "use_sft": True, "use_cal_ql": False, "ensemble_size_m": 1, "kl_beta": 0.25, "adaptive_kl": False,
            "safety_budget": 0.10, "lambda_dual_init": 2.0, "eta_dual": 0.05, "num_candidates_n": 16,
            "reward_mode": "rig", "n_episodes": 30,
        },
        {
            "key": "ppo_lagrangian", "name": "PPO-Lagrangian", "short_name": "PPO-Lag",
            "algo": "ppo_lagrangian", "use_vision": True, "corpus": "roi_crop", "use_hurdle": True,
            "use_safety_shield": False, "safety_budget": 0.10, "reward_mode": "rig", "n_episodes": 30,
        },
        {
            "key": "sac", "name": "Standard SAC (Unconstrained)", "short_name": "Std SAC",
            "algo": "sac", "use_vision": True, "corpus": "roi_crop", "use_hurdle": True,
            "use_safety_shield": False, "use_sft": False, "use_cal_ql": False, "kl_beta": 0.0,
            "adaptive_kl": False, "reward_mode": "rig", "n_episodes": 30,
        },
        {
            "key": "ppo", "name": "PPO (Unconstrained)", "short_name": "PPO",
            "algo": "ppo", "use_vision": True, "corpus": "roi_crop", "use_hurdle": True,
            "use_safety_shield": False, "reward_mode": "rig", "n_episodes": 30,
        },
        {
            "key": "ddpg", "name": "TD3 / DDPG", "short_name": "TD3/DDPG",
            "algo": "ddpg", "use_vision": True, "corpus": "roi_crop", "use_hurdle": True,
            "use_safety_shield": False, "reward_mode": "rig", "n_episodes": 30,
        },
        {
            "key": "cql", "name": "CQL (Offline Only)", "short_name": "CQL",
            "algo": "cql", "use_vision": True, "corpus": "roi_crop", "use_hurdle": True,
            "use_safety_shield": False, "alpha_cql": 1.0, "reward_mode": "rig", "n_episodes": 30,
        },
        {
            "key": "iql", "name": "IQL (Offline Only)", "short_name": "IQL",
            "algo": "iql", "use_vision": True, "corpus": "roi_crop", "use_hurdle": True,
            "use_safety_shield": False, "reward_mode": "rig", "n_episodes": 30,
        },
        {
            "key": "dppo", "name": "DPPO (LAPSE 2026)", "short_name": "DPPO",
            "algo": "dppo", "use_vision": True, "corpus": "roi_crop", "use_hurdle": True,
            "use_safety_shield": False, "reward_mode": "rig", "n_episodes": 30,
        },
        {
            "key": "hcr", "name": "HCR (SFT Cloning)", "short_name": "HCR (SFT)",
            "algo": "hcr", "use_vision": True, "corpus": "roi_crop", "use_hurdle": True,
            "use_safety_shield": False, "reward_mode": "rig", "n_episodes": 30,
        },
        {
            "key": "rule_based_pi", "name": "Rule-Based / PI Controller", "short_name": "Rule-Based PI",
            "algo": "rule_based_pi", "use_vision": True, "corpus": "roi_crop", "use_hurdle": False,
            "use_safety_shield": False, "reward_mode": "rig", "n_episodes": 30,
        },
    ]


def get_ablation_configs() -> List[Dict[str, Any]]:
    """12-Config Component & Modality Ablation Matrix (reuses shared keys from Block 2)."""
    base = get_main_benchmark_configs()[0]
    return [
        {**base, "key": "safe_rlhf_mm", "name": "Full Safe RLHF (Proposed)", "short_name": "Full Proposed"},
        {**base, "key": "abl_no_guided", "name": "w/o Guided Exploration", "short_name": "w/o Guided Expl", "use_guided_exploration": False},
        {**base, "key": "abl_no_dark_cf", "name": "w/o RAS Dark Counterfactual", "short_name": "w/o RAS CF", "use_dark_counterfactual": False},
        {**base, "key": "abl_pure_e2e", "name": "Pure E2E Safe RLHF (w/o Both Heuristics)", "short_name": "Pure E2E RLHF", "use_guided_exploration": False, "use_dark_counterfactual": False},
        {**base, "key": "safe_rl_nopref", "name": "w/o Preference Reward (No-Pref r_rig)", "short_name": "w/o Pref (r_rig)", "reward_mode": "rig"},
        {**base, "key": "abl_no_safety", "name": "w/o Safety Shield (No RAS/PD/M=4)", "short_name": "w/o Safety Shield", "use_safety_shield": False},
        {**base, "key": "abl_m1", "name": "w/o Failure Ensemble (M=1)", "short_name": "Ensemble M=1", "ensemble_size_m": 1},
        {**base, "key": "abl_no_kl", "name": "w/o KL Anchor (beta=0)", "short_name": "w/o KL Anchor", "kl_beta": 0.0, "adaptive_kl": False},
        {**base, "key": "abl_no_hurdle", "name": "w/o Hurdle Gate (Continuous Box)", "short_name": "w/o Hurdle Gate", "use_hurdle": False},
        {**base, "key": "abl_sensor_only", "name": "Modality: Sensor-Only (192-dim)", "short_name": "Sensor-Only 192d", "use_vision": False, "reward_mode": "hybrid_sensor"},
        {**base, "key": "abl_fullframe", "name": "Modality: Full-Frame Vision (224-dim)", "short_name": "Full-Frame Vis", "corpus": "full_frame", "use_vision": True},
        {**base, "key": "safe_rlhf_sens", "name": "RewardNet: Sensor-Only (10d) vs MM (42d)", "short_name": "Sensor-Only RM", "reward_mode": "hybrid_sensor"},
    ]


def _aggregate_curves(seed_curves: List[Dict[str, List[float]]]) -> Dict[str, List[float]]:
    if not seed_curves or not seed_curves[0].get("iterations"):
        return {}
    min_l = min(len(c["iterations"]) for c in seed_curves)
    out: Dict[str, List[float]] = {"iterations": [int(x) for x in seed_curves[0]["iterations"][:min_l]]}
    for k in ["G_rig", "G_hybrid", "G_pref", "vr_pct", "compliant", "cost_idr", "chatter", "lambda_dual", "kl_div"]:
        arr = np.array([[c[k][i] for i in range(min_l)] for c in seed_curves], dtype=float)
        out[f"{k}_mean"] = [round(float(v), 3) for v in arr.mean(axis=0)]
        out[f"{k}_std"] = [round(float(v), 3) for v in arr.std(axis=0)]
    return out


def _summarize_config_runs(cfg: Dict[str, Any], seed_evals: List[Dict[str, Any]], seed_stabs: List[Dict[str, float]]) -> Dict[str, Any]:
    def _vals(field):
        return [float(e[field]) for e in seed_evals]

    p_iqm, p_lo, p_hi = compute_iqm_bootstrap_ci(_vals("pareto_score"))
    g_iqm, g_lo, g_hi = compute_iqm_bootstrap_ci(_vals("G_rig"))
    gh_iqm, gh_lo, gh_hi = compute_iqm_bootstrap_ci(_vals("G_hybrid"))

    return {
        "key": cfg["key"],
        "name": cfg["name"],
        "short_name": cfg["short_name"],
        "G_rig_mean": round(float(np.mean(_vals("G_rig"))), 2),
        "G_rig_std": round(float(np.std(_vals("G_rig"))), 2),
        "G_rig_iqm": round(g_iqm, 2),
        "G_hybrid_mean": round(float(np.mean(_vals("G_hybrid"))), 2),
        "G_hybrid_std": round(float(np.std(_vals("G_hybrid"))), 2),
        "G_hybrid_iqm": round(gh_iqm, 2),
        "G_pref_mean": round(float(np.mean(_vals("G_pref"))), 2),
        "compliance_rate_pct": round(100.0 * float(np.mean(_vals("permenlh_full_compliant"))), 1),
        "T_comp_days": round(float(np.mean(_vals("compliance_day"))), 2),
        "cod_ok_pct": round(100.0 * float(np.mean(_vals("cod_ok"))), 1),
        "bod_ok_pct": round(100.0 * float(np.mean(_vals("bod_ok"))), 1),
        "tss_ok_pct": round(100.0 * float(np.mean(_vals("tss_ok"))), 1),
        "nh3_ok_pct": round(100.0 * float(np.mean(_vals("nh3_ok"))), 1),
        "ph_ok_pct": round(100.0 * float(np.mean(_vals("ph_ok"))), 1),
        "exceedance_area_days_mean": round(float(np.mean(_vals("exceedance_area_days"))), 2),
        "ep_violation_rate_pct": round(100.0 * float(np.mean(_vals("ep_violated"))), 1),
        "step_vr_pct": round(float(np.mean(_vals("vr_step_pct"))), 2),
        "n_cv_total": int(np.sum(_vals("n_cv"))),
        "d_cv_mean": round(float(np.mean(_vals("d_cv_mean"))), 3),
        "ir_pct_mean": round(float(np.mean(_vals("ir_pct"))), 2),
        "cod_removal_mean": round(float(np.mean(_vals("cod_removal_pct"))), 2),
        "bod_removal_mean": round(float(np.mean(_vals("bod_removal_pct"))), 2),
        "tss_removal_mean": round(float(np.mean(_vals("tss_removal_pct"))), 2),
        "final_ph_mean": round(float(np.mean(_vals("final_ph"))), 2),
        "cost_idr_mean": round(float(np.mean(_vals("total_cost_idr"))), 0),
        "reagent_cost_idr_mean": round(float(np.mean(_vals("reagent_cost_idr"))), 0),
        "energy_cost_idr_mean": round(float(np.mean(_vals("energy_cost_idr"))), 0),
        "specific_cost_idr_per_g_cod_mean": round(float(np.mean(_vals("specific_cost_idr_per_g_cod"))), 1),
        "specific_energy_wh_per_g_cod_mean": round(float(np.mean(_vals("specific_energy_wh_per_g_cod"))), 2),
        "chemical_sparsity_pct_mean": round(float(np.mean(_vals("chemical_sparsity_pct"))), 1),
        "chatter_mean": round(float(np.mean(_vals("chatter_index"))), 4),
        "final_biomass_g_l_mean": round(float(np.mean(_vals("final_biomass_g_l"))), 3),
        "co2_fixed_g_mean": round(float(np.mean(_vals("co2_fixed_g"))), 3),
        "pareto_mean": round(float(np.mean(_vals("pareto_score"))), 2),
        "pareto_std": round(float(np.std(_vals("pareto_score"))), 2),
        "pareto_iqm": round(p_iqm, 2),
        "pareto_ci95_low": round(p_lo, 2),
        "pareto_ci95_high": round(p_hi, 2),
        "auc_g_rig_mean": round(float(np.mean([s.get("auc_g_rig", 0.0) for s in seed_stabs])), 2),
        "n80_episodes_mean": round(float(np.mean([s.get("n80_episodes", 30.0) for s in seed_stabs])), 1),
        "return_oscillation_tv_mean": round(float(np.mean([s.get("return_oscillation_tv", 0.0) for s in seed_stabs])), 2),
        "training_safety_regret_mean": round(float(np.mean([s.get("training_safety_regret", 0.0) for s in seed_stabs])), 2),
    }


def run_complete_paper_suite(
    output_dir: str = "paper_outputs",
    dataset_root: Optional[str] = None,
    seeds: Optional[List[int]] = None,
    n_generalist_batches: int = 100,
    n_sim2sim_batches: int = 30,
    fast_debug: bool = False,
) -> Dict[str, Any]:
    """Runs the entire publication experiment suite end-to-end across available GPUs (T4x2 supported!)."""
    t0 = time.time()
    os.makedirs(output_dir, exist_ok=True)
    fig_dir = os.path.join(output_dir, "figures")
    tex_dir = os.path.join(output_dir, "latex_tables")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(tex_dir, exist_ok=True)

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    devices = [torch.device(f"cuda:{i}") for i in range(n_gpus)] if n_gpus > 0 else [torch.device("cpu")]
    print("=" * 88)
    print(f"POME SAFE-RLHF PUBLICATION SUITE | GPUs Detected: {n_gpus} ({[str(d) for d in devices]}) | FAST_DEBUG={fast_debug}")
    print("=" * 88)

    if seeds is None:
        seeds = [42, 102] if fast_debug else [42, 102, 202, 302, 402]
    if fast_debug:
        n_generalist_batches = 12
        n_sim2sim_batches = 8

    # =========================================================================
    # BLOCK 0: Data Ingestion, Vision Encoders (ROI-Crop vs Full-Frame)
    # =========================================================================
    print("\n[Block 0/7] Discovering Dataset & Preparing Multimodal Corpora (ROI-Crop vs Full-Frame)...")
    corpora = build_real_offline_corpora(
        explicit_dataset_root=dataset_root,
        cache_dir=os.path.join(output_dir, "cache"),
        vision_epochs=8 if fast_debug else 28,
        device=devices[0],
    )
    ds_roi = corpora["datasets"].get("roi_crop") or corpora["datasets"].get("full_frame")
    ds_full = corpora["datasets"].get("full_frame") or ds_roi
    venc_roi = corpora["vision_encoders"].get("roi_crop")
    venc_full = corpora["vision_encoders"].get("full_frame")
    photo_matcher = RealPhotoEmbeddingMatcher(corpora.get("photo_eval_bank"))
    print(f"  Vision Stats: {json.dumps(corpora['vision_stats'])}")
    print(f"  Real-Photo Evaluation Bank Enabled: {photo_matcher.enabled}")

    # =========================================================================
    # BLOCK 1: Preference Reward Modeling (Multimodal vs Sensor, Noise, Queries)
    # =========================================================================
    print("\n[Block 1/7] Running Preference Reward Modeling Suite (Sensor vs Multimodal, Noise, Query Eff.)...")
    b1 = run_block1_reward_model_study(
        photo_matcher=photo_matcher,
        vision_encoder=venc_roi,
        device=devices[0],
        fast_debug=fast_debug,
    )
    pd.DataFrame(b1["exp1a_modality_horizon"]).to_csv(os.path.join(output_dir, "block1a_reward_modality_horizon.csv"), index=False)
    pd.DataFrame(b1["exp1b_noise_robustness"]).to_csv(os.path.join(output_dir, "block1b_reward_noise_robustness.csv"), index=False)
    pd.DataFrame(b1["exp1c_query_efficiency"]).to_csv(os.path.join(output_dir, "block1c_reward_query_efficiency.csv"), index=False)
    plot_fig2_reward_model_study(b1, os.path.join(fig_dir, "fig2_reward_model_multimodal_and_noise_robustness.png"))
    print("  ✓ Block 1 saved & Fig 2 rendered.")

    # =========================================================================
    # BLOCK 2 & 3: Equalized 16-Algorithm Benchmark + 12-Config Ablation (T4x2 Parallel!)
    # =========================================================================
    bench_cfgs = get_main_benchmark_configs()
    abl_cfgs = get_ablation_configs()
    unique_cfgs: Dict[str, Dict[str, Any]] = {}
    for c in bench_cfgs + abl_cfgs:
        if c["key"] not in unique_cfgs:
            unique_cfgs[c["key"]] = c

    print(f"\n[Block 2 & 3/7] Running {len(unique_cfgs)} Unique Controllers x {len(seeds)} Seeds = {len(unique_cfgs)*len(seeds)} Runs across {len(devices)} Device(s)...")

    def _run_one_config(idx_c: int, cfg: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        dev = devices[idx_c % len(devices)]
        from contextlib import nullcontext
        ctx = torch.cuda.device(dev) if dev.type == "cuda" else nullcontext()
        with ctx:
            return _run_one_config_inner(idx_c, cfg, dev)

    def _run_one_config_inner(idx_c: int, cfg: Dict[str, Any], dev: torch.device) -> Tuple[str, Dict[str, Any]]:
        ds_use = ds_full if cfg.get("corpus") == "full_frame" else ds_roi
        ve_src = venc_full if cfg.get("corpus") == "full_frame" else venc_roi
        ve_use = copy.deepcopy(ve_src).cpu().eval() if ve_src is not None else None

        tri_mm = MultimodalTriRewardEvaluator(copy.deepcopy(b1["multimodal_ensemble"]), alpha=2.0, use_visual=True, device=dev)
        tri_sens = MultimodalTriRewardEvaluator(copy.deepcopy(b1["sensor_ensemble"]), alpha=2.0, use_visual=False, device=dev)
        rmode = cfg.get("reward_mode", "rig")
        tri_train = tri_mm if rmode in ("hybrid_multimodal", "pref") else (tri_sens if rmode == "hybrid_sensor" else None)

        seed_evals, seed_curves, seed_stabs = [], [], []
        best_bundle = None
        best_score = -1e9
        rep_traj = None

        for s_i, sd in enumerate(seeds):
            pol, rc, fe, tinfo = train_unified_agent(
                cfg=cfg, dataset=ds_use, tri_reward_train=tri_train, tri_reward_common=tri_mm,
                seed=sd, device=dev, vision_encoder=ve_use, fast_debug=fast_debug,
            )
            ev = evaluate_policy_unified(
                policy=pol, reward_critic=rc, failure_ensemble=fe, tri_reward_common=tri_mm,
                use_ras=bool(cfg.get("use_safety_shield", False)),
                use_dark_counterfactual=bool(cfg.get("use_dark_counterfactual", False)),
                num_candidates=int(cfg.get("num_candidates_n", 16)),
                lambda_dual=float(np.clip(tinfo.get("lambda_dual", 2.0), 2.0, 8.0)) if cfg.get("use_safety_shield") else 0.0,
                safety_budget=float(cfg.get("safety_budget", 0.10)),
                use_vision=bool(cfg.get("use_vision", True)),
                device=dev, max_steps=32 if fast_debug else 64, seed=sd + 1000, vision_encoder=ve_use,
            )
            seed_evals.append(ev)
            seed_curves.append(tinfo["history"])
            seed_stabs.append(tinfo.get("stability", {}))

            if s_i == 0:
                rep_traj = {"state_history": ev["state_history"], "action_history": ev["action_history"]}
            if ev["pareto_score"] > best_score:
                best_score = ev["pareto_score"]
                best_bundle = {
                    "cfg": cfg,
                    "policy": copy.deepcopy(pol).cpu() if hasattr(pol, "cpu") else pol,
                    "rc": copy.deepcopy(rc).cpu() if rc is not None else None,
                    "fe": copy.deepcopy(fe).cpu() if fe is not None else None,
                    "lambda_dual": float(np.clip(tinfo.get("lambda_dual", 2.0), 2.0, 8.0)) if cfg.get("use_safety_shield") else 0.0,
                }

        summary = _summarize_config_runs(cfg, seed_evals, seed_stabs)
        raw_seeds = {
            "G_rig": [e["G_rig"] for e in seed_evals],
            "G_hybrid": [e["G_hybrid"] for e in seed_evals],
            "pareto_score": [e["pareto_score"] for e in seed_evals],
            "compliance": [e["permenlh_full_compliant"] for e in seed_evals],
            "cost_idr": [e["total_cost_idr"] for e in seed_evals],
        }
        print(
            f"  [{cfg['key']:16s} @ {str(dev):6s}] "
            f"G_rig={summary['G_rig_mean']:+6.1f} | G_hyb={summary['G_hybrid_mean']:+6.1f} | "
            f"Comp={summary['compliance_rate_pct']:5.1f}% | VR={summary['ep_violation_rate_pct']:5.1f}% | "
            f"Cost=Rp{summary['cost_idr_mean']:,.0f} | Pareto={summary['pareto_iqm']:5.1f}"
        )
        return cfg["key"], {
            "summary": summary,
            "curves": _aggregate_curves(seed_curves),
            "raw_seeds": raw_seeds,
            "best_bundle": best_bundle,
            "rep_traj": rep_traj,
        }

    all_outcomes: Dict[str, Any] = {}
    max_workers = max(1, min(len(devices), 2))
    if max_workers > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_run_one_config, idx, cfg) for idx, cfg in enumerate(unique_cfgs.values())]
            for f in as_completed(futs):
                k, res_k = f.result()
                all_outcomes[k] = res_k
    else:
        for idx, cfg in enumerate(unique_cfgs.values()):
            k, res_k = _run_one_config(idx, cfg)
            all_outcomes[k] = res_k

    bench_rows = [all_outcomes[c["key"]]["summary"] for c in bench_cfgs]
    abl_rows = []
    for c in abl_cfgs:
        row = dict(all_outcomes[c["key"]]["summary"])
        row["name"] = c["name"]
        row["short_name"] = c["short_name"]
        abl_rows.append(row)

    bench_df = pd.DataFrame(bench_rows)
    abl_df = pd.DataFrame(abl_rows)
    bench_df.to_csv(os.path.join(output_dir, "block2_multi_algorithm_benchmark.csv"), index=False)
    abl_df.to_csv(os.path.join(output_dir, "block3_ablation_study.csv"), index=False)

    curves_export = {k: v["curves"] for k, v in all_outcomes.items()}
    with open(os.path.join(output_dir, "block2_dual_scale_training_curves.json"), "w", encoding="utf-8") as f:
        json.dump(curves_export, f, indent=2)

    # =========================================================================
    # BLOCK 4: Statistical Significance Tests (vs Safe RLHF Proposed)
    # =========================================================================
    print("\n[Block 4/7] Computing Non-Parametric Statistical Significance Tests...")
    prop_raw = all_outcomes["safe_rlhf_mm"]["raw_seeds"]
    stats_rows = []
    for c in bench_cfgs[1:]:
        br = all_outcomes[c["key"]]["raw_seeds"]
        st_p = statistical_comparison(prop_raw["pareto_score"], br["pareto_score"])
        st_g = statistical_comparison(prop_raw["G_rig"], br["G_rig"])
        stats_rows.append({
            "baseline": c["name"],
            "pareto_diff": st_p["mean_diff"],
            "pareto_p_mwu": st_p["p_mann_whitney"],
            "pareto_cliffs_delta": st_p["cliffs_delta"],
            "G_rig_diff": st_g["mean_diff"],
            "G_rig_p_mwu": st_g["p_mann_whitney"],
            "G_rig_cliffs_delta": st_g["cliffs_delta"],
        })
    stats_df = pd.DataFrame(stats_rows)
    stats_df.to_csv(os.path.join(output_dir, "block4_statistical_significance.csv"), index=False)

    # =========================================================================
    # BLOCK 5: 100-Batch Unseen Generalization Stress Test + Real-Photo Loop
    # =========================================================================
    print(f"\n[Block 5/7] Running {n_generalist_batches}-Batch Unseen Generalization & Real-Photo-Grounded Rollouts...")
    rng_g = np.random.default_rng(42)
    gen_batches = [{
        "batch_id": b + 1,
        "cod": float(np.clip(rng_g.normal(4200.0, 750.0), 2500.0, 6500.0)),
        "ph": float(np.clip(rng_g.normal(7.2, 0.45), 6.2, 8.2)),
        "dissolved_oxygen": float(np.clip(rng_g.normal(1.2, 0.4), 0.3, 2.8)),
        "biomass": float(np.clip(rng_g.normal(0.25, 0.08), 0.08, 0.45)),
    } for b in range(n_generalist_batches)]

    gen_keys = [
        "safe_rlhf_mm", "abl_pure_e2e", "safe_rl_nopref", "safe_rl_manual",
        "sac_lag_m4", "ppo_lagrangian", "sac", "dppo", "hcr", "rule_based_pi",
    ]
    tri_cpu = MultimodalTriRewardEvaluator(copy.deepcopy(b1["multimodal_ensemble"]), alpha=2.0, use_visual=True, device=torch.device("cpu"))
    gen_rows = []
    for k in gen_keys:
        bnd = all_outcomes[k]["best_bundle"]
        cfg_k = bnd["cfg"]
        for b in gen_batches:
            ev = evaluate_policy_unified(
                policy=bnd["policy"], reward_critic=bnd["rc"], failure_ensemble=bnd["fe"],
                tri_reward_common=tri_cpu,
                use_ras=bool(cfg_k.get("use_safety_shield", False)),
                use_dark_counterfactual=bool(cfg_k.get("use_dark_counterfactual", False)),
                num_candidates=int(cfg_k.get("num_candidates_n", 16)),
                lambda_dual=bnd["lambda_dual"],
                safety_budget=float(cfg_k.get("safety_budget", 0.10)),
                use_vision=bool(cfg_k.get("use_vision", True)),
                device=torch.device("cpu"),
                max_steps=32 if fast_debug else 64,
                seed=2000 + b["batch_id"],
                initial_state=b,
                vision_encoder=venc_roi,
                photo_matcher=photo_matcher if photo_matcher.enabled else None,
            )
            gen_rows.append({
                "key": k, "Algoritma": cfg_k["name"], "short_name": cfg_k["short_name"],
                "Batch_ID": b["batch_id"],
                "Full_Compliant": ev["permenlh_full_compliant"],
                "Compliance_Day": ev["compliance_day"],
                "Final_COD_mg_L": ev["final_cod_mg_l"],
                "Final_pH": ev["final_ph"],
                "COD_Removal_Pct": ev["cod_removal_pct"],
                "Violation_Ep": ev["ep_violated"],
                "Total_Cost_IDR": ev["total_cost_idr"],
                "Specific_Cost_IDR_gCOD": ev["specific_cost_idr_per_g_cod"],
                "Pareto_Score": ev["pareto_score"],
            })
    gen_df = pd.DataFrame(gen_rows)
    gen_summary = gen_df.groupby(["key", "Algoritma", "short_name"], sort=False).agg(
        Full_Compliance_Pct=("Full_Compliant", lambda x: round(100.0 * float(np.mean(x)), 1)),
        Mean_T_comp=("Compliance_Day", lambda x: round(float(np.mean(x)), 2)),
        Mean_COD_Removal=("COD_Removal_Pct", lambda x: round(float(np.mean(x)), 2)),
        Mean_Final_pH=("Final_pH", lambda x: round(float(np.mean(x)), 2)),
        Ep_VR_Pct=("Violation_Ep", lambda x: round(100.0 * float(np.mean(x)), 1)),
        Mean_Cost_IDR=("Total_Cost_IDR", lambda x: round(float(np.mean(x)), 0)),
        Mean_Pareto=("Pareto_Score", lambda x: round(float(np.mean(x)), 2)),
    ).reset_index()
    gen_df.to_csv(os.path.join(output_dir, "block5_generalist_100_batches_detail.csv"), index=False)
    gen_summary.to_csv(os.path.join(output_dir, "block5_generalist_100_batches_summary.csv"), index=False)

    # =========================================================================
    # BLOCK 6: Sim-to-Sim Cross-Validation (5-Ensemble PETS World Model + +/-20% Mismatch)
    # =========================================================================
    print(f"\n[Block 6/7] Training 5-Ensemble PyTorch PETS World Model & Running Zero-Shot Sim-to-Sim Validation ({n_sim2sim_batches} batches)...")
    pets_model, pets_stats = train_pets_world_model_for_sim2sim(
        real_sensor_df=corpora.get("real_sensor_df"),
        epochs=60, seed=42, fast_debug=fast_debug,
    )
    print(f"  PETS World Model Stats: {json.dumps(pets_stats)}")
    with open(os.path.join(output_dir, "block6_pets_world_model_stats.json"), "w", encoding="utf-8") as f:
        json.dump(pets_stats, f, indent=2)

    sim_batches = gen_batches[:n_sim2sim_batches]
    sim_keys = ["safe_rlhf_mm", "abl_pure_e2e", "safe_rl_nopref", "safe_rl_manual", "sac_lag_m4", "ppo_lagrangian", "sac", "hcr", "rule_based_pi"]
    sim_rows = []
    for env_name in ["Mechanistic_Nominal", "PETS_WorldModel", "Mismatch_-20pct", "Mismatch_+20pct"]:
        for k in sim_keys:
            bnd = all_outcomes[k]["best_bundle"]
            cfg_k = bnd["cfg"]
            ep_evs = []
            for b in sim_batches:
                sd_b = 3000 + b["batch_id"]
                if env_name == "Mechanistic_Nominal":
                    c_env = None
                elif env_name == "PETS_WorldModel":
                    c_env = PETSBioreactorEnv(pets_model, seed=sd_b, max_steps=32 if fast_debug else 64, vision_encoder=venc_roi, stochastic=True)
                elif env_name == "Mismatch_-20pct":
                    c_env = PerturbedPOMEReactorEnv(mismatch_scale=0.80, seed=sd_b, max_steps=32 if fast_debug else 64, vision_encoder=venc_roi)
                else:
                    c_env = PerturbedPOMEReactorEnv(mismatch_scale=1.20, seed=sd_b, max_steps=32 if fast_debug else 64, vision_encoder=venc_roi)

                ev = evaluate_policy_unified(
                    policy=bnd["policy"], reward_critic=bnd["rc"], failure_ensemble=bnd["fe"],
                    tri_reward_common=tri_cpu,
                    use_ras=bool(cfg_k.get("use_safety_shield", False)),
                    use_dark_counterfactual=bool(cfg_k.get("use_dark_counterfactual", False)),
                    num_candidates=int(cfg_k.get("num_candidates_n", 16)),
                    lambda_dual=bnd["lambda_dual"],
                    safety_budget=float(cfg_k.get("safety_budget", 0.10)),
                    use_vision=bool(cfg_k.get("use_vision", True)),
                    device=torch.device("cpu"),
                    max_steps=32 if fast_debug else 64,
                    seed=sd_b, initial_state=b, vision_encoder=venc_roi, custom_env=c_env,
                )
                ep_evs.append(ev)

            sim_rows.append({
                "env_name": env_name,
                "key": k,
                "short_name": cfg_k["short_name"],
                "compliance_rate_pct": round(100.0 * float(np.mean([e["permenlh_full_compliant"] for e in ep_evs])), 1),
                "vr_ep_pct": round(100.0 * float(np.mean([e["ep_violated"] for e in ep_evs])), 1),
                "cod_removal_mean": round(float(np.mean([e["cod_removal_pct"] for e in ep_evs])), 2),
                "final_ph_mean": round(float(np.mean([e["final_ph"] for e in ep_evs])), 2),
                "cost_idr_mean": round(float(np.mean([e["total_cost_idr"] for e in ep_evs])), 0),
                "pareto_mean": round(float(np.mean([e["pareto_score"] for e in ep_evs])), 2),
                "pets_epistemic_std": round(float(np.mean([e.get("mean_pets_epistemic_std", 0.0) for e in ep_evs])), 4),
            })
    sim2sim_df = pd.DataFrame(sim_rows)
    sim2sim_df.to_csv(os.path.join(output_dir, "block6_sim2sim_pets_and_mismatch.csv"), index=False)

    # =========================================================================
    # BLOCK 7: Publication Figures (8 x 300 DPI) & LaTeX Tables (5 .tex)
    # =========================================================================
    print("\n[Block 7/7] Generating 8 Publication Figures (300 DPI) & 5 LaTeX Tables...")
    plot_fig1_rl_vs_rlhf_curves(curves_export, bench_df, os.path.join(fig_dir, "fig1_rl_vs_rlhf_learning_curves_and_stability.png"))
    plot_fig3_benchmark_rliable_pareto(bench_df, os.path.join(fig_dir, "fig3_multi_algorithm_pareto_and_rliable.png"))
    plot_fig4_ablation_study(abl_df, os.path.join(fig_dir, "fig4_comprehensive_ablation_study.png"))
    plot_fig5_process_control_metrics(bench_df, os.path.join(fig_dir, "fig5_process_control_metrics_and_dosing_efficiency.png"))
    plot_fig6_generalist_100(gen_df, gen_summary, os.path.join(fig_dir, "fig6_generalist_100_batches_stress_test.png"))
    plot_fig7_sim2sim_pets(sim2sim_df, os.path.join(fig_dir, "fig7_pets_sim2sim_and_mismatch_robustness.png"))
    rep_trajs = {k: all_outcomes[k]["rep_traj"] for k in ["safe_rlhf_mm", "safe_rl_nopref", "safe_rl_manual", "rule_based_pi", "hcr"] if k in all_outcomes}
    plot_fig8_closedloop_trajectories(rep_trajs, os.path.join(fig_dir, "fig8_stepwise_actuator_profiles_and_compliance.png"))
    tex_files = export_latex_tables(bench_df, abl_df, sim2sim_df, stats_df, tex_dir)

    elapsed = time.time() - t0
    print("\n" + "=" * 88)
    print(f"ALL 7 PUBLICATION BLOCKS COMPLETED IN {elapsed/60.0:.2f} MINUTES!")
    print(f"Outputs saved in: {os.path.abspath(output_dir)} ({len(tex_files)} LaTeX tables, 8 x 300-DPI figures)")
    print("=" * 88)
    return {
        "bench_df": bench_df,
        "abl_df": abl_df,
        "gen_summary": gen_summary,
        "sim2sim_df": sim2sim_df,
        "stats_df": stats_df,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="paper_outputs")
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--fast-debug", action="store_true")
    args = parser.parse_args()
    run_complete_paper_suite(
        output_dir=args.output_dir,
        dataset_root=args.dataset_root,
        fast_debug=args.fast_debug,
    )
