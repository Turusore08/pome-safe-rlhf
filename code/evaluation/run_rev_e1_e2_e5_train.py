#!/usr/bin/env python3
"""
Revision Suite Part 1: Leak-Free 5-Seed Training for E1 (Alkalinity Guard),
E2 (5-Seed Main Evaluation), and E5 (Component Ablations on Identical 5 Seeds).

Key guarantees per review:
1. Strict zero leakage (E6 / Comment #14): excludes corrupted/truncated batches K3, K15
   AND strictly holds out real laboratory test batches K12, K14, K16 from ALL offline
   pre-training (SFT, Cal-QL, failure critic warm-start). Only the 11 in-distribution
   training batches [1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 13] (4,282 transitions) are used.
2. Five independent seeds [42, 102, 202, 303, 404] trained for every variant under the
   identical 30-episode online budget.
3. All checkpoints saved under code/checkpoints/rev_5seed/ with resumable caching.
"""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, Any, Tuple

import numpy as np
import torch

CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CKPT_DIR = os.path.join(CODE_DIR, "checkpoints", "rev_5seed")
OUT_DIR = os.path.join(CODE_DIR, "evaluation", "rev_results")
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
sys.path.insert(0, CODE_DIR)

SEEDS = [42, 102, 202, 303, 404]
TRAIN_CULTIVATION_IDS = [1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 13]
HELD_OUT_TEST_IDS = [12, 14, 16]
EXCLUDED_IDS = [3, 15]


def make_variant_params(variant: str) -> Tuple[Dict[str, Any], int]:
    """Returns (params_dict, state_dim) for each E1/E2/E5 training variant."""
    base = {
        "algorithm": "safe_rlhf",
        # Selected by the Paket A sweep over {0.10, 0.20, 0.30, 0.50, 0.80} on the SEPARATE
        # 30-batch validation set (never on the 100 canonical test batches), review comment #19.
        # Validation compliance: 28.3 / 61.7 / 80.0 / 40.0 / 59.2 percent respectively.
        "kl_beta": 0.30,
        "adaptive_kl": True,
        "target_kl": 0.08,
        "safety_budget": 0.15,
        "lambda_dual_init": 1.5,
        "eta_dual": 0.06,
        "pid_kp": 0.8,
        "pid_kd": 0.3,
        "ensemble_size_m": 4,
        "risk_agg_mode": "max",
        "num_candidates_n": 16,
        "alpha_cql": 1.0,
        "gate_threshold": 0.50,
        "cost_weight": 1.0,
        "epochs_sft": 15,
        "steps_online": 4800,  # 4800 // 160 = 30 episodes
        "decision_horizon_hours": 6.0,
        "use_vision": True,
        "domain_randomize": True,
        "pure_e2e": True,
        "modality_dropout_prob": 0.25,
        "penalize_over_aeration": True,
        "penalize_ph_margin": False,
        "actuator_mismatch_dr": False,
        "use_alkalinity_guard": True,
        "use_hurdle": True,
        "use_pid_lagrangian": True,
        "use_ras": True,
    }
    state_dim = 224

    if variant == "safe_rlhf_guard":
        pass  # Full proposed controller (with Alkalinity Guard during train & eval)
    elif variant == "safe_rlhf_noguard":
        base["use_alkalinity_guard"] = False
    elif variant == "abl_no_hurdle":
        base["use_hurdle"] = False
    elif variant == "abl_no_pid":
        base["use_pid_lagrangian"] = False
        base["lambda_dual_init"] = 0.0
        base["eta_dual"] = 0.0
        base["pid_kp"] = 0.0
        base["pid_kd"] = 0.0
    elif variant == "abl_no_overaer":
        base["penalize_over_aeration"] = False
    elif variant == "abl_no_ras":
        base["use_ras"] = False
        base["num_candidates_n"] = 1
    elif variant == "abl_no_camera":
        base["use_vision"] = False
        base["modality_dropout_prob"] = 0.0
        state_dim = 192
    elif variant == "abl_no_dropout":
        base["modality_dropout_prob"] = 0.0
    elif variant == "abl_tight_ph":
        base["penalize_ph_margin"] = True
    elif variant == "abl_act_dr":
        base["actuator_mismatch_dr"] = True
    else:
        raise ValueError(f"Unknown variant: {variant}")

    return base, state_dim


VARIANTS = [
    "safe_rlhf_guard",
    "safe_rlhf_noguard",
    "abl_no_hurdle",
    "abl_no_pid",
    "abl_no_overaer",
    "abl_no_ras",
    "abl_no_camera",
    "abl_no_dropout",
    "abl_tight_ph",
    "abl_act_dr",
]


def _train_worker(args):
    variant, seed = args
    ckpt_path = os.path.join(CKPT_DIR, f"{variant}_s{seed}.pt")
    if os.path.exists(ckpt_path):
        return variant, seed, ckpt_path, 0.0, "cached"

    torch.set_num_threads(2)
    sys.path.insert(0, CODE_DIR)
    from data.offline_dataset import assemble_offline_corpus
    from preference.train_reward import TriRewardEvaluator
    from experiments.evaluator import train_algorithm_agent

    t0 = time.time()
    dev = torch.device("cpu")
    ds_full = assemble_offline_corpus(save_path=os.path.join(CODE_DIR, "data", "d_hist.pt"), force_rebuild=False)
    ds_train = ds_full.subset_by_cultivations(TRAIN_CULTIVATION_IDS)
    assert len(ds_train) == 4282, f"Expected 4282 leak-free transitions, got {len(ds_train)}"

    tri = TriRewardEvaluator(
        ensemble_checkpoint_path=os.path.join(CODE_DIR, "checkpoints", "reward_ensemble.pt"),
        device=dev,
    )
    params, state_dim = make_variant_params(variant)

    pol, rc, fe, hist = train_algorithm_agent(
        algorithm="safe_rlhf",
        dataset=ds_train,
        params=params,
        state_dim=state_dim,
        device=dev,
        quick_mode=False,
        seed=seed,
        tri_reward=tri,
        reward_mode="hybrid",
        domain_randomize=True,
    )

    final_lam = float(hist["lambda_dual"][-1]) if hist.get("lambda_dual") else float(params["lambda_dual_init"])
    torch.save(
        {
            "variant": variant,
            "seed": seed,
            "state_dim": state_dim,
            "use_hurdle": params["use_hurdle"],
            "use_alkalinity_guard": params["use_alkalinity_guard"],
            "use_ras": params["use_ras"],
            "use_pid_lagrangian": params["use_pid_lagrangian"],
            "num_candidates_n": params["num_candidates_n"],
            "eval_lambda": float(params["lambda_dual_init"]) if params["use_pid_lagrangian"] else 0.0,
            "final_lambda": final_lam,
            "train_cultivations": TRAIN_CULTIVATION_IDS,
            "held_out_cultivations": HELD_OUT_TEST_IDS,
            "n_offline_transitions": len(ds_train),
            "policy": pol.state_dict(),
            "reward_critic": rc.state_dict(),
            "failure_ensemble": fe.state_dict(),
        },
        ckpt_path,
    )
    dt = time.time() - t0
    return variant, seed, ckpt_path, dt, "trained"


def main():
    t_all = time.time()
    jobs = [(v, s) for v in VARIANTS for s in SEEDS]
    print(f"[RevTrain] Launching {len(jobs)} leak-free 5-seed jobs (4,282 transitions; K12/K14/K16 strictly held out)...", flush=True)

    summary = []
    # 10 workers x 2 threads = 20 threads on 22-core CPU
    with ProcessPoolExecutor(max_workers=10) as ex:
        for variant, seed, ckpt_path, dt, status in ex.map(_train_worker, jobs):
            print(f"  [DONE] {variant:20s} s={seed:3d} | {status:7s} | {dt:5.1f}s | {os.path.basename(ckpt_path)}", flush=True)
            summary.append({"variant": variant, "seed": seed, "status": status, "seconds": round(dt, 2), "ckpt": ckpt_path})

    with open(os.path.join(OUT_DIR, "train_manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"elapsed_s": round(time.time() - t_all, 1), "jobs": summary}, f, indent=2)
    print(f"[RevTrain] ALL {len(jobs)} CHECKPOINTS COMPLETE in {time.time() - t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
