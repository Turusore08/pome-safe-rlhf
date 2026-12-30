#!/usr/bin/env python3
"""
Paket A sanity gate.

Trains the proposed controller on a small number of seeds with the repaired
three-rule safety guard (anoxia floor added) and evaluates on the first 30
canonical test batches.

PASS CONDITION (from GOAL.md): mean kWh >= 3.0 AND mean compliance >= 50%.

Checkpoints are written to code/checkpoints/paketA_gate/ so the existing
rev_5seed checkpoints are left untouched.
"""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import torch

CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
GATE_DIR = os.path.join(CODE_DIR, "checkpoints", "paketA_gate")
OUT_DIR = os.path.join(CODE_DIR, "evaluation", "rev_results")
os.makedirs(GATE_DIR, exist_ok=True)
sys.path.insert(0, CODE_DIR)

SEEDS = [int(s) for s in os.environ.get("GATE_SEEDS", "42,202").split(",")]
VARIANT = os.environ.get("GATE_VARIANT", "safe_rlhf_guard")
N_BATCHES = int(os.environ.get("GATE_BATCHES", "30"))
TAG = os.environ.get("GATE_TAG", "")

TRAIN_IDS = [1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 13]


def _train_worker(args):
    variant, seed = args
    tag = os.environ.get("GATE_TAG", "")
    ckpt_path = os.path.join(GATE_DIR, f"{variant}{tag}_s{seed}.pt")
    if os.path.exists(ckpt_path):
        return variant, seed, ckpt_path, 0.0, "cached"

    torch.set_num_threads(2)
    sys.path.insert(0, CODE_DIR)
    from data.offline_dataset import assemble_offline_corpus
    from preference.train_reward import TriRewardEvaluator
    from experiments.evaluator import train_algorithm_agent
    from evaluation.run_rev_e1_e2_e5_train import make_variant_params

    t0 = time.time()
    dev = torch.device("cpu")
    ds_full = assemble_offline_corpus(save_path=os.path.join(CODE_DIR, "data", "d_hist.pt"), force_rebuild=False)
    ds_train = ds_full.subset_by_cultivations(TRAIN_IDS)
    tri = TriRewardEvaluator(
        ensemble_checkpoint_path=os.path.join(CODE_DIR, "checkpoints", "reward_ensemble.pt"),
        device=dev,
    )
    params, state_dim = make_variant_params(variant)
    # Paket A overrides
    params["kl_beta"] = float(os.environ.get("GATE_KL_BETA", params["kl_beta"]))

    pol, rc, fe, hist = train_algorithm_agent(
        algorithm="safe_rlhf", dataset=ds_train, params=params, state_dim=state_dim,
        device=dev, quick_mode=False, seed=seed, tri_reward=tri,
        reward_mode="hybrid", domain_randomize=True,
    )
    final_lam = float(hist["lambda_dual"][-1]) if hist.get("lambda_dual") else float(params["lambda_dual_init"])
    torch.save({
        "variant": variant, "seed": seed, "state_dim": state_dim,
        "use_hurdle": params["use_hurdle"],
        "use_alkalinity_guard": params["use_alkalinity_guard"],
        "use_ras": params["use_ras"],
        "use_pid_lagrangian": params["use_pid_lagrangian"],
        "num_candidates_n": params["num_candidates_n"],
        "eval_lambda": float(params["lambda_dual_init"]) if params["use_pid_lagrangian"] else 0.0,
        "final_lambda": final_lam,
        "kl_beta": params["kl_beta"],
        "n_offline_transitions": len(ds_train),
        "policy": pol.state_dict(), "reward_critic": rc.state_dict(),
        "failure_ensemble": fe.state_dict(),
    }, ckpt_path)
    return variant, seed, ckpt_path, time.time() - t0, "trained"


def main():
    t_all = time.time()
    print(f"[Gate] variant={VARIANT} seeds={SEEDS} kl_beta={os.environ.get('GATE_KL_BETA', 'default')}", flush=True)

    jobs = [(VARIANT, s) for s in SEEDS]
    with ProcessPoolExecutor(max_workers=min(len(jobs), 6)) as ex:
        for v, s, ck, dt, st in ex.map(_train_worker, jobs):
            print(f"  [train] {v} s={s} | {st} | {dt:.1f}s", flush=True)

    from evaluation.run_rev_eval_all import build_val30_items, build_test100_items, run_eval_parallel, summarize_single_run

    # Hyperparameter selection MUST use the separate validation batches, never the
    # canonical 100 test batches (review comments #4 and #19).
    use_val = os.environ.get("GATE_SPLIT", "val30") == "val30"
    items = build_val30_items() if use_val else build_test100_items()[:N_BATCHES]
    print(f"\n[Gate] evaluating on {len(items)} {'VALIDATION' if use_val else 'TEST'} batches", flush=True)

    rows_all = {}
    for s in SEEDS:
        ck = os.path.join(GATE_DIR, f"{VARIANT}{TAG}_s{s}.pt")
        rows = run_eval_parallel({"kind": "rev_ckpt", "ckpt": ck}, items, n_workers=16)
        summ = summarize_single_run(rows)
        rows_all[s] = summ
        print(f"  seed {s:3d} | comp={summ['compliance_pct']:5.1f}% | kWh={summ['kwh']:.2f} | "
              f"cost=Rp{summ['cost_idr']:6.0f} | hVR={summ['hvr_pct']:5.2f}% | CPS={summ['cps']:5.2f}", flush=True)

    mean_comp = sum(v["compliance_pct"] for v in rows_all.values()) / len(rows_all)
    mean_kwh = sum(v["kwh"] for v in rows_all.values()) / len(rows_all)
    passed = (mean_kwh >= 3.0) and (mean_comp >= 50.0)

    print("\n" + "=" * 70)
    print(f"GATE RESULT: mean compliance {mean_comp:.1f}% (need >=50%) | mean kWh {mean_kwh:.2f} (need >=3.0)")
    print(f"  --> {'PASS' if passed else 'FAIL'}")
    print("=" * 70)

    with open(os.path.join(OUT_DIR, f"paketA_gate_result{TAG or ''}.json"), "w") as f:
        json.dump({
            "variant": VARIANT, "seeds": SEEDS, "n_batches": N_BATCHES,
            "kl_beta": os.environ.get("GATE_KL_BETA", "default"),
            "per_seed": rows_all, "mean_compliance_pct": mean_comp,
            "mean_kwh": mean_kwh, "passed": passed,
            "elapsed_s": round(time.time() - t_all, 1),
        }, f, indent=2)
    print(f"[Gate] done in {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
