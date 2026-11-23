"""
End-to-End Orchestrator for the Safe Offline-to-Online RLHF POME Control System.

Executes the full validated pipeline:
1. Real Cultivation Dataset Verification (ITS-POME K1–K16)
2. Telemetry Cleaning & ConvNeXt Vision-Sensor Corpus D_hist (224-dim)
3. (Optional / Automatic) Physics-Informed Hybrid ODE & 14-Fold LOCO Validation
4. SFT Behavioral Cloning Reference Policy Pre-training (pi_sft)
5. Residual Bradley-Terry Preference Reward Ensemble Suite (r_hybrid = r_rig + alpha * r_res, L_s ablations)
6. Direct Preference Policy Optimization (DPPO on 224-dim POMEReactorEnv space)
7. Cal-QL Critic Pre-training -> SAC-KL + FailureCriticEnsemble + Primal-Dual + RAS Online RLPD Loop
8. Edge Optimization: ONNX Export, INT8 Quantization & Latency Benchmark
9. Consolidated Multi-Episode Evaluation & Lineage Registration
"""

import os
import sys
import time
import shutil
import argparse
import numpy as np
import torch

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))
if CODE_ROOT not in sys.path:
    sys.path.insert(0, CODE_ROOT)

from config import ACTION_BOUNDS, ACTION_COLUMNS, validate_real_dataset_paths
from data.offline_dataset import assemble_offline_corpus
from training.train_sft import train_sft
from training.train_hybrid_ode_loco import run_hybrid_ode_loco
from preference.train_reward import TriRewardEvaluator, train_preference_ablation_suite
from rl.train_dppo import main as train_dppo_main
from deployment.export_onnx import export_policy
from deployment.quantize import apply_int8_quantization, compare_quantization_performance
from deployment.computational_analysis import benchmark_end_to_end_latency
from experiments.evaluator import run_full_evaluation, train_algorithm_agent
from lineage.manifest import ArtifactLineageTracker


def run_pipeline(
    skip_loco: bool = False,
    force_loco: bool = False,
    force_data: bool = False,
    sft_epochs: int = 20,
    pref_epochs: int = 15,
    dppo_epochs: int = 12,
    calql_epochs: int = 12,
    online_episodes: int = 24,
    seed: int = 42,
):
    print("=" * 72)
    print("SAFE OFFLINE-TO-ONLINE RLHF CONTROL PIPELINE (POME 2.5L Bioreactor)")
    print("=" * 72)

    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tracker = ArtifactLineageTracker()

    ckpt_dir = os.path.join(CODE_ROOT, "checkpoints")
    data_dir = os.path.join(CODE_ROOT, "data")
    deploy_dir = os.path.join(CODE_ROOT, "deployment", "models")
    eval_dir = os.path.join(CODE_ROOT, "evaluation")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(deploy_dir, exist_ok=True)
    os.makedirs(eval_dir, exist_ok=True)

    # Stage 1: Verify Real Cultivation Dataset (K1–K16)
    print("\n[Stage 1/9] Verifying Real Cultivation Dataset (ITS-POME K1–K16)...")
    validate_real_dataset_paths()
    print("✓ Real cultivation dataset found.")

    # Stage 2: Load or Assemble D_hist (224-dim multimodal offline corpus)
    d_hist_path = os.path.join(data_dir, "d_hist.pt")
    print(f"\n[Stage 2/9] Loading/Assembling 224-dim Corpus D_hist ({d_hist_path})...")
    d_hist = assemble_offline_corpus(save_path=d_hist_path, force_rebuild=force_data) if force_data else assemble_offline_corpus(save_path=d_hist_path)

    # Stage 3: Hybrid ODE & 14-Fold LOCO (run if requested or CSV missing)
    loco_csv = os.path.join(eval_dir, "hybrid_ode_loco.csv")
    if not skip_loco and (force_loco or not os.path.exists(loco_csv)):
        print("\n[Stage 3/9] Physics-Informed Hybrid ODE & 14-Fold LOCO Validation...")
        run_hybrid_ode_loco(epochs=60, force_rerun=force_loco)
    else:
        print(f"\n[Stage 3/9] Skipping HybridODE LOCO (skip_loco={skip_loco}, csv_exists={os.path.exists(loco_csv)}).")

    # Stage 4: Pre-train Hurdle SFT Reference Policy (pi_sft)
    sft_path = os.path.join(ckpt_dir, "sft_policy.pt")
    print(f"\n[Stage 4/9] Pre-training Reference HurdlePolicy pi_sft ({sft_epochs} epochs)...")
    pi_sft = train_sft(dataset=d_hist, epochs=sft_epochs, state_dim=224, action_dim=5, save_path=sft_path, device=device)

    # Stage 5: Preference-Based Residual Reward Modeling (r_hybrid = r_rig + alpha * r_res)
    print(f"\n[Stage 5/9] Training Residual Bradley-Terry Reward Ensemble Suite (L_s in {{4, 8, 20, comb}})...")
    pref_results = train_preference_ablation_suite(
        transitions_csv=os.path.join(data_dir, "synthetic_pome_transitions.csv"),
        save_dir=ckpt_dir,
        epochs=pref_epochs,
        num_pairs_per_horizon=800,
        seed=seed,
    )
    comb_ckpt = os.path.join(ckpt_dir, "reward_ensemble_Ls_comb.pt")
    reward_ckpt = os.path.join(ckpt_dir, "reward_ensemble.pt")
    shutil.copy2(comb_ckpt, reward_ckpt)
    shutil.copy2(
        os.path.join(ckpt_dir, "preference_dataset_Ls_comb.pt"),
        os.path.join(data_dir, "preference_dataset.pt"),
    )
    print(f"✓ Synced primary preference reward ensemble to {reward_ckpt}")

    # Stage 6: Direct Preference Policy Optimization (DPPO in 224-dim env space)
    print(f"\n[Stage 6/9] Training Direct Preference Policy Optimization (DPPO, {dppo_epochs} epochs)...")
    dppo_path = train_dppo_main(epochs=dppo_epochs, num_pairs=600, segment_length=8, seed=seed)

    # Stage 7: Cal-QL Offline Pre-training -> SAC-KL + FailureEnsemble + Primal-Dual Online RLPD Loop
    print(f"\n[Stage 7/9] Cal-QL Critic ({calql_epochs} epochs) & SAC-KL Safe RLPD ({online_episodes} episodes)...")
    tri_reward = TriRewardEvaluator(ensemble_checkpoint_path=reward_ckpt, alpha=None, device=device)
    steps_online = max(3840, int(online_episodes) * 200)
    safe_params = {
        "epochs_sft": sft_epochs,
        "kl_beta": 0.01,
        "adaptive_kl": True,
        "target_kl": 6.0,
        "safety_budget": 0.10,
        "lambda_dual_init": 2.0,
        "eta_dual": 0.50,
        "ensemble_size_m": 4,
        "num_candidates_n": 16,
        "alpha_cql": 1.0,
        "steps_online": steps_online,
        "domain_randomize": True,
    }

    print("  -> Training Safe RLHF (Proposed, r_hybrid = r_rig + alpha * r_pref)...")
    safe_actor, safe_q, safe_f, safe_hist = train_algorithm_agent(
        algorithm="safe_rlhf",
        dataset=d_hist,
        params=safe_params,
        state_dim=224,
        device=device,
        quick_mode=False,
        seed=seed,
        tri_reward=tri_reward,
        reward_mode="hybrid",
        domain_randomize=True,
    )
    lam_safe = float(safe_hist["lambda_dual"][-1]) if safe_hist.get("lambda_dual") else 2.0
    if safe_hist.get("iterations"):
        print(
            f"     Safe RLHF final logged ep={safe_hist['iterations'][-1]} | "
            f"Return={safe_hist['return_mean'][-1]:+.1f} | Viol={safe_hist['violations'][-1]:.1f}% | lambda={lam_safe:.3f}"
        )

    safe_policy_path = os.path.join(ckpt_dir, "safe_rlhf_policy.pt")
    safe_q_path = os.path.join(ckpt_dir, "safe_rlhf_reward_critic.pt")
    safe_f_path = os.path.join(ckpt_dir, "safe_rlhf_failure_ensemble.pt")

    torch.save({"model_state_dict": safe_actor.state_dict(), "lambda_dual": lam_safe}, safe_policy_path)
    torch.save({"model_state_dict": safe_q.state_dict()}, safe_q_path)
    torch.save({"model_state_dict": safe_f.state_dict()}, safe_f_path)
    print(f"✓ Saved Safe RLHF artifacts: {safe_policy_path}, {safe_q_path}, {safe_f_path}")

    print("  -> Training matched No-Preference ablation (Safe RLHF r_rig Only)...")
    nopref_actor, nopref_q, nopref_f, nopref_hist = train_algorithm_agent(
        algorithm="safe_rlhf",
        dataset=d_hist,
        params=safe_params,
        state_dim=224,
        device=device,
        quick_mode=False,
        seed=seed,
        tri_reward=None,
        reward_mode="rig",
        domain_randomize=True,
    )
    lam_nopref = float(nopref_hist["lambda_dual"][-1]) if nopref_hist.get("lambda_dual") else 2.0
    nopref_policy_path = os.path.join(ckpt_dir, "safe_rlhf_nopref_policy.pt")
    nopref_q_path = os.path.join(ckpt_dir, "safe_rlhf_nopref_reward_critic.pt")
    nopref_f_path = os.path.join(ckpt_dir, "safe_rlhf_nopref_failure_ensemble.pt")
    torch.save({"model_state_dict": nopref_actor.state_dict(), "lambda_dual": lam_nopref}, nopref_policy_path)
    torch.save({"model_state_dict": nopref_q.state_dict()}, nopref_q_path)
    torch.save({"model_state_dict": nopref_f.state_dict()}, nopref_f_path)
    print(f"✓ Saved No-Pref ablation artifacts: {nopref_policy_path}")

    # Stage 8: Edge Deployment Optimization (ONNX, INT8 & Latency)
    print("\n[Stage 8/9] Exporting ONNX Runtime Graph, INT8 Quantization & Edge Benchmark...")
    onnx_path = export_policy(safe_actor, output_path=os.path.join(deploy_dir, "policy_edge.onnx"))
    q_policy = apply_int8_quantization(safe_actor, save_path=os.path.join(deploy_dir, "policy_quantized_int8.pt"))
    compare_quantization_performance(safe_actor, q_policy, num_samples=50)
    latency_stats = benchmark_end_to_end_latency(num_cycles=200)

    # Stage 9: Consolidated Multi-Episode Evaluation
    print("\n[Stage 9/9] Evaluating Full Safe RLHF Controller Against HCR K8 Baseline...")
    eval_stats = run_full_evaluation(
        policy_path=safe_policy_path,
        reward_critic_path=safe_q_path,
        failure_ensemble_path=safe_f_path,
        num_eval_episodes=5,
        output_dir=eval_dir,
    )

    tracker.register_run(
        run_id=f"run_pome_{int(time.time())}",
        stage="complete_pipeline",
        parameters={"state_dim": 224, "action_dim": 5, "candidates": 16, "reactor_volume_l": 2.5},
        artifacts={
            "sft_policy": sft_path,
            "reward_ensemble": reward_ckpt,
            "dppo_policy": dppo_path,
            "safe_rlhf_policy": safe_policy_path,
            "safe_rlhf_reward_critic": safe_q_path,
            "safe_rlhf_failure_ensemble": safe_f_path,
            "onnx_model": onnx_path,
            "evaluation_report": os.path.join(eval_dir, "report.md"),
        },
        metrics={**eval_stats, "mean_latency_ms": float(latency_stats["mean_latency_ms"])},
    )

    elapsed = time.time() - t0
    print("\n" + "=" * 72)
    print(f"PIPELINE COMPLETED SUCCESSFULLY IN {elapsed:.1f} SECONDS!")
    print(f"COD Removal: {eval_stats['cod_removal_pct']:.2f}% | Cost: IDR {eval_stats['total_cost_idr']:,.0f} | VR: {eval_stats['violation_rate']*100:.1f}%")
    print("=" * 72)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Safe Offline-to-Online RLHF POME Pipeline")
    parser.add_argument("--skip-loco", action="store_true", help="Skip 14-fold HybridODE LOCO training")
    parser.add_argument("--force-loco", action="store_true", help="Force re-running HybridODE LOCO")
    parser.add_argument("--force-data", action="store_true", help="Force rebuilding D_hist corpus")
    args = parser.parse_args()
    run_pipeline(skip_loco=args.skip_loco, force_loco=args.force_loco, force_data=args.force_data)
