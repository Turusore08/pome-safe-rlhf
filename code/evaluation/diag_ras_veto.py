#!/usr/bin/env python3
"""
Paket A diagnostic: measure why the retrained 5-seed controller collapses to inaction.

Hypothesis
----------
RiskAwareSelector.select_action uses `safety_budget` (0.15) as a per-candidate risk
threshold. When NO candidate satisfies conservative_risk <= 0.15 it takes the veto
branch, which ignores the reward critic entirely and executes argmin(conservative_risk),
i.e. essentially "do nothing". If the failure critic is pessimistic, every step takes
that branch and the policy never aerates.

This script rolls out a handful of evaluation batches and records, per decision step:
  - veto rate (fraction of steps that hit the argmin-risk fallback)
  - distribution of conservative_risk across the 16 candidates
  - executed aeration hours

It compares the ORIGINAL (good) checkpoint against the RETRAINED (collapsed) one.
"""

import os
import sys
import numpy as np
import torch

CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, CODE_DIR)

from models.policy_sft import HurdlePolicy
from models.critics import RewardCritic, FailureCriticEnsemble
from safety.risk_aware_selection import RiskAwareSelector
from environment.pome_reactor_env import POMEReactorEnv

N_BATCHES = 6
MAX_STEPS = 64


def load(ckpt_path, ensemble_size=4):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sdim = int(ck.get("state_dim", 224))
    pol = HurdlePolicy(state_dim=sdim, action_dim=5)
    rc = RewardCritic(state_dim=sdim, action_dim=5)
    fe = FailureCriticEnsemble(state_dim=sdim, action_dim=5, ensemble_size=ensemble_size)
    pol.load_state_dict(ck["policy"]); pol.eval()
    rc.load_state_dict(ck["reward_critic"]); rc.eval()
    fe.load_state_dict(ck["failure_ensemble"]); fe.eval()
    lam = float(ck.get("eval_lambda", 1.5))
    return pol, rc, fe, sdim, lam, ck


def probe(label, ckpt_path, safety_budget=0.15):
    pol, rc, fe, sdim, lam, ck = load(ckpt_path)
    ras = RiskAwareSelector(rc, fe, num_candidates=16, safety_budget=safety_budget,
                            default_lambda=lam, gate_threshold=0.50)
    torch.set_num_threads(4)

    veto_steps = 0
    total_steps = 0
    risk_mins, risk_meds, aer_exec, q_spreads = [], [], [], []

    for b in range(N_BATCHES):
        env = POMEReactorEnv(seed=10_000 + b, max_steps=MAX_STEPS, decision_horizon_hours=6.0)
        obs, _ = env.reset()
        for _ in range(MAX_STEPS):
            s_t = torch.tensor(np.asarray(obs[:sdim], dtype=np.float32)).unsqueeze(0)
            a_t, info = ras.select_action(s_t, pol, deterministic=False)
            total_steps += 1
            veto_steps += int(info["was_vetoed"])
            risk_mins.append(info["min_risk_in_pool"])
            risk_meds.append(info["selected_risk"])
            q_spreads.append(info["selected_q_value"])
            a_np = a_t.detach().cpu().numpy()
            aer_exec.append(float(a_np[0]))
            obs, _, term, trunc, _ = env.step(a_np)
            if term or trunc:
                break

    print(f"\n--- {label} ---")
    print(f"  checkpoint        : {os.path.basename(ckpt_path)}")
    print(f"  eval_lambda       : {lam:.2f}   final_lambda(train): {ck.get('final_lambda', 'n/a')}")
    print(f"  safety_budget     : {safety_budget}")
    print(f"  steps             : {total_steps}")
    print(f"  VETO RATE         : {100.0 * veto_steps / max(1, total_steps):5.1f}%   <-- argmin-risk fallback")
    print(f"  min risk in pool  : mean {np.mean(risk_mins):.4f} | p10 {np.percentile(risk_mins, 10):.4f} | p90 {np.percentile(risk_mins, 90):.4f}")
    print(f"  selected risk     : mean {np.mean(risk_meds):.4f}")
    print(f"  selected Q_r      : mean {np.mean(q_spreads):.3f}")
    print(f"  executed aeration : mean {np.mean(aer_exec):.2f} h / 6h-step  (total {np.sum(aer_exec):.0f} h over {N_BATCHES} batches)")
    return {
        "veto_pct": 100.0 * veto_steps / max(1, total_steps),
        "min_risk_mean": float(np.mean(risk_mins)),
        "aer_mean": float(np.mean(aer_exec)),
    }


if __name__ == "__main__":
    ck_old = os.path.join(CODE_DIR, "checkpoints", "v61_6h_s202.pt")
    ck_new = os.path.join(CODE_DIR, "checkpoints", "rev_5seed", "safe_rlhf_guard_s202.pt")

    print("=" * 78)
    print("PAKET A DIAGNOSTIC - RAS veto analysis")
    print("=" * 78)

    res = {}
    res["old"] = probe("ORIGINAL V6.1 (paper lama, 80% compliance)", ck_old)
    res["new"] = probe("RETRAINED + guard (kolaps, 15% compliance)", ck_new)

    # Sweep the per-candidate risk threshold on the collapsed checkpoint
    print("\n" + "=" * 78)
    print("Sweep: does loosening the per-candidate risk gate restore actuation?")
    print("=" * 78)
    for sb in (0.15, 0.30, 0.50, 0.80, 1.01):
        r = probe(f"RETRAINED, safety_budget={sb}", ck_new, safety_budget=sb)
        res[f"new_sb{sb}"] = r
