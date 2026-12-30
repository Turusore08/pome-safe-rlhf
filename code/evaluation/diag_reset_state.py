#!/usr/bin/env python3
"""
Paket A diagnostic #5: does the retrained policy emit the all-zero action
specifically at the episode RESET state (fresh batch: high COD, low biomass)?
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
from experiments.evaluator import apply_alkalinity_guard

ACT = ["aer_h", "bic_g", "ino_mL", "mol_mL", "led_lux"]


def load(p):
    ck = torch.load(p, map_location="cpu", weights_only=False)
    sdim = int(ck.get("state_dim", 224))
    pol = HurdlePolicy(state_dim=sdim, action_dim=5); pol.load_state_dict(ck["policy"]); pol.eval()
    rc = RewardCritic(state_dim=sdim, action_dim=5); rc.load_state_dict(ck["reward_critic"]); rc.eval()
    fe = FailureCriticEnsemble(state_dim=sdim, action_dim=5, ensemble_size=4)
    fe.load_state_dict(ck["failure_ensemble"]); fe.eval()
    return pol, rc, fe, sdim, float(ck.get("eval_lambda", 1.5)), bool(ck.get("use_alkalinity_guard", False))


def trace(label, path, n_steps=5, use_ras=True, use_guard=True):
    pol, rc, fe, sdim, lam, guard_flag = load(path)
    ras = RiskAwareSelector(rc, fe, num_candidates=16, safety_budget=0.15,
                            default_lambda=lam, gate_threshold=0.50) if use_ras else None
    guard_on = use_guard and guard_flag
    print(f"\n--- {label}   (RAS={use_ras}, guard={guard_on}) ---")
    env = POMEReactorEnv(seed=10_000, max_steps=64, decision_horizon_hours=6.0)
    obs, _ = env.reset()
    for k in range(n_steps):
        st = dict(env.current_state); st["biomass"] = float(env.biomass)
        s_t = torch.tensor(np.asarray(obs[:sdim], dtype=np.float32)).unsqueeze(0)
        with torch.no_grad():
            if ras is not None:
                a_t, info = ras.select_action(s_t, pol, deterministic=False)
                a_np = a_t.numpy()
                vet = info["was_vetoed"]; rk = info["selected_risk"]
            else:
                a_t, _ = pol.sample(s_t, deterministic=True, gate_threshold=0.50)
                a_np = a_t.squeeze(0).numpy(); vet = False; rk = float("nan")
        raw = a_np.copy()
        if guard_on:
            a_np = apply_alkalinity_guard(a_np, st)
        print(f"  step {k}: pH={st.get('ph', float('nan')):5.2f} DO={st.get('dissolved_oxygen', float('nan')):5.2f} "
              f"COD={st.get('cod', float('nan')):7.0f} | raw_aer={raw[0]:5.2f} exec_aer={a_np[0]:5.2f} "
              f"led={a_np[4]:7.0f} bic={a_np[1]:4.2f} | veto={vet} risk={rk:.4f}")
        obs, r, term, trunc, inf = env.step(a_np)
        if term or trunc:
            print(f"    -> TERMINATED at step {k}: reason={inf.get('reason')} violation={inf.get('violation')}")
            break


if __name__ == "__main__":
    torch.set_num_threads(8)
    old = os.path.join(CODE_DIR, "checkpoints", "v61_6h_s202.pt")
    new = os.path.join(CODE_DIR, "checkpoints", "rev_5seed", "safe_rlhf_guard_s202.pt")

    print("=" * 96)
    print("RESET-STATE BEHAVIOUR")
    print("=" * 96)
    trace("ORIGINAL V6.1 s202  raw policy", old, use_ras=False, use_guard=False)
    trace("RETRAINED guard s202  raw policy", new, use_ras=False, use_guard=False)
    trace("RETRAINED guard s202  with RAS", new, use_ras=True, use_guard=False)
    trace("RETRAINED guard s202  with RAS + guard", new, use_ras=True, use_guard=True)
    trace("ORIGINAL V6.1 s202  with RAS", old, use_ras=True, use_guard=False)
