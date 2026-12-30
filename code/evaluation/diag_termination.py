#!/usr/bin/env python3
"""
Paket A diagnostic #2: why do retrained episodes end after one decision step,
and has the failure critic ensemble collapsed to a constant?
"""

import os
import sys
import glob
import numpy as np
import torch

CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, CODE_DIR)

from models.policy_sft import HurdlePolicy
from models.critics import RewardCritic, FailureCriticEnsemble
from environment.pome_reactor_env import POMEReactorEnv


def load(ckpt_path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sdim = int(ck.get("state_dim", 224))
    pol = HurdlePolicy(state_dim=sdim, action_dim=5)
    rc = RewardCritic(state_dim=sdim, action_dim=5)
    fe = FailureCriticEnsemble(state_dim=sdim, action_dim=5, ensemble_size=4)
    pol.load_state_dict(ck["policy"]); pol.eval()
    rc.load_state_dict(ck["reward_critic"]); rc.eval()
    fe.load_state_dict(ck["failure_ensemble"]); fe.eval()
    return pol, rc, fe, sdim, ck


def failure_critic_spread(ckpt_path):
    """Feed random states x random actions; report output spread of hat_C."""
    pol, rc, fe, sdim, ck = load(ckpt_path)
    g = torch.Generator().manual_seed(0)
    s = torch.randn(512, sdim, generator=g)
    a = torch.rand(512, 5, generator=g) * torch.tensor([6.0, 5.0, 100.0, 20.0, 5000.0])
    with torch.no_grad():
        cons, allr = fe(s, a)
        q = rc(s, a)
    return {
        "risk_mean": float(cons.mean()), "risk_std": float(cons.std()),
        "risk_min": float(cons.min()), "risk_max": float(cons.max()),
        "q_mean": float(q.mean()), "q_std": float(q.std()),
    }


def rollout_trace(label, ckpt_path, n_batches=4, max_steps=64):
    pol, rc, fe, sdim, ck = load(ckpt_path)
    torch.set_num_threads(4)
    print(f"\n--- {label} ---")
    for b in range(n_batches):
        env = POMEReactorEnv(seed=10_000 + b, max_steps=max_steps, decision_horizon_hours=6.0)
        obs, _ = env.reset()
        st0 = dict(env.current_state)
        n = 0
        term = trunc = False
        info = {}
        while n < max_steps:
            s_t = torch.tensor(np.asarray(obs[:sdim], dtype=np.float32)).unsqueeze(0)
            with torch.no_grad():
                a_t, _ = pol.sample(s_t, deterministic=True, gate_threshold=0.50)
            a_np = a_t.squeeze(0).numpy()
            obs, r, term, trunc, info = env.step(a_np)
            n += 1
            if term or trunc:
                break
        st = dict(env.current_state)
        print(f"  batch {b}: steps={n:3d} term={term} trunc={trunc} | "
              f"pH {st0.get('ph', float('nan')):.2f}->{st.get('ph', float('nan')):.2f} | "
              f"COD {st0.get('cod', float('nan')):.0f}->{st.get('cod', float('nan')):.0f} | "
              f"DO {st.get('dissolved_oxygen', float('nan')):.2f} | "
              f"first_action aer={a_np[0]:.2f}h bic={a_np[1]:.2f}g ino={a_np[2]:.1f}mL mol={a_np[3]:.1f}mL led={a_np[4]:.0f}lux")
        if info:
            keys = [k for k in info if "viol" in k.lower() or "crash" in k.lower() or "term" in k.lower() or "reason" in k.lower()]
            if keys:
                print(f"           info: { {k: info[k] for k in keys} }")


if __name__ == "__main__":
    print("=" * 84)
    print("FAILURE CRITIC OUTPUT SPREAD (constant output == collapsed critic, no safety signal)")
    print("=" * 84)
    print(f"{'checkpoint':40s} {'risk_mean':>10s} {'risk_std':>10s} {'risk_max':>10s} {'q_std':>9s}")
    targets = [os.path.join(CODE_DIR, "checkpoints", "v61_6h_s202.pt")]
    targets += sorted(glob.glob(os.path.join(CODE_DIR, "checkpoints", "rev_5seed", "safe_rlhf_guard_s*.pt")))
    targets += sorted(glob.glob(os.path.join(CODE_DIR, "checkpoints", "rev_5seed", "safe_rlhf_noguard_s202.pt")))
    for t in targets:
        st = failure_critic_spread(t)
        print(f"{os.path.basename(t):40s} {st['risk_mean']:10.5f} {st['risk_std']:10.5f} {st['risk_max']:10.5f} {st['q_std']:9.3f}")

    print("\n" + "=" * 84)
    print("RAW POLICY ROLLOUT (no RAS, no guard) - why do episodes end early?")
    print("=" * 84)
    rollout_trace("ORIGINAL V6.1 s202", os.path.join(CODE_DIR, "checkpoints", "v61_6h_s202.pt"))
    rollout_trace("RETRAINED guard s202", os.path.join(CODE_DIR, "checkpoints", "rev_5seed", "safe_rlhf_guard_s202.pt"))
