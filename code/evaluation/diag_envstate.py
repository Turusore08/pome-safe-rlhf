#!/usr/bin/env python3
"""
Paket A diagnostic #4: the retrained policy has healthy gate probabilities on
CORPUS states but emits the all-zero action on ENVIRONMENT states.

Compare gate probability AND continuous magnitude head on both state sources,
for the original V6.1 policy and the retrained ones.
"""

import os
import sys
import numpy as np
import torch

CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, CODE_DIR)

from models.policy_sft import HurdlePolicy
from data.offline_dataset import assemble_offline_corpus
from environment.pome_reactor_env import POMEReactorEnv

TRAIN_IDS = [1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 13]
ACT = ["aer_h", "bic_g", "ino_mL", "mol_mL", "led_lux"]


def load_pol(p):
    ck = torch.load(p, map_location="cpu", weights_only=False)
    pol = HurdlePolicy(state_dim=int(ck.get("state_dim", 224)), action_dim=5)
    pol.load_state_dict(ck["policy"]); pol.eval()
    return pol


def env_states(n=256):
    S = []
    for b in range(8):
        env = POMEReactorEnv(seed=10_000 + b, max_steps=64, decision_horizon_hours=6.0)
        obs, _ = env.reset()
        # drive with a sane fixed action so we visit a realistic trajectory
        for _ in range(n // 8):
            S.append(np.asarray(obs[:224], dtype=np.float32))
            obs, _, term, trunc, _ = env.step(np.array([5.0, 0.0, 0.0, 0.0, 1200.0], dtype=np.float32))
            if term or trunc:
                break
    return torch.tensor(np.stack(S))


def report(pol, S, label):
    with torch.no_grad():
        gl, mu, sd_ = pol.forward_raw(S)
        gp = torch.sigmoid(gl)
        a_det, _ = pol.sample(S, deterministic=True, gate_threshold=0.50)
    print(f"\n  {label}")
    print(f"    {'lever':8s} {'P(active)':>10s} {'%gate>=.5':>10s} {'mu_logit':>10s} {'a_det mean':>12s} {'a_det max':>10s}")
    for j, nm in enumerate(ACT):
        print(f"    {nm:8s} {gp[:, j].mean():10.4f} {100.0*(gp[:, j] >= .5).float().mean():9.1f}% "
              f"{mu[:, j].mean():10.3f} {a_det[:, j].mean():12.3f} {a_det[:, j].max():10.1f}")


if __name__ == "__main__":
    torch.set_num_threads(8)
    ds = assemble_offline_corpus(save_path=os.path.join(CODE_DIR, "data", "d_hist.pt"), force_rebuild=False)
    ds_sub = ds.subset_by_cultivations(TRAIN_IDS)
    idx = np.linspace(0, len(ds_sub) - 1, 256).astype(int)
    S_corpus = torch.stack([torch.tensor(np.asarray(ds_sub[int(i)]["state"], dtype=np.float32)) for i in idx])
    S_env = env_states(256)

    print("=" * 92)
    print("STATE DISTRIBUTION: corpus vs environment")
    print("=" * 92)
    print(f"  corpus states : n={len(S_corpus)} mean={S_corpus.mean():8.4f} std={S_corpus.std():8.4f} "
          f"min={S_corpus.min():9.3f} max={S_corpus.max():9.3f}")
    print(f"  env states    : n={len(S_env)} mean={S_env.mean():8.4f} std={S_env.std():8.4f} "
          f"min={S_env.min():9.3f} max={S_env.max():9.3f}")
    # per-block comparison (sensor block 0:192, vision block 192:224)
    print(f"  sensor block  : corpus mean={S_corpus[:, :192].mean():8.4f} std={S_corpus[:, :192].std():7.4f} | "
          f"env mean={S_env[:, :192].mean():8.4f} std={S_env[:, :192].std():7.4f}")
    print(f"  vision block  : corpus mean={S_corpus[:, 192:].mean():8.4f} std={S_corpus[:, 192:].std():7.4f} | "
          f"env mean={S_env[:, 192:].mean():8.4f} std={S_env[:, 192:].std():7.4f}")

    for name, path in [
        ("ORIGINAL V6.1 s202", os.path.join(CODE_DIR, "checkpoints", "v61_6h_s202.pt")),
        ("RETRAINED guard s202", os.path.join(CODE_DIR, "checkpoints", "rev_5seed", "safe_rlhf_guard_s202.pt")),
        ("RETRAINED guard s42", os.path.join(CODE_DIR, "checkpoints", "rev_5seed", "safe_rlhf_guard_s42.pt")),
    ]:
        pol = load_pol(path)
        print("\n" + "=" * 92)
        print(name)
        print("=" * 92)
        report(pol, S_corpus, "on CORPUS states")
        report(pol, S_env, "on ENVIRONMENT states")
