#!/usr/bin/env python3
"""
Paket A diagnostic #3: is the all-zero action caused by (a) the reduced 11-batch
offline corpus, (b) the SFT stage, or (c) the online SAC phase?

Checks
------
1. Action statistics of the full 14-batch corpus vs the leak-free 11-batch subset.
2. Hurdle gate probabilities of the RETRAINED policy vs the ORIGINAL V6.1 policy
   on real states drawn from the corpus.
3. A fresh SFT-only policy trained on the 11-batch subset: does SFT alone already
   collapse the gate, or does the online phase do it?
"""

import os
import sys
import numpy as np
import torch

CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, CODE_DIR)

from models.policy_sft import HurdlePolicy
from data.offline_dataset import assemble_offline_corpus

TRAIN_IDS = [1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 13]
ACT_NAMES = ["aeration_h", "nahco3_g", "inoculum_mL", "molasses_mL", "led_lux"]


def action_stats(ds, label):
    acts = []
    for i in range(len(ds)):
        acts.append(np.asarray(ds[i]["action"], dtype=np.float32))
    A = np.stack(acts)
    print(f"\n  {label}  (n={len(A)})")
    print(f"    {'lever':14s} {'mean':>10s} {'median':>10s} {'%nonzero':>10s} {'max':>10s}")
    for j, nm in enumerate(ACT_NAMES):
        col = A[:, j]
        print(f"    {nm:14s} {col.mean():10.3f} {np.median(col):10.3f} {100.0*(col > 1e-6).mean():9.1f}% {col.max():10.1f}")
    return A


def gate_probs(pol, states, label):
    with torch.no_grad():
        gl, mu, sd = pol.forward_raw(states)
        gp = torch.sigmoid(gl)
    print(f"\n  {label}")
    print(f"    {'lever':14s} {'mean P(active)':>15s} {'%steps >=0.50':>15s}")
    for j, nm in enumerate(ACT_NAMES):
        print(f"    {nm:14s} {gp[:, j].mean().item():15.4f} {100.0 * (gp[:, j] >= 0.5).float().mean().item():14.1f}%")
    return gp


if __name__ == "__main__":
    torch.set_num_threads(8)
    print("=" * 84)
    print("1. OFFLINE CORPUS ACTION STATISTICS")
    print("=" * 84)
    ds_full = assemble_offline_corpus(save_path=os.path.join(CODE_DIR, "data", "d_hist.pt"), force_rebuild=False)
    ds_sub = ds_full.subset_by_cultivations(TRAIN_IDS)
    print(f"  full corpus: {len(ds_full)} transitions | leak-free subset: {len(ds_sub)} transitions")
    action_stats(ds_full, "FULL 14-batch corpus")
    action_stats(ds_sub, f"LEAK-FREE {len(TRAIN_IDS)}-batch subset (used for retraining)")

    print("\n" + "=" * 84)
    print("2. HURDLE GATE PROBABILITIES ON REAL STATES")
    print("=" * 84)
    idx = np.linspace(0, len(ds_sub) - 1, 512).astype(int)
    S = torch.stack([torch.tensor(np.asarray(ds_sub[int(i)]["state"], dtype=np.float32)) for i in idx])

    ck_old = torch.load(os.path.join(CODE_DIR, "checkpoints", "v61_6h_s202.pt"), map_location="cpu", weights_only=False)
    pol_old = HurdlePolicy(state_dim=224, action_dim=5)
    pol_old.load_state_dict(ck_old["policy"]); pol_old.eval()
    gate_probs(pol_old, S, "ORIGINAL V6.1 s202 (works: aer 5.96 h, led 1117 lux)")

    for sd in (42, 202, 303, 404):
        p = os.path.join(CODE_DIR, "checkpoints", "rev_5seed", f"safe_rlhf_guard_s{sd}.pt")
        ck = torch.load(p, map_location="cpu", weights_only=False)
        pol = HurdlePolicy(state_dim=224, action_dim=5)
        pol.load_state_dict(ck["policy"]); pol.eval()
        gate_probs(pol, S, f"RETRAINED guard s{sd}")

    print("\n" + "=" * 84)
    print("3. SFT-ONLY ON THE 11-BATCH SUBSET (isolates SFT from the online phase)")
    print("=" * 84)
    from models.policy_sft import train_sft
    from experiments.evaluator import _SlicedOfflineDataset

    sliced = _SlicedOfflineDataset(ds_sub, state_dim=224, cost_weight=1.0)
    pi_sft = train_sft(dataset=sliced, epochs=15, state_dim=224, save_path=None, device=torch.device("cpu"))
    pi_sft.eval()
    gate_probs(pi_sft, S, "FRESH SFT on 11-batch subset (seed-free reference policy)")

    with torch.no_grad():
        a, _ = pi_sft.sample(S[:8], deterministic=True, gate_threshold=0.50)
    print("\n  Sample deterministic SFT actions (first 4 states):")
    for r in range(4):
        print("    " + "  ".join(f"{ACT_NAMES[j]}={a[r, j].item():8.2f}" for j in range(5)))
