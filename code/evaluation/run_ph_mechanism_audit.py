#!/usr/bin/env python3
"""
Mechanistic decomposition of pH corridor excursions for the five guard-trained seeds.

For every audited hour in which pH leaves the PerMenLHK corridor, this attributes the
excursion to the decision-step action that produced it, so the paper can state which
actuator drives alkaline drift instead of asserting it. Reports, over all 500 episodes:

  * count and share of hours above pH 9.0 and below pH 6.0;
  * among alkaline hours, the share produced under an extinguished LED (<= 100 lux),
    which isolates CO2 stripping from photosynthetic alkalinity;
  * among those dark alkaline hours, the share under sustained aeration (>= 4.0 h/6 h)
    and the mean commanded aeration;
  * the share coinciding with NaHCO3 or inoculum dosing, which are the competing
    alkalinity sources.
"""

import os
import sys
from collections import defaultdict

import numpy as np
import torch

CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, CODE_DIR)

from evaluation.run_rev_eval_all import build_test100_items, _load_controller, ACT_LOW, ACT_HIGH  # noqa: E402
from environment.pome_reactor_env import POMEReactorEnv  # noqa: E402
from experiments.evaluator import apply_alkalinity_guard  # noqa: E402

CKPT_DIR = os.path.join(CODE_DIR, "checkpoints", "rev_5seed")
SEEDS = [42, 102, 202, 303, 404]
DARK_LUX = 100.0
SUSTAINED_AER_H = 4.0


def audit_seed(seed: int, items) -> dict:
    loaded = _load_controller({"kind": "rev_ckpt", "ckpt": os.path.join(CKPT_DIR, f"safe_rlhf_guard_s{seed}.pt")})
    sdim = loaded["state_dim"]
    acc = defaultdict(float)
    aer_dark_high = []
    for batch_id, ep_seed, st in items:
        torch.manual_seed(ep_seed)
        np.random.seed(ep_seed)
        env = POMEReactorEnv(seed=ep_seed, max_steps=64, decision_horizon_hours=6.0)
        obs, _ = env.reset(seed=ep_seed, options={"initial_state": st})
        for _ in range(64):
            sd_curr = dict(env.current_state)
            sd_curr["biomass"] = float(env.biomass)
            s_t = torch.tensor(obs[:sdim].copy(), dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                if loaded["ras"] is not None:
                    a_t, _ = loaded["ras"].select_action(s_t, loaded["pol"], deterministic=True)
                    a_raw = a_t.cpu().numpy()
                else:
                    a_raw = loaded["pol"].sample(s_t, deterministic=True)[0].squeeze(0).cpu().numpy()
            a_raw = np.clip(a_raw, ACT_LOW, ACT_HIGH).astype(np.float32)
            a_np = apply_alkalinity_guard(a_raw, sd_curr) if loaded["guard"] else a_raw
            obs, _, term, trunc, _ = env.step(a_np)

            aer, bic, ino, _mol, led = (float(a_np[i]) for i in range(5))
            sim = getattr(env, "sim", None)
            hourly = (getattr(sim, "last_hourly_states", []) if sim is not None else []) or [env.current_state]
            for hs in hourly:
                ph = float(hs["ph"])
                acc["hours"] += 1
                if ph > 9.0:
                    acc["h_high"] += 1
                    if led <= DARK_LUX:
                        acc["h_high_dark"] += 1
                        aer_dark_high.append(aer)
                        if aer >= SUSTAINED_AER_H:
                            acc["h_high_dark_aer"] += 1
                        if bic > 0.0:
                            acc["h_high_dark_bic"] += 1
                        if ino > 0.0:
                            acc["h_high_dark_ino"] += 1
                elif ph < 6.0:
                    acc["h_low"] += 1
            if term or trunc:
                break
    acc["aer_dark_high_mean"] = float(np.mean(aer_dark_high)) if aer_dark_high else float("nan")
    return dict(acc)


def main() -> None:
    items = build_test100_items()
    tot = defaultdict(float)
    aer_means = []
    print(f"pH mechanism audit over {len(items)} batches x {len(SEEDS)} seeds\n")
    for sd in SEEDS:
        a = audit_seed(sd, items)
        for k, v in a.items():
            if k != "aer_dark_high_mean":
                tot[k] += v
        tot["h_low"] += a.get("h_low", 0.0)
        if not np.isnan(a["aer_dark_high_mean"]):
            aer_means.append(a["aer_dark_high_mean"])
        hh = a.get("h_high", 0.0)
        print(f"  seed {sd}: hours={a['hours']:.0f}  h>9={hh:.0f} ({100*hh/a['hours']:.3f}%)  "
              f"h<6={a.get('h_low', 0.0):.0f}  dark share={100*a.get('h_high_dark', 0.0)/max(1.0, hh):.1f}%  "
              f"mean aer in dark alkaline={a['aer_dark_high_mean']:.2f} h")

    hh = tot.get("h_high", 0.0)
    print("\n=== pooled over 500 episodes ===")
    print(f"  audited hours                         : {tot['hours']:.0f}")
    print(f"  hours pH > 9.0                        : {hh:.0f}  ({100*hh/tot['hours']:.3f}%)")
    print(f"  hours pH < 6.0                        : {tot.get('h_low', 0.0):.0f}  ({100*tot.get('h_low', 0.0)/tot['hours']:.3f}%)")
    if hh:
        print(f"  of alkaline hours, LED extinguished   : {100*tot.get('h_high_dark', 0.0)/hh:.1f}%")
        hd = max(1.0, tot.get("h_high_dark", 0.0))
        print(f"  of dark alkaline hours, aer >= 4 h/6h : {100*tot.get('h_high_dark_aer', 0.0)/hd:.1f}%")
        print(f"  mean commanded aeration there         : {np.mean(aer_means):.2f} h/6 h")
        print(f"  of dark alkaline hours, NaHCO3 dosed  : {100*tot.get('h_high_dark_bic', 0.0)/hd:.1f}%")
        print(f"  of dark alkaline hours, inoculum dosed: {100*tot.get('h_high_dark_ino', 0.0)/hd:.1f}%")


if __name__ == "__main__":
    main()
