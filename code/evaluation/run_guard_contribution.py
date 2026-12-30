#!/usr/bin/env python3
"""
E1 guard-attribution control: how much of the compliance is the safety guard, and how much
is the learned policy?

The guard mirrors bounds already present in the PI / PI-FF baselines, including (since the
third guard revision) PI's proportional DO-tracking demand. That makes it a non-trivial
controller in its own right, so a reviewer is entitled to ask whether the RL policy
contributes anything beyond it. This script answers that directly by applying the identical
guard on top of policies that carry no learned content:

  * guard + zero policy    -- commands nothing; only the guard acts.
  * guard + random policy  -- uniform actuator noise under the guard (3 seeds).
  * zero policy, no guard  -- lower-bound sanity check.

Compared against the trained Safe RLHF checkpoints under the same guard, the gap is the
measured contribution of the learned policy. All runs use the identical 100 canonical test
batches and the identical deterministic auditing as run_rev_eval_all.py.
"""

import os
import sys

import numpy as np

CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, CODE_DIR)

from evaluation.run_rev_eval_all import (  # noqa: E402
    build_test100_items,
    run_eval_parallel,
    summarize_single_run,
)

CKPT_DIR = os.path.join(CODE_DIR, "checkpoints", "rev_5seed")
SEEDS = [42, 102, 202, 303, 404]
N_WORKERS = int(os.environ.get("GC_WORKERS", "16"))


def _row(label: str, summary: dict) -> str:
    return (
        f"{label:<34} {summary['compliance_pct']:7.1f} {summary['kwh']:6.2f} "
        f"{summary['cost_idr']:8.0f} {summary['hvr_pct']:7.2f} "
        f"{summary['cod_rem_pct']:7.2f} {summary['guard_rate_pct']:7.1f} {summary['cps']:7.2f}"
    )


def main() -> None:
    items = build_test100_items()
    print(f"E1 guard attribution -- {len(items)} canonical test batches, {N_WORKERS} workers\n")
    header = (
        f"{'controller':<34} {'comp%':>7} {'kWh':>6} {'cost':>8} {'hVR%':>7} {'CODrm%':>7}"
        f" {'grd%':>7} {'CPS':>7}"
    )
    print(header)
    print("-" * len(header))

    # 1. Guard alone, no learned content at all.
    s_zero_guard = summarize_single_run(
        run_eval_parallel({"kind": "null_policy", "mode": "zero", "override_guard": True},
                          items, n_workers=N_WORKERS)
    )
    print(_row("guard + zero policy", s_zero_guard))

    # 2. Guard on uniform actuator noise, three seeds.
    rand_comp = []
    for sd in (0, 1, 2):
        s = summarize_single_run(
            run_eval_parallel({"kind": "null_policy", "mode": "random", "seed": sd,
                               "override_guard": True}, items, n_workers=N_WORKERS)
        )
        rand_comp.append(s["compliance_pct"])
        print(_row(f"guard + random policy (seed {sd})", s))

    # 3. Lower-bound sanity check: no guard, no policy.
    s_zero_bare = summarize_single_run(
        run_eval_parallel({"kind": "null_policy", "mode": "zero", "override_guard": False},
                          items, n_workers=N_WORKERS)
    )
    print(_row("zero policy, no guard", s_zero_bare))

    # 4. The trained policy under the same guard.
    print("-" * len(header))
    trained = []
    for sd in SEEDS:
        ck = os.path.join(CKPT_DIR, f"safe_rlhf_guard_s{sd}.pt")
        if not os.path.exists(ck):
            print(f"  (missing checkpoint for seed {sd}: {ck})")
            continue
        s = summarize_single_run(
            run_eval_parallel({"kind": "rev_ckpt", "ckpt": ck}, items, n_workers=N_WORKERS)
        )
        trained.append(s["compliance_pct"])
        print(_row(f"Safe RLHF + guard (seed {sd})", s))

    print("-" * len(header))
    if trained:
        print(
            f"trained policy + guard : {np.mean(trained):.1f}% +- {np.std(trained):.1f} "
            f"(n={len(trained)} seeds)"
        )
    print(f"guard alone (zero pol) : {s_zero_guard['compliance_pct']:.1f}%")
    print(f"guard + random policy  : {np.mean(rand_comp):.1f}% +- {np.std(rand_comp):.1f}")
    print(f"no guard, no policy    : {s_zero_bare['compliance_pct']:.1f}%")
    if trained:
        print(
            f"\n=> contribution attributable to the learned policy: "
            f"{np.mean(trained) - s_zero_guard['compliance_pct']:+.1f} percentage points "
            f"over the guard acting alone."
        )


if __name__ == "__main__":
    main()
