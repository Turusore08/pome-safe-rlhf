#!/usr/bin/env python3
"""
Kalkulator Kesepakatan Pakar Manusia vs Rubrik Sintetis (Cohen's Kappa & Raw Agreement)
=======================================================================================
Penggunaan:
  python3 code/human_validation/score_human_agreement.py rater1.csv [rater2.csv ...]
"""

import argparse
import csv
import json
import os
import numpy as np

CUR_DIR = os.path.dirname(os.path.abspath(__file__))


def cohens_kappa(y1, y2):
    assert len(y1) == len(y2) and len(y1) > 0
    n = len(y1)
    po = sum(1 for a, b in zip(y1, y2) if a == b) / n
    p1_a = sum(1 for a in y1 if a == "A") / n
    p2_a = sum(1 for b in y2 if b == "A") / n
    pe = p1_a * p2_a + (1.0 - p1_a) * (1.0 - p2_a)
    if abs(1.0 - pe) < 1e-9:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1.0 - pe)


def load_rater(path):
    ans = {}
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ch = str(r.get("human_choice", "")).strip().upper()
            if ch in ("A", "B"):
                ans[r["pair_id"].strip()] = ch
    return ans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="CSV jawaban penilai manusia (dari human_eval_tool.html atau human_eval_150_pairs.csv)")
    ap.add_argument("--key", default=os.path.join(CUR_DIR, "oracle_key_150_pairs.json"))
    args = ap.parse_args()

    with open(args.key, "r", encoding="utf-8") as f:
        oracle = json.load(f)

    raters = {}
    print("=== LAPORAN KESESUAIAN PAKAR MANUSIA VS RUBRIK SINTETIS (#48) ===\n")
    all_kappas = []
    all_agrees = []
    for fpath in args.files:
        name = os.path.basename(fpath)
        ans = load_rater(fpath)
        raters[name] = ans
        common = sorted(set(ans.keys()) & set(oracle.keys()))
        if not common:
            print(f"[{name}] Tidak ada pasangan yang terisi.")
            continue
        y_h = [ans[k] for k in common]
        y_o = [oracle[k]["oracle_choice"] for k in common]
        acc = 100.0 * sum(1 for a, b in zip(y_h, y_o) if a == b) / len(common)
        kap = cohens_kappa(y_h, y_o)
        all_agrees.append(acc)
        all_kappas.append(kap)
        print(f"Penilai '{name}' (N={len(common)}): Raw Agreement = {acc:.2f}% | Cohen's kappa = {kap:.4f}")
        for cat in ("Safety_First", "Compliance_Milestone", "Efficiency_Pareto"):
            sub = [k for k in common if oracle[k]["rule_category"] == cat]
            if sub:
                c_acc = 100.0 * sum(1 for k in sub if ans[k] == oracle[k]["oracle_choice"]) / len(sub)
                print(f"   - {cat:22s} (n={len(sub):3d}): {c_acc:.1f}%")

    if len(raters) >= 2:
        names = list(raters.keys())
        print("\n--- Inter-Rater Agreement (Antar Pakar Manusia) ---")
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                c = sorted(set(raters[names[i]]) & set(raters[names[j]]))
                if c:
                    y1 = [raters[names[i]][k] for k in c]
                    y2 = [raters[names[j]][k] for k in c]
                    acc = 100.0 * sum(1 for a, b in zip(y1, y2) if a == b) / len(c)
                    kap = cohens_kappa(y1, y2)
                    print(f"  {names[i]} vs {names[j]} (N={len(c)}): Agreement = {acc:.2f}% | Cohen's kappa = {kap:.4f}")

    if all_kappas:
        mean_k = float(np.mean(all_kappas))
        mean_a = float(np.mean(all_agrees))
        verdict = "SUBSTANTIAL/ALMOST PERFECT (>=0.80, sangat kuat untuk paper!)" if mean_k >= 0.80 else (
            "SUBSTANTIAL (0.61-0.79, layak untuk paper dengan catatan)" if mean_k >= 0.61 else "PERLU KALIBRASI RUBRIK"
        )
        print(f"\nRINGKASAN PAPER: Mean Agreement = {mean_a:.2f}% | Mean Cohen's kappa = {mean_k:.4f} -> {verdict}")


if __name__ == "__main__":
    main()
