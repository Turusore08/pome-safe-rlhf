#!/usr/bin/env python3
"""
Generate 3 Publication-Ready Figures (300 DPI PNG + Vector PDF)
===============================================================
Addresses Reviewer Comments #37, #40, #60 using verified 3-seed & official audit CSVs:
  1. fig1_npref_3seed_ablation      : 3-Seed Preference Query Efficiency (Sensor-Only vs Multimodal)
  2. fig2_camera_blackout_robustness: Camera Degradation & Blackout Resilience (Pre-V6 vs V6.1 vs Fallback)
  3. fig3_v5_v6_vs_pi_comprehensive : V5 -> V6.1 -> V6.2 -> V6.3 vs Rule-Based PI (100-Batch, Cost, PETS, Mismatch)
"""

import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EVAL_DIR = os.path.join(CODE_DIR, "evaluation")
FIG_DIR = os.path.join(EVAL_DIR, "paper_figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
})

# Colorblind-safe Okabe-Ito inspired palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_TEAL = "#009E73"
C_PURPLE = "#CC79A7"
C_YELLOW = "#E69F00"
C_GRAY = "#595959"
C_NAVY = "#1E3A5F"


def read_csv(name):
    with open(os.path.join(EVAL_DIR, name), "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def make_fig1():
    rows = read_csv("opsi_b_npref_3seed.csv")
    so = [r for r in rows if "Sensor-Only" in r["modality"]]
    mm = [r for r in rows if "Multimodal" in r["modality"]]

    x = np.array([int(r["n_pref"]) for r in so])
    so_acc = np.array([float(r["acc_mean"]) for r in so])
    so_acc_s = np.array([float(r["acc_std"]) for r in so])
    mm_acc = np.array([float(r["acc_mean"]) for r in mm])
    mm_acc_s = np.array([float(r["acc_std"]) for r in mm])

    so_nll = np.array([float(r["nll_mean"]) for r in so])
    so_nll_s = np.array([float(r["nll_std"]) for r in so])
    mm_nll = np.array([float(r["nll_mean"]) for r in mm])
    mm_nll_s = np.array([float(r["nll_std"]) for r in mm])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    ax1.errorbar(x, so_acc, yerr=so_acc_s, fmt="-o", color=C_BLUE, lw=2.2, capsize=4, label="Sensor-Only RewardNet (10d)")
    ax1.errorbar(x, mm_acc, yerr=mm_acc_s, fmt="-s", color=C_ORANGE, lw=2.2, capsize=4, label="Multimodal RewardNet (10d+32d Vis)")
    ax1.fill_between(x, so_acc - so_acc_s, so_acc + so_acc_s, color=C_BLUE, alpha=0.12)
    ax1.fill_between(x, mm_acc - mm_acc_s, mm_acc + mm_acc_s, color=C_ORANGE, alpha=0.12)
    for xi, yi in zip(x, so_acc):
        ax1.annotate(f"{yi:.1f}%", (xi, yi), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color=C_BLUE)
    for xi, yi in zip(x, mm_acc):
        ax1.annotate(f"{yi:.1f}%", (xi, yi), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5, color=C_ORANGE)
    ax1.set_title("(A) Pairwise Ranking Accuracy (3-Seed Mean ± SD)")
    ax1.set_xlabel("Number of Preference Pairs ($N_{pref}$)")
    ax1.set_ylabel("Held-out Validation Accuracy (%)")
    ax1.set_xticks(x)
    ax1.set_ylim(82, 99.5)
    ax1.legend(loc="lower right")

    ax2.errorbar(x, so_nll, yerr=so_nll_s, fmt="-o", color=C_BLUE, lw=2.2, capsize=4, label="Sensor-Only RewardNet (10d)")
    ax2.errorbar(x, mm_nll, yerr=mm_nll_s, fmt="-s", color=C_ORANGE, lw=2.2, capsize=4, label="Multimodal RewardNet (10d+32d Vis)")
    ax2.fill_between(x, so_nll - so_nll_s, so_nll + so_nll_s, color=C_BLUE, alpha=0.12)
    ax2.fill_between(x, mm_nll - mm_nll_s, mm_nll + mm_nll_s, color=C_ORANGE, alpha=0.12)
    ax2.set_title("(B) Bradley-Terry Negative Log-Likelihood (Lower is Better)")
    ax2.set_xlabel("Number of Preference Pairs ($N_{pref}$)")
    ax2.set_ylabel("Validation Bradley-Terry NLL")
    ax2.set_xticks(x)
    ax2.set_ylim(0.05, 0.56)
    ax2.legend(loc="upper right")

    fig.suptitle("Preference Query Efficiency Ablation Across 3 Independent Seeds (Seeds 42, 102, 202)", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig1_npref_3seed_ablation.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2():
    vis_old = read_csv("opsi_b_vision_robustness_3seed.csv")
    v61_off = read_csv("v6_1_official_audit_results.csv")
    v61_raw = read_csv("v6_1_experiment_results.csv")

    # Extract Pre-V6 (no modality dropout) vs V6.1 (25% modality dropout)
    def find_row(rows, substr, col):
        for r in rows:
            if substr in r.get("scenario", r.get("model", "")):
                return float(r[col])
        return 0.0

    labels = ["Clean\nVision", "Mild Noise\n(σ=0.25)", "Heavy Noise\n(σ=1.00)", "Total Blackout\n(100% Zeroed)"]
    pre_cod = [
        find_row(vis_old, "Clean Vision", "cod_removal_mean"),
        find_row(vis_old, "Mild Noise", "cod_removal_mean"),
        find_row(vis_old, "Heavy Noise", "cod_removal_mean"),
        find_row(vis_old, "Blackout", "cod_removal_mean"),
    ]
    pre_vr = [
        find_row(vis_old, "Clean Vision", "hourly_vr_mean"),
        find_row(vis_old, "Mild Noise", "hourly_vr_mean"),
        find_row(vis_old, "Heavy Noise", "hourly_vr_mean"),
        find_row(vis_old, "Blackout", "hourly_vr_mean"),
    ]
    v61_cod = [
        find_row(v61_raw, "Clean Vision", "cod_rem_mean"),
        find_row(v61_raw, "Mild Noise", "cod_rem_mean"),
        find_row(v61_raw, "Heavy Noise", "cod_rem_mean"),
        find_row(v61_off, "Camera Blackout", "cod_rem_mean"),
    ]
    v61_vr = [
        find_row(v61_raw, "Clean Vision", "hourly_vr_mean"),
        find_row(v61_raw, "Mild Noise", "hourly_vr_mean"),
        find_row(v61_raw, "Heavy Noise", "hourly_vr_mean"),
        find_row(v61_off, "Camera Blackout", "hourly_vr_mean"),
    ]
    fb_cod = find_row(vis_old, "Sensor-Only Fallback", "cod_removal_mean")

    x = np.arange(len(labels))
    w = 0.34
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5))

    b1 = ax1.bar(x - w/2, pre_cod, w, color=C_ORANGE, alpha=0.88, label="Pre-V6 Vision 224d (No Dropout)")
    b2 = ax1.bar(x + w/2, v61_cod, w, color=C_TEAL, alpha=0.92, label="V6.1 Vision 224d (25% Modality Dropout)")
    ax1.axhline(fb_cod, color=C_NAVY, ls="--", lw=1.6, label=f"Sensor-Only Fallback 192d ({fb_cod:.1f}%)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width()/2, h), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8.5, fontweight="bold")
    ax1.set_title("(A) COD Removal Under Camera Failure Modes")
    ax1.set_ylabel("COD Removal (%) — Higher is Better")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 112)
    ax1.legend(loc="lower left", fontsize=8.5)

    b3 = ax2.bar(x - w/2, pre_vr, w, color=C_ORANGE, alpha=0.88, label="Pre-V6 Vision 224d (No Dropout)")
    b4 = ax2.bar(x + w/2, v61_vr, w, color=C_TEAL, alpha=0.92, label="V6.1 Vision 224d (25% Modality Dropout)")
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width()/2, h), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8.5, fontweight="bold")
    ax2.set_title("(B) Hourly Safety Violation Rate Under Camera Failure")
    ax2.set_ylabel("Hourly Violation Rate (%) — Lower is Better")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, 84)
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.suptitle("Camera Degradation & Total Blackout Resilience (3-Seed Verification)", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig2_camera_blackout_robustness.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3():
    v61_off = read_csv("v6_1_official_audit_results.csv")
    v62_off = read_csv("v6_2_official_audit_results.csv")
    v63_off = read_csv("v6_3_official_audit_results.csv")
    sim_v6 = read_csv("v6_sim2sim_pets_mismatch_results.csv")
    sim_v63 = read_csv("v6_3_sim2sim_results.csv")

    def get_val(rows, bench, m_sub, col):
        for r in rows:
            if r["benchmark"] == bench and m_sub in r["model"]:
                return float(r[col])
        return 0.0

    # Panel A & B: 100-Batch Block 5 Compliance & Cost
    models_ab = ["V5 MM\n(Heuristics)", "V5 Pure\nE2E", "V6.2\n(pH Margin)", "V6.3\n(Act. DR)", "V6.1\n(Proposed)", "Rule-Based\nPI (Ref)"]
    comp_100 = [
        4.0,
        61.0,
        get_val(v62_off, "3_Block5_100Batch", "V6.2", "compliance_pct"),
        get_val(v63_off, "3_Block5_100Batch", "V6.3", "compliance_pct"),
        get_val(v61_off, "3_Block5_100Batch", "V6.1", "compliance_pct"),
        get_val(v61_off, "3_Block5_100Batch", "Rule-Based PI", "compliance_pct"),
    ]
    cost_100 = [
        10106.0,
        8423.0,
        get_val(v62_off, "3_Block5_100Batch", "V6.2", "cost_mean"),
        get_val(v63_off, "3_Block5_100Batch", "V6.3", "cost_mean"),
        get_val(v61_off, "3_Block5_100Batch", "V6.1", "cost_mean"),
        get_val(v61_off, "3_Block5_100Batch", "Rule-Based PI", "cost_mean"),
    ]
    colors_ab = [C_GRAY, C_BLUE, C_PURPLE, C_YELLOW, C_TEAL, C_NAVY]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6))
    ax1, ax2, ax3, ax4 = axes.flat

    x_ab = np.arange(len(models_ab))
    bars1 = ax1.bar(x_ab, comp_100, color=colors_ab, alpha=0.9)
    for b in bars1:
        h = b.get_height()
        ax1.annotate(f"{h:.1f}%", (b.get_x() + b.get_width()/2, h), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8.5, fontweight="bold")
    ax1.set_title("(A) 100-Batch Unseen Generalization Compliance (Block 5)")
    ax1.set_ylabel("Full PerMenLH Compliance (%)")
    ax1.set_xticks(x_ab)
    ax1.set_xticklabels(models_ab, fontsize=8.5)
    ax1.set_ylim(0, 108)

    bars2 = ax2.bar(x_ab, cost_100, color=colors_ab, alpha=0.9)
    ax2.axhline(cost_100[-1], color=C_NAVY, ls="--", lw=1.2, alpha=0.7)
    for b in bars2:
        h = b.get_height()
        ax2.annotate(f"Rp {h:,.0f}".replace(",", "."), (b.get_x() + b.get_width()/2, h), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8, fontweight="bold")
    ax2.set_title("(B) Mean Batch Operating Cost on 100 Batches (Lower is Better)")
    ax2.set_ylabel("Operating Cost (IDR / Batch)")
    ax2.set_xticks(x_ab)
    ax2.set_xticklabels(models_ab, fontsize=8.5)
    ax2.set_ylim(0, 11800)

    # Panel C: PETS Sim-to-Sim & Day-3 Shock Compliance
    sc_c = ["PETS World Model\n(Zero-Shot Sim2Sim)", "Day-3 Sudden Shock\n(COD +1500, pH +0.9)"]
    v61_c = [
        get_val(sim_v6, "PETS_WorldModel", "V6.1", "compliance_pct"),
        get_val(v61_off, "4_Day3_Shock_30Batch", "V6.1", "compliance_pct"),
    ]
    v63_c = [
        get_val(sim_v63, "PETS_WorldModel", "V6.3", "compliance_pct"),
        get_val(v63_off, "4_Day3_Shock_30Batch", "V6.3", "compliance_pct"),
    ]
    pi_c = [
        get_val(sim_v6, "PETS_WorldModel", "Rule-Based PI", "compliance_pct"),
        get_val(v61_off, "4_Day3_Shock_30Batch", "Rule-Based PI", "compliance_pct"),
    ]
    xc = np.arange(len(sc_c))
    wc = 0.25
    for offs, vals, col, lab in [
        (-wc, v61_c, C_TEAL, "V6.1 Safe RLHF (Proposed)"),
        (0, v63_c, C_YELLOW, "V6.3 (Over-Randomized DR)"),
        (wc, pi_c, C_NAVY, "Rule-Based PI (Ref)"),
    ]:
        bs = ax3.bar(xc + offs, vals, wc, color=col, alpha=0.92, label=lab)
        for b in bs:
            h = b.get_height()
            ax3.annotate(f"{h:.1f}%", (b.get_x() + b.get_width()/2, h), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8.5, fontweight="bold")
    ax3.set_title("(C) Zero-Shot PETS Sim-to-Sim & Day-3 Shock Compliance")
    ax3.set_ylabel("Full Compliance (%)")
    ax3.set_xticks(xc)
    ax3.set_xticklabels(sc_c)
    ax3.set_ylim(0, 114)
    ax3.legend(loc="upper left", fontsize=8.5)

    # Panel D: Plant-Model Mismatch Profile (Nominal, +20%, -20%, -45%)
    m_labels = ["Nominal\n(100%)", "Mismatch\n+20%", "Mismatch\n-20%", "Mismatch\n-45%"]
    m_keys = ["Mechanistic_Nominal", "Mismatch_+20pct", "Mismatch_-20pct", "Mismatch_-45pct"]
    v61_m = [get_val(sim_v6, k, "V6.1", "pareto_mean") for k in m_keys]
    v63_m = [get_val(sim_v63, k, "V6.3", "pareto_mean") for k in m_keys]
    pi_m = [get_val(sim_v6, k, "Rule-Based PI", "pareto_mean") for k in m_keys]
    xm = np.arange(len(m_labels))
    ax4.plot(xm, v61_m, "-o", color=C_TEAL, lw=2.4, ms=7, label="V6.1 Safe RLHF (Proposed)")
    ax4.plot(xm, v63_m, "--^", color=C_YELLOW, lw=2.0, ms=7, label="V6.3 (Actuator DR 55–115%)")
    ax4.plot(xm, pi_m, "-s", color=C_NAVY, lw=2.4, ms=7, label="Rule-Based PI (Ref)")
    for xi, yi in zip(xm, v61_m):
        ax4.annotate(f"{yi:.1f}", (xi, yi), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5, color=C_TEAL, fontweight="bold")
    for xi, yi in zip(xm, pi_m):
        ax4.annotate(f"{yi:.1f}", (xi, yi), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5, color=C_NAVY, fontweight="bold")
    ax4.set_title("(D) Plant-Model Mismatch Profile (Official Pareto Score)")
    ax4.set_ylabel("Official Pareto Score (0–100)")
    ax4.set_xticks(xm)
    ax4.set_xticklabels(m_labels)
    ax4.set_ylim(0, 102)
    ax4.legend(loc="lower left", fontsize=8.5)

    fig.suptitle("Comprehensive Official Benchmark: Safe RLHF Evolution (V5 → V6.3) vs. Rule-Based PI", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig3_v5_v6_vs_pi_comprehensive.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated 3 publication-ready figures (PNG 300 DPI + PDF) in:", FIG_DIR)
    for fn in sorted(os.listdir(FIG_DIR)):
        print("  -", fn)
