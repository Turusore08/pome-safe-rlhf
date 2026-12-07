"""
Block 7: Publication-Quality 300-DPI Figure Suite (8 Figures) & LaTeX Table Exporter (5 Tables).
Formatted for Process Control / Chemical & Environmental Engineering journals
(Computers & Chemical Engineering, Journal of Process Control, Bioresource Technology, Water Research).
"""

import os
from typing import Dict, Any, List

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


# Colorblind-safe Okabe-Ito / Tol publication palette
PALETTE = {
    "safe_rlhf_mm": "#0072B2",       # Deep Blue (Proposed)
    "safe_rlhf_sens": "#56B4E9",     # Sky Blue
    "safe_rl_nopref": "#E69F00",     # Orange (RL No-Pref)
    "safe_rl_manual": "#009E73",     # Teal (Manual Shaped)
    "safe_rlhf_pref": "#CC79A7",     # Muted Purple
    "sac_lag_m4": "#332288",         # Indigo
    "lagrangian_sac": "#882255",     # Wine
    "ppo_lagrangian": "#117733",     # Forest Green
    "sac": "#D55E00",                # Vermilion
    "ppo": "#44AA99",                # Cyan
    "ddpg": "#999933",               # Olive
    "cql": "#88CCEE",                # Light Cyan
    "iql": "#AA4499",                # Magenta
    "dppo": "#661100",               # Dark Brown
    "hcr": "#777777",                # Slate Gray
    "rule_based_pi": "#222222",      # Charcoal
}


def _apply_pub_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.labelweight": "bold",
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def plot_fig1_rl_vs_rlhf_curves(curves: Dict[str, Any], bench_df: pd.DataFrame, out_png: str):
    """Fig 1: Dual-Scale RL vs. RLHF Learning Curves (G_rig, G_hybrid, Safety VR, Stability)."""
    _apply_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    focus = [
        ("safe_rlhf_mm", "Safe RLHF (Proposed, MM)"),
        ("safe_rl_nopref", "Safe RL (No-Pref r_rig)"),
        ("safe_rl_manual", "Safe RL (Manual Shaped)"),
        ("sac_lag_m4", "SAC-Lagrangian (M=4)"),
        ("ppo_lagrangian", "PPO-Lagrangian"),
        ("sac", "Standard SAC"),
    ]
    present = [(k, lbl) for k, lbl in focus if k in curves and curves[k].get("iterations")]

    # (A) Common Physical Return G_rig
    ax = axes[0, 0]
    for k, lbl in present:
        c = curves[k]
        it = np.array(c["iterations"])
        m = np.array(c["G_rig_mean"])
        s = np.array(c.get("G_rig_std", np.zeros_like(m)))
        col = PALETTE.get(k, "#333333")
        lw = 2.5 if k == "safe_rlhf_mm" else 1.7
        ax.plot(it, m, label=lbl, color=col, linewidth=lw)
        ax.fill_between(it, m - s, m + s, color=col, alpha=0.14)
    ax.set_title("(A) Common Physical Techno-Economic Return ($G_{\\mathrm{rig}}$)")
    ax.set_xlabel("Online Training Episode (64 steps / ep)")
    ax.set_ylabel("Cumulative Return $G_{\\mathrm{rig}}$")
    ax.legend(loc="lower right", frameon=True)

    # (B) Unified Preference-Aligned Return G_hybrid
    ax = axes[0, 1]
    for k, lbl in present:
        c = curves[k]
        it = np.array(c["iterations"])
        m = np.array(c["G_hybrid_mean"])
        s = np.array(c.get("G_hybrid_std", np.zeros_like(m)))
        col = PALETTE.get(k, "#333333")
        lw = 2.5 if k == "safe_rlhf_mm" else 1.7
        ax.plot(it, m, label=lbl, color=col, linewidth=lw)
        ax.fill_between(it, m - s, m + s, color=col, alpha=0.14)
    ax.set_title("(B) Unified Preference-Aligned Return ($G_{\\mathrm{hybrid}} = G_{\\mathrm{rig}} + \\alpha G_{\\mathrm{pref}}$)")
    ax.set_xlabel("Online Training Episode")
    ax.set_ylabel("Hybrid Return $G_{\\mathrm{hybrid}}$")
    ax.legend(loc="lower right", frameon=True)

    # (C) Training-Time Tier-2 Safety Violation Rate
    ax = axes[1, 0]
    for k, lbl in present:
        c = curves[k]
        it = np.array(c["iterations"])
        m = np.array(c["vr_pct_mean"])
        col = PALETTE.get(k, "#333333")
        lw = 2.5 if k == "safe_rlhf_mm" else 1.7
        ax.plot(it, m, label=lbl, color=col, linewidth=lw)
    ax.axhline(10.0, color="#d62728", linestyle=":", linewidth=1.4, label="Risk Budget $\\delta=10\\%$")
    ax.set_title("(C) Training-Time Safety Violation Trajectory (Tier-2 CMDP)")
    ax.set_xlabel("Online Training Episode")
    ax.set_ylabel("Step Violation Rate (%)")
    ax.legend(loc="upper right", frameon=True)

    # (D) Policy Stability: Inter-Seed Std vs Action Chatter Index
    ax = axes[1, 1]
    sub = bench_df[bench_df["key"].isin([k for k, _ in present])].copy()
    if len(sub) > 0:
        x = np.arange(len(sub))
        w = 0.36
        ax.bar(x - w / 2, sub["return_oscillation_tv_mean"], width=w, color="#0072B2", alpha=0.85, label="Return Oscillation TV")
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.bar(x + w / 2, sub["chatter_mean"], width=w, color="#E69F00", alpha=0.85, label="Actuator Chatter Index")
        ax.set_xticks(x)
        ax.set_xticklabels([s.replace(" (", "\n(") for s in sub["name"]], fontsize=7.5, rotation=15, ha="right")
        ax.set_ylabel("Return Oscillation TV (lower = smoother)", color="#0072B2")
        ax2.set_ylabel("Actuator Chatter Index (lower = smoother)", color="#B87300")
        ax.set_title("(D) Policy Stability & Actuation Smoothness (RL vs. RLHF)")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True)

    fig.suptitle("RL vs. Safe RLHF: Dual-Scale Reward Dynamics, Safety Convergence & Policy Stability", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def plot_fig2_reward_model_study(b1: Dict[str, Any], out_png: str):
    """Fig 2: Sensor-Only vs Multimodal RewardNet (Horizon, Label Noise, Query Efficiency)."""
    _apply_pub_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5))

    df_a = pd.DataFrame(b1["exp1a_modality_horizon"])
    df_b = pd.DataFrame(b1["exp1b_noise_robustness"])
    df_c = pd.DataFrame(b1["exp1c_query_efficiency"])

    # (A) Segment length x Modality
    ax = axes[0]
    horizons = df_a["segment_length"].unique().tolist()
    x = np.arange(len(horizons))
    w = 0.35
    for idx, (mod, col) in enumerate([("Sensor-Only (10d)", "#E69F00"), ("Multimodal (10d+32d Vis)", "#0072B2")]):
        vals = [df_a[(df_a["segment_length"] == h) & (df_a["modality"] == mod)]["val_accuracy_pct"].mean() for h in horizons]
        bars = ax.bar(x + (idx - 0.5) * w, vals, width=w, color=col, edgecolor="black", alpha=0.88, label=mod)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"$L_s={h}$" for h in horizons])
    ax.set_ylim(50, 105)
    ax.set_ylabel("Pairwise Ranking Accuracy (%)")
    ax.set_title("(A) Modality & Segment Horizon ($L_s$)")
    ax.legend(loc="lower right")

    # (B) Label-Flip Noise Robustness
    ax = axes[1]
    for mod, col, mk in [("Sensor-Only (10d)", "#E69F00", "s"), ("Multimodal (10d+32d Vis)", "#0072B2", "o")]:
        sub = df_b[df_b["modality"] == mod].sort_values("label_noise_pct")
        ax.plot(sub["label_noise_pct"], sub["val_accuracy_pct"], marker=mk, linewidth=2.2, color=col, label=mod)
    ax.set_xlabel("Simulated Human Label-Flip Noise (%)")
    ax.set_ylabel("Clean Held-Out Ranking Accuracy (%)")
    ax.set_ylim(50, 103)
    ax.set_title("(B) Robustness to Preference Label Noise")
    ax.legend(loc="lower left")

    # (C) Query Efficiency Curve
    ax = axes[2]
    for mod, col, mk in [("Sensor-Only (10d)", "#E69F00", "s"), ("Multimodal (10d+32d Vis)", "#0072B2", "o")]:
        sub = df_c[df_c["modality"] == mod].sort_values("num_preference_pairs")
        ax.plot(sub["num_preference_pairs"], sub["val_accuracy_pct"], marker=mk, linewidth=2.2, color=col, label=mod)
    ax.set_xlabel("Number of Preference Queries ($N_{\\mathrm{pref}}$)")
    ax.set_ylabel("Clean Held-Out Ranking Accuracy (%)")
    ax.set_ylim(50, 103)
    ax.set_title("(C) Preference Query Efficiency")
    ax.legend(loc="lower right")

    fig.suptitle("Preference Reward Modeling: Multimodal Visual Fusion, Noise Resilience & Query Efficiency", fontsize=12, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def plot_fig3_benchmark_rliable_pareto(bench_df: pd.DataFrame, out_png: str):
    """Fig 3: 16-Algorithm Rliable IQM + 95% CI Forest Plot & Multi-Objective Pareto Frontier."""
    _apply_pub_style()
    fig = plt.figure(figsize=(15.5, 6.8))
    gs = GridSpec(1, 2, width_ratios=[1.15, 1.0], figure=fig)

    df_s = bench_df.sort_values("pareto_iqm", ascending=True).reset_index(drop=True)

    # (A) Rliable IQM Forest Plot for Pareto Score
    ax1 = fig.add_subplot(gs[0, 0])
    y = np.arange(len(df_s))
    cols = [PALETTE.get(k, "#4477AA") for k in df_s["key"]]
    lo_err = np.maximum(0.0, df_s["pareto_iqm"] - df_s["pareto_ci95_low"])
    hi_err = np.maximum(0.0, df_s["pareto_ci95_high"] - df_s["pareto_iqm"])
    ax1.barh(y, df_s["pareto_iqm"], color=cols, alpha=0.82, edgecolor="black", height=0.65)
    ax1.errorbar(df_s["pareto_iqm"], y, xerr=[lo_err, hi_err], fmt="none", ecolor="black", elinewidth=1.3, capsize=3)
    ax1.set_yticks(y)
    ax1.set_yticklabels(df_s["name"], fontsize=8.2)
    ax1.set_xlabel("Gated Pareto Score IQM [0–100] (95% Bootstrap CI)")
    ax1.set_title("(A) Rliable Multi-Seed Ranking (16 Controllers)")
    ax1.set_xlim(0, 105)

    # (B) Compliance Rate vs Operational Cost Bubble Plot (size = COD removal)
    ax2 = fig.add_subplot(gs[0, 1])
    for _, row in bench_df.iterrows():
        col = PALETTE.get(row["key"], "#555555")
        sz = max(40.0, float(row["cod_removal_mean"]) * 2.5)
        edge = "black" if row["key"] == "safe_rlhf_mm" else "gray"
        lw = 2.0 if row["key"] == "safe_rlhf_mm" else 0.8
        ax2.scatter(row["cost_idr_mean"], row["compliance_rate_pct"], s=sz, color=col, alpha=0.85, edgecolors=edge, linewidth=lw)
        ax2.annotate(row["short_name"], (row["cost_idr_mean"], row["compliance_rate_pct"]), textcoords="offset points", xytext=(5, 4), fontsize=7.3)
    ax2.set_xlabel("Total Operational Cost $C_J$ (IDR / batch, lower = better)")
    ax2.set_ylabel("Full PerMenLH Compliance Rate (%) (higher = better)")
    ax2.set_ylim(-5, 112)
    ax2.set_title("(B) Regulatory Compliance vs. Cost Trade-Off (Bubble Size = COD Removal %)")

    fig.suptitle("Multi-Algorithm Benchmark Across Equalized Budgets (5 Seeds, 16 Controllers)", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def plot_fig4_ablation_study(abl_df: pd.DataFrame, out_png: str):
    """Fig 4: Component & Modality Ablation Study (Compliance, Safety VR, Cost, Pareto)."""
    _apply_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5))
    df = abl_df.copy().reset_index(drop=True)
    x = np.arange(len(df))
    colors = ["#0072B2" if i == 0 else ("#009E73" if "Pure E2E" in n else ("#CC79A7" if "Modality" in n or "RewardNet" in n else "#E69F00")) for i, n in enumerate(df["name"])]

    panels = [
        (axes[0, 0], "compliance_rate_pct", "Full PerMenLH Compliance (%)", "(A) Statutory Compliance Impact", (0, 112)),
        (axes[0, 1], "ep_violation_rate_pct", "Episode Violation Rate VR (%)", "(B) Tier-2 Biological Safety Impact", (0, 108)),
        (axes[1, 0], "specific_cost_idr_per_g_cod_mean", "Specific Cost (IDR / g COD)", "(C) Specific Treatment Cost Efficiency", None),
        (axes[1, 1], "pareto_mean", "Gated Pareto Score [0–100]", "(D) Composite Bioprocess Pareto Score", (0, 102)),
    ]
    for ax, col_name, ylab, title, ylim in panels:
        vals = df[col_name].values
        bars = ax.bar(x, vals, color=colors, edgecolor="black", alpha=0.86, width=0.66)
        ax.set_xticks(x)
        ax.set_xticklabels(df["short_name"], rotation=32, ha="right", fontsize=7.8)
        ax.set_ylabel(ylab)
        ax.set_title(title)
        if ylim:
            ax.set_ylim(*ylim)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + (0.015 * max(1.0, np.max(vals))), f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.0)

    fig.suptitle("Comprehensive Component & Multimodal Ablation Study (Isolating RLHF, Safety, Hurdle, Heuristics & Vision)", fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def plot_fig5_process_control_metrics(bench_df: pd.DataFrame, out_png: str):
    """Fig 5: Chemical/Process Control Metrics (Specific Cost/Energy, Dosing Sparsity, 5-Param PerMenLH)."""
    _apply_pub_style()
    top_keys = ["safe_rlhf_mm", "safe_rl_nopref", "safe_rl_manual", "sac_lag_m4", "ppo_lagrangian", "sac", "dppo", "hcr", "rule_based_pi"]
    sub = bench_df[bench_df["key"].isin(top_keys)].copy().reset_index(drop=True)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0))
    x = np.arange(len(sub))
    cols = [PALETTE.get(k, "#555") for k in sub["key"]]

    # (A) Specific Removal Cost & Specific Energy
    ax = axes[0]
    ax.bar(x, sub["specific_cost_idr_per_g_cod_mean"], color=cols, edgecolor="black", alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(sub["short_name"], rotation=30, ha="right", fontsize=7.8)
    ax.set_ylabel("Specific Removal Cost (IDR / g COD)")
    ax.set_title("(A) Specific Pollutant Removal Cost")

    # (B) Chemical Dosing Sparsity (% Zero-Dose Steps)
    ax = axes[1]
    ax.bar(x, sub["chemical_sparsity_pct_mean"], color=cols, edgecolor="black", alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(sub["short_name"], rotation=30, ha="right", fontsize=7.8)
    ax.set_ylabel("Zero-Inflation Dosing Sparsity (%)")
    ax.set_ylim(0, 108)
    ax.set_title("(B) Chemical Dosing Sparsity ($T_3, T_4, T_5$)")

    # (C) 5-Parameter PerMenLH Heatmap
    ax = axes[2]
    mat = sub[["cod_ok_pct", "bod_ok_pct", "tss_ok_pct", "nh3_ok_pct", "ph_ok_pct"]].values
    im = ax.imshow(mat, cmap="YlGn", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(5)); ax.set_xticklabels(["COD\n<=350", "BOD\n<=100", "TSS\n<=250", "NH3\n<=50", "pH\n6–9"], fontsize=8)
    ax.set_yticks(range(len(sub))); ax.set_yticklabels(sub["short_name"], fontsize=8)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.0f}%", ha="center", va="center", fontsize=7.2, color="black" if mat[i, j] < 65 else "white", fontweight="bold")
    ax.set_title("(C) PerMenLH No. 5/2014 Parameter Pass Rate")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pass Rate (%)")

    fig.suptitle("Process-Engineering Efficiency & PerMenLH No. 5/2014 Compliance Decomposition", fontsize=12, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def plot_fig6_generalist_100(gen_df: pd.DataFrame, gen_summary: pd.DataFrame, out_png: str):
    """Fig 6: 100-Batch Generalization Stress Test (Compliance, T_comp, Final COD & pH)."""
    _apply_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5))
    algs = gen_summary["Algoritma"].tolist()
    x = np.arange(len(algs))
    cols = [PALETTE.get(k, "#4477AA") for k in gen_summary["key"]]

    ax = axes[0, 0]
    bars = ax.bar(x, gen_summary["Full_Compliance_Pct"], color=cols, edgecolor="black", alpha=0.86)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(gen_summary["short_name"], rotation=25, ha="right", fontsize=8)
    ax.set_ylim(0, 112); ax.set_ylabel("Full Compliance + Zero Crash (%)")
    ax.set_title("(A) 100-Batch Unseen Generalization Success Rate")

    ax = axes[0, 1]
    data_t = [gen_df[gen_df["Algoritma"] == a]["Compliance_Day"].values for a in algs]
    bp = ax.boxplot(data_t, patch_artist=True, tick_labels=gen_summary["short_name"], widths=0.55)
    for patch, c in zip(bp["boxes"], cols):
        patch.set_facecolor(c); patch.set_alpha(0.75)
    ax.tick_params(axis="x", rotation=25, labelsize=8)
    ax.set_ylabel("Time to Compliance $T_{\\mathrm{comp}}$ (Days)")
    ax.set_title("(B) Bioremediation Speed Distribution")

    ax = axes[1, 0]
    data_cod = [gen_df[gen_df["Algoritma"] == a]["Final_COD_mg_L"].values for a in algs]
    bp = ax.boxplot(data_cod, patch_artist=True, tick_labels=gen_summary["short_name"], widths=0.55)
    for patch, c in zip(bp["boxes"], cols):
        patch.set_facecolor(c); patch.set_alpha(0.75)
    ax.axhline(350.0, color="#d62728", linestyle="--", linewidth=1.6, label="PerMenLH COD <= 350 mg/L")
    ax.tick_params(axis="x", rotation=25, labelsize=8)
    ax.set_ylabel("Final Effluent COD (mg/L)")
    ax.legend(loc="upper right"); ax.set_title("(C) Terminal COD Distribution vs. Statutory Limit")

    ax = axes[1, 1]
    data_ph = [gen_df[gen_df["Algoritma"] == a]["Final_pH"].values for a in algs]
    bp = ax.boxplot(data_ph, patch_artist=True, tick_labels=gen_summary["short_name"], widths=0.55)
    for patch, c in zip(bp["boxes"], cols):
        patch.set_facecolor(c); patch.set_alpha(0.75)
    ax.axhspan(6.0, 9.0, color="#2ca02c", alpha=0.14, label="PerMenLH pH Corridor [6.0, 9.0]")
    ax.axhline(9.0, color="#d62728", linestyle="--", linewidth=1.4)
    ax.tick_params(axis="x", rotation=25, labelsize=8)
    ax.set_ylabel("Final Effluent pH (-)")
    ax.legend(loc="lower right"); ax.set_title("(D) Terminal pH Control Inside Statutory Corridor")

    fig.suptitle("Generalization Stress Test Across 100 Unseen Random POME Batches", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def plot_fig7_sim2sim_pets(sim2sim_df: pd.DataFrame, out_png: str):
    """Fig 7: Sim-to-Sim Cross-Validation (Mechanistic Twin -> 5-Ensemble PETS World Model & +/-20% Mismatch)."""
    _apply_pub_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))
    envs = ["Mechanistic_Nominal", "PETS_WorldModel", "Mismatch_-20pct", "Mismatch_+20pct"]
    env_labels = ["Nominal Twin", "PETS World Model", "Mismatch -20%", "Mismatch +20%"]
    top_algs = sim2sim_df["short_name"].unique().tolist()
    x = np.arange(len(top_algs))
    w = 0.20
    ecolors = ["#0072B2", "#009E73", "#E69F00", "#CC79A7"]

    for ax, metric, ylab, title in [
        (axes[0], "compliance_rate_pct", "Full Compliance (%)", "(A) Compliance Transfer Across Simulators"),
        (axes[1], "vr_ep_pct", "Episode Violation Rate (%)", "(B) Safety Preservation Under Model Mismatch"),
        (axes[2], "pareto_mean", "Gated Pareto Score [0–100]", "(C) Pareto Score Retention (Sim-to-Sim)"),
    ]:
        for idx, (ek, elbl, ec) in enumerate(zip(envs, env_labels, ecolors)):
            sub = sim2sim_df[sim2sim_df["env_name"] == ek].set_index("short_name")
            vals = [float(sub.loc[a, metric]) if a in sub.index else 0.0 for a in top_algs]
            ax.bar(x + (idx - 1.5) * w, vals, width=w, color=ec, edgecolor="black", alpha=0.86, label=elbl)
        ax.set_xticks(x); ax.set_xticklabels(top_algs, rotation=28, ha="right", fontsize=7.6)
        ax.set_ylabel(ylab); ax.set_title(title)
        if ax == axes[0]:
            ax.legend(loc="upper right", fontsize=7.3)

    fig.suptitle("Zero-Shot Sim-to-Sim Cross-Validation (5-Ensemble PyTorch PETS World Model & +/-20% Plant-Model Mismatch)", fontsize=12, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def plot_fig8_closedloop_trajectories(rep_trajs: Dict[str, Any], out_png: str):
    """Fig 8: 16-Day Closed-Loop State & Actuator Profiles (Safe RLHF vs No-Pref vs Manual vs PI vs HCR)."""
    _apply_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.8))
    show = [
        ("safe_rlhf_mm", "Safe RLHF (Proposed)"),
        ("safe_rl_nopref", "Safe RL (No-Pref)"),
        ("safe_rl_manual", "Safe RL (Manual)"),
        ("rule_based_pi", "Rule-Based PI"),
        ("hcr", "HCR Baseline"),
    ]
    for k, lbl in show:
        if k not in rep_trajs:
            continue
        sh = rep_trajs[k]["state_history"]
        ah = np.asarray(rep_trajs[k]["action_history"], dtype=float)
        days_s = np.arange(len(sh)) * 0.25
        days_a = np.arange(len(ah)) * 0.25
        col = PALETTE.get(k, "#333")
        lw = 2.5 if k == "safe_rlhf_mm" else 1.6

        axes[0, 0].plot(days_s, [s["cod"] for s in sh], label=lbl, color=col, linewidth=lw)
        axes[0, 1].plot(days_s, [s["ph"] for s in sh], label=lbl, color=col, linewidth=lw)
        if len(ah) > 0:
            axes[1, 0].step(days_a, ah[:, 4], where="post", label=lbl, color=col, linewidth=lw)
            axes[1, 1].step(days_a, ah[:, 0], where="post", label=lbl, color=col, linewidth=lw)

    axes[0, 0].axhline(350.0, color="#d62728", linestyle="--", label="PerMenLH COD<=350")
    axes[0, 0].set_title("(A) COD Remediation Trajectory"); axes[0, 0].set_ylabel("COD (mg/L)"); axes[0, 0].set_xlabel("Day"); axes[0, 0].legend(fontsize=7.5)

    axes[0, 1].axhspan(6.0, 9.0, color="#2ca02c", alpha=0.14, label="PerMenLH pH [6,9]")
    axes[0, 1].axhline(9.0, color="#d62728", linestyle="--")
    axes[0, 1].set_title("(B) Broth pH Dynamics (Alkaline Drift Control)"); axes[0, 1].set_ylabel("pH (-)"); axes[0, 1].set_xlabel("Day"); axes[0, 1].legend(fontsize=7.5)

    axes[1, 0].set_title("(C) Actuator $T_2$: LED Illumination Schedule"); axes[1, 0].set_ylabel("Light Intensity (lux)"); axes[1, 0].set_xlabel("Day"); axes[1, 0].legend(fontsize=7.5)
    axes[1, 1].set_title("(D) Actuator $T_1$: Aeration Pump Schedule"); axes[1, 1].set_ylabel("Aeration (h / 6h step)"); axes[1, 1].set_xlabel("Day"); axes[1, 1].legend(fontsize=7.5)

    fig.suptitle("Closed-Loop 16-Day Bioprocess Trajectories & Actuator Schedules", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def export_latex_tables(
    bench_df: pd.DataFrame,
    abl_df: pd.DataFrame,
    sim2sim_df: pd.DataFrame,
    stats_df: pd.DataFrame,
    out_dir: str,
) -> List[str]:
    """Exports publication-ready booktabs LaTeX tables (.tex) for direct inclusion in manuscript."""
    os.makedirs(out_dir, exist_ok=True)
    written = []

    def _write_tex(df: pd.DataFrame, fname: str, caption: str, label: str):
        p = os.path.join(out_dir, fname)
        latex = df.to_latex(index=False, escape=True, float_format="%.2f")
        wrapped = (
            "\\begin{table*}[t]\n\\centering\n\\small\n"
            f"\\caption{{{caption}}}\n\\label{{{label}}}\n"
            + latex
            + "\\end{table*}\n"
        )
        with open(p, "w", encoding="utf-8") as f:
            f.write(wrapped)
        written.append(p)

    t1_cols = ["name", "G_rig_mean", "G_hybrid_mean", "compliance_rate_pct", "ep_violation_rate_pct", "cod_removal_mean", "cost_idr_mean", "pareto_iqm"]
    _write_tex(bench_df[[c for c in t1_cols if c in bench_df.columns]], "table1_main_benchmark.tex",
               "Multi-Algorithm Benchmark under Equalized Interaction Budget (5 Seeds, Dual-Scale Rewards).", "tab:main_benchmark")

    t2_cols = ["name", "compliance_rate_pct", "ep_violation_rate_pct", "cod_removal_mean", "final_ph_mean", "chemical_sparsity_pct_mean", "cost_idr_mean", "pareto_mean"]
    _write_tex(abl_df[[c for c in t2_cols if c in abl_df.columns]], "table2_ablation_study.tex",
               "Component and Multimodal Ablation Study Isolating RLHF, Safety Shield, Hurdle Gate, Heuristics, and ROI-Crop Vision.", "tab:ablation")

    t3_cols = ["name", "specific_cost_idr_per_g_cod_mean", "specific_energy_wh_per_g_cod_mean", "chemical_sparsity_pct_mean", "chatter_mean", "co2_fixed_g_mean", "exceedance_area_days_mean"]
    _write_tex(bench_df[[c for c in t3_cols if c in bench_df.columns]], "table3_process_efficiency.tex",
               "Process-Engineering Efficiency, Specific Pollutant Removal Cost/Energy, and Regulatory Exceedance Area.", "tab:process_eff")

    if len(sim2sim_df) > 0:
        _write_tex(sim2sim_df[["env_name", "short_name", "compliance_rate_pct", "vr_ep_pct", "cod_removal_mean", "cost_idr_mean", "pareto_mean"]],
                   "table4_sim2sim_pets.tex",
                   "Zero-Shot Sim-to-Sim Transfer on 5-Ensemble PyTorch PETS World Model and +/-20\\% Plant-Model Mismatch.", "tab:sim2sim")

    if len(stats_df) > 0:
        _write_tex(stats_df, "table5_statistical_tests.tex",
                   "Non-Parametric Statistical Significance Tests (Mann-Whitney U, Wilcoxon, Cliff's $\\delta$) vs. Safe RLHF (Proposed).", "tab:stats")

    return written
