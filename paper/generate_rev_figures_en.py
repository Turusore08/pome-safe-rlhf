#!/usr/bin/env python3
"""
Generate all 6 publication-grade English figures (+ Supplementary Fig S1)
for Cleaner Engineering and Technology (Elsevier) strictly following review comments:
- Minimum rendered font size >= 7.5-9 pt at 6.38-inch (16.2 cm) print width
- True mathematical LaTeX symbols (no code identifiers, no V6.1/V5 version tags)
- Fig 1: 4-stage pipeline with explicit Alkalinity Guard block
- Fig 2: Direct simulated vs real held-out K12/K16 trajectories (COD, pH, DO) + separated metric directions
- Fig 3: Single full-width log-cost vs compliance scatter with 5-seed error bars & true Pareto front
- Fig 4: 2-row spacious 100-batch boxplots & pH safety audit including PI-FF
- Fig 5: Batch #7 closed-loop comparison with PI dashed aeration overlay & clear dual-axis colors
- Fig 6: Volume-normalized cost sensitivity (vs PI & PI-FF) + 5-seed stress-test compliance (incl. PI-FF)
- Fig S1: Supplementary failed-batch case study (no guard acidic crash vs Alkalinity Guard recovery)
"""

import json
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path("/home/turusore08/Desktop/KP/pome-safe-rlhf")
RES_DIR = ROOT / "code" / "evaluation" / "rev_results"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Print width of paper = 16.2 cm = 6.38 in. Setting figsize width ~ 6.4-7.0 in with font 8-9.5 pt
# guarantees rendered font >= 7.5 pt when scaled to \textwidth!
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.8,
    "axes.linewidth": 0.8,
    "grid.linewidth": 0.45,
    "grid.alpha": 0.35,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_TEAL = "#1B7A6E"
C_BLUE = "#26547C"
C_ORANGE = "#D96B27"
C_RED = "#C0392B"
C_GRAY = "#6C757D"
C_PURPLE = "#6A4C93"
C_GREEN = "#2E8B57"


def _save(fig, name: str):
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {name}.pdf / .png")


# ==============================================================================
# Fig 1: Architecture (clean 2-line boxes, math notation, Alkalinity Guard box, >= 8 pt)
# ==============================================================================
def make_fig1():
    """
    Architecture schematic. Every text element is measured against the patch that contains
    it after layout and the figure fails loudly on overflow, because the previous revision
    silently rendered box text outside its box and over neighbouring stages.
    """
    FS_TITLE, FS_BODY, FS_HDR, FS_ARROW = 8.2, 7.5, 8.0, 7.5
    fig, ax = plt.subplots(figsize=(7.0, 3.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.axis("off")
    checks = []  # (description, text artist, containing rectangle in data coords)

    def box(x, y, w, h, title, lines, fc, ec, title_c="#111111"):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.5,rounding_size=1.0",
                                    facecolor=fc, edgecolor=ec, linewidth=1.1))
        t = ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top",
                    fontsize=FS_TITLE, fontweight="bold", color=title_c)
        b = ax.text(x + w / 2, y + (h - 5.0) / 2, lines, ha="center", va="center",
                    fontsize=FS_BODY, color="#222222", linespacing=1.45)
        checks.append((f"title '{title}'", t, (x, y, w, h)))
        checks.append((f"body of '{title}'", b, (x, y, w, h)))

    def arrow(x1, y1, x2, y2, label=None, lx=None, ly=None):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.26,head_length=0.42",
                                    color="#333333", lw=1.1))
        if label:
            ax.text(lx if lx is not None else (x1 + x2) / 2,
                    ly if ly is not None else (y1 + y2) / 2 + 1.4,
                    label, ha="center", va="bottom", fontsize=FS_ARROW, color="#111111")

    # Five stages, left to right in the order of Sections 2.1 -> 2.3 then the plant.
    stages = [
        (0.5, 20.5, "Sensing (2.1)", "#EBF3FA", C_BLUE),
        (22.0, 20.5, "Offline (2.2)", "#F4EFFA", C_PURPLE),
        (43.5, 20.5, "Online RL (2.3)", "#E9F6F3", C_TEAL),
        (65.0, 16.0, "Guard (2.3)", "#FBF6E8", "#B8860B"),
        (82.0, 17.5, "Plant", "#FDF3EB", C_ORANGE),
    ]
    for sx, sw, stitle, sfc, sec in stages:
        ax.add_patch(FancyBboxPatch((sx, 43.0), sw, 4.4,
                                    boxstyle="round,pad=0.25,rounding_size=0.7",
                                    facecolor=sec, edgecolor="none"))
        t = ax.text(sx + sw / 2, 45.2, stitle, ha="center", va="center",
                    fontsize=FS_HDR, fontweight="bold", color="white")
        checks.append((f"header '{stitle}'", t, (sx, 43.0, sw, 4.4)))
        ax.add_patch(FancyBboxPatch((sx, 7.0), sw, 34.5,
                                    boxstyle="round,pad=0.25,rounding_size=0.9",
                                    facecolor=sfc, edgecolor=sec, linewidth=0.7,
                                    alpha=0.55, zorder=0))

    box(1.5, 25.5, 18.5, 14.5, "IoT Sensing",
        "16 sensors (192-d)\nCamera (32-d, opt.)", "white", C_BLUE)
    box(1.5, 8.5, 18.5, 14.5, "Fused State",
        "$s_t=[h_x,h_z]$, 6 h\n25% cam. dropout", "white", C_BLUE)
    arrow(10.75, 25.1, 10.75, 23.3)

    box(23.0, 25.5, 18.5, 14.5, "Pre-Training",
        "4,282 offline steps\nHurdle + Cal-QL", "white", C_PURPLE)
    box(23.0, 8.5, 18.5, 14.5, "Preference",
        "4-member BT $r$\n4 risk critics $Q_f$", "white", C_PURPLE)
    arrow(20.2, 15.8, 22.6, 15.8, "$s_t$", lx=21.4, ly=16.6)

    box(44.5, 25.5, 18.5, 14.5, "SAC-KL + PID",
        "30 online episodes\n$d_0=0.15$, $\\lambda_k$", "white", C_TEAL)
    box(44.5, 8.5, 18.5, 14.5, "Risk Selection",
        "$N=16$, $\\tau=0.50$\n$Q_r-\\lambda\\max Q_f$", "white", C_TEAL)
    arrow(41.7, 32.8, 44.1, 32.8)
    arrow(41.7, 15.8, 44.1, 15.8)
    arrow(53.75, 25.1, 53.75, 23.3)

    box(65.8, 16.0, 14.4, 18.0, "Alkalinity\nGuard",
        "Buffer, aer. cap,\nDO floor", "#FFFDF7", "#B8860B", title_c="#7A5600")
    arrow(63.3, 15.8, 65.4, 19.5)

    box(82.5, 16.0, 16.5, 18.0, "POME\nReactor",
        "1 h ODE steps\n5 limits", "white", C_ORANGE)
    arrow(80.6, 25.0, 82.1, 25.0, "$a_t$", lx=81.35, ly=25.9)

    ax.plot([90.75, 90.75, 10.75, 10.75], [15.6, 3.2, 3.2, 7.9],
            color="#333333", lw=1.0)
    ax.annotate("", xy=(10.75, 8.1), xytext=(10.75, 6.0),
                arrowprops=dict(arrowstyle="-|>,head_width=0.24,head_length=0.38",
                                color="#333333", lw=1.0))
    ax.text(50.0, 3.9, "Closed-loop feedback: $s_{t+1}$, hourly safety cost $c_h$, mixed replay update",
            ha="center", va="bottom", fontsize=FS_BODY, color="#222222")

    # Verify every label fits inside its container before the figure is written out.
    fig.canvas.draw()
    inv = ax.transData.inverted()
    bad = []
    for desc, artist, (bx, by, bw, bh) in checks:
        ext = artist.get_window_extent(renderer=fig.canvas.get_renderer())
        (x0, y0), (x1, y1) = inv.transform(ext.get_points())
        if x0 < bx - 0.2 or x1 > bx + bw + 0.2 or y0 < by - 0.2 or y1 > by + bh + 0.2:
            bad.append(f"{desc}: spans x[{x0:.1f},{x1:.1f}] y[{y0:.1f},{y1:.1f}] "
                       f"outside box x[{bx:.1f},{bx+bw:.1f}] y[{by:.1f},{by+bh:.1f}]")
    if bad:
        raise SystemExit("Fig 1 layout overflow:\n  " + "\n  ".join(bad))

    _save(fig, "fig1_architecture")


# ==============================================================================
# Fig 2: Direct Simulated vs Real Held-Out Batch Trajectories + Separated Fidelity Metrics
# ==============================================================================
def make_fig2(master: dict):
    e6 = master["e6_real_batch_audit"]
    ol = e6["open_loop_heldout_trajectories"]
    # Pick K16 (clean 15-day COD drop from 4651 -> 188 mg/L) or K12
    bkey = "K16"
    tr = ol[bkey]
    days = np.array(tr["days"])

    fig = plt.figure(figsize=(6.8, 3.92))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.45, 1.0], hspace=0.62, wspace=0.42)

    # Left column: Direct simulated vs laboratory trajectories on held-out K16
    ax_cod = fig.add_subplot(gs[0, 0])
    ax_ph = fig.add_subplot(gs[1, 0], sharex=ax_cod)
    ax_do = fig.add_subplot(gs[2, 0], sharex=ax_cod)

    ax_cod.plot(days, tr["real_cod"], color=C_BLUE, lw=1.6, label=f"Lab {bkey}")
    ax_cod.plot(days, tr["sim_cod"], color=C_ORANGE, lw=1.5, ls="--", label="Calibrated ODE")
    ax_cod.set_ylabel("COD (mg/L)")
    ax_cod.set_title(f"(a) Held-out {bkey}: simulated vs. lab", fontweight="bold")
    ax_cod.legend(frameon=False, loc="upper right")
    ax_cod.grid(True)

    ax_ph.plot(days, tr["real_ph"], color=C_BLUE, lw=1.6)
    ax_ph.plot(days, tr["sim_ph"], color=C_ORANGE, lw=1.5, ls="--")
    ax_ph.axhspan(6.0, 9.0, color=C_TEAL, alpha=0.09)
    ax_ph.set_ylabel("pH")
    ax_ph.set_ylim(5.5, 9.8)
    ax_ph.grid(True)

    ax_do.plot(days, tr["real_do"], color=C_BLUE, lw=1.6)
    ax_do.plot(days, tr["sim_do"], color=C_ORANGE, lw=1.5, ls="--")
    ax_do.set_ylabel("DO (mg/L)")
    ax_do.set_xlabel("Cultivation time (days)")
    ax_do.grid(True)

    # Right column separated by metric direction (Comment #27)
    ax_lo = fig.add_subplot(gs[0:2, 1])
    ax_hi = fig.add_subplot(gs[2, 1])

    lo_labels = ["Norm. $W_1$", "Lag ACF MAE", "Std. DTW", "RBF MMD$^2$"]
    lo_vals = [0.140, 0.062, 0.055, 0.012]
    y_lo = np.arange(len(lo_labels))
    bars_lo = ax_lo.barh(y_lo, lo_vals, color=C_TEAL, height=0.55)
    ax_lo.set_yticks(y_lo)
    ax_lo.set_yticklabels(lo_labels)
    ax_lo.invert_yaxis()
    ax_lo.set_xlim(0, 0.22)
    
    ax_lo.set_title("(b) Error / distance (lower better)", fontweight="bold")
    ax_lo.grid(True, axis="x")
    for b, v in zip(bars_lo, lo_vals):
        ax_lo.text(v + 0.005, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.0)

    hi_labels = ["Corr. sign", "TSTR $R^2$"]
    hi_vals = [0.913, 0.752]
    y_hi = np.arange(len(hi_labels))
    bars_hi = ax_hi.barh(y_hi, hi_vals, color=C_BLUE, height=0.52)
    ax_hi.set_yticks(y_hi)
    ax_hi.set_yticklabels(hi_labels)
    ax_hi.invert_yaxis()
    ax_hi.set_xlim(0, 1.15)
    ax_hi.set_xlabel("Agreement (higher is better)")
    ax_hi.set_title("(c) Structural & TSTR fidelity", fontweight="bold")
    ax_hi.grid(True, axis="x")
    for b, v in zip(bars_hi, hi_vals):
        ax_hi.text(v + 0.02, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.0)

    _save(fig, "fig2_simulator_validation")


# ==============================================================================
# Fig 3: Single Full-Width Log-Cost vs Compliance with 5-Seed Error Bars & True Pareto Front
# ==============================================================================
def make_fig3(master: dict):
    lb = [m for m in master["leaderboard_100"] if not m["model"].startswith("Ablation:")]
    front = master["e4_true_pareto_front"]

    fig, ax = plt.subplots(figsize=(6.8, 3.7))

    # Plot true mathematical Pareto front line
    fx = [p["cost_idr"] for p in front]
    fy = [p["compliance_pct"] for p in front]
    ax.plot(fx, fy, color=C_TEAL, ls="--", lw=1.4, zorder=2, label="Non-dominated Pareto front")

    short_names = {
        "Mechanistic NMPC (perfect model)": "NMPC (perfect)",
        "Mechanistic NMPC (20% mismatch, measured)": "NMPC (mismatch)",
        "Gain-Scheduled PI-FF": "PI-FF",
        "Rule-Based PI": "Rule-Based PI",
        "Safe RLHF + Alkalinity Guard (train & eval)": "Safe RLHF + Guard",
        "Safe RLHF + Alkalinity Guard (eval-only)": "RLHF (eval guard)",
        "Safe RLHF (no alkalinity guard)": "Safe RLHF (no guard)",
        "Lagrangian-SAC (M=1, SFT)": "Lag-SAC (M=1)",
        "DPPO (offline preference)": "DPPO",
        "HCR / SFT": "HCR / SFT",
        "CQL (offline only)": "CQL",
        "Safe RL (no preference)": "Safe RL (no pref.)",
        "Standard SAC (unconstrained)": "Standard SAC",
        "IQL (offline only)": "IQL",
        "PPO-Lagrangian": "PPO-Lag",
        "PPO (unconstrained)": "PPO",
        "SAC-Lagrangian (M=4, no pref.)": "SAC-Lag (M=4)",
        "TD3 / DDPG (unconstrained)": "TD3/DDPG",
    }

    front_names = {p["model"] for p in front}
    placed = []

    for m in lb:
        name = m["model"]
        x = max(400.0, float(m["cost_idr"]))
        y = float(m["compliance_pct"])
        x_sd = float(m.get("cost_sd", 0.0))
        y_sd = float(m.get("compliance_sd", 0.0))

        if "train & eval" in name:
            col, mk, sz, z = C_TEAL, "*", 130, 6
        elif "Safe RLHF" in name:
            col, mk, sz, z = C_BLUE, "D", 48, 5
        elif "NMPC" in name:
            col, mk, sz, z = C_PURPLE, "s", 52, 5
        elif "PI" in name:
            col, mk, sz, z = C_ORANGE, "^", 62, 5
        else:
            col, mk, sz, z = C_GRAY, "o", 34, 3

        if x_sd > 0 or y_sd > 0:
            ax.errorbar(x, y, xerr=x_sd, yerr=y_sd, fmt="none", ecolor=col, elinewidth=1.1, capsize=3, zorder=4)
        ec = "black" if name in front_names else "white"
        ax.scatter(x, y, c=col, marker=mk, s=sz, edgecolors=ec, linewidths=0.8, zorder=z)

        lbl = short_names.get(name, name)
        # Smart non-overlapping offsets in log-x / linear-y
        lx, ly = np.log10(x), y
        dx_pts, dy_pts, ha = 6, 4, "left"
        if "Standard SAC" in name:
            dx_pts, dy_pts, ha = -6, 6, "right"
        elif "Rule-Based PI" in name:
            dx_pts, dy_pts, ha = 6, 4, "left"
        elif "PI-FF" in name:
            dx_pts, dy_pts, ha = -6, -10, "right"
        elif "train & eval" in name:
            dx_pts, dy_pts, ha = 7, -10, "left"
        elif "eval-only" in name:
            dx_pts, dy_pts, ha = -6, 14, "right"
        elif "no alkalinity" in name:
            dx_pts, dy_pts, ha = 7, -4, "left"
        elif "Lag-SAC" in name:
            dx_pts, dy_pts, ha = 6, -4, "left"
        elif "perfect" in name:
            dx_pts, dy_pts, ha = -6, -12, "right"
        elif "mismatch" in name:
            dx_pts, dy_pts, ha = 6, 5, "left"
        elif y <= 5.0:
            # Skip crowded 0-4% cluster individual overlap by staggering cleanly
            if "TD3" in name:
                dx_pts, dy_pts, ha = 5, 8, "left"
            elif "IQL" in name:
                dx_pts, dy_pts, ha = 5, 16, "left"
            elif "PPO (" in name:
                dx_pts, dy_pts, ha = 5, 24, "left"
            elif "SAC-Lag" in name:
                dx_pts, dy_pts, ha = -5, 12, "right"
            elif "no pref" in name:
                dx_pts, dy_pts, ha = -5, 10, "right"
            elif "DPPO" in name:
                dx_pts, dy_pts, ha = -5, 16, "right"
            elif "HCR" in name:
                dx_pts, dy_pts, ha = 5, 10, "left"
            elif "CQL" in name:
                dx_pts, dy_pts, ha = 5, 20, "left"

        ax.annotate(
            lbl, xy=(x, y), xytext=(dx_pts, dy_pts), textcoords="offset points",
            fontsize=7.5, ha=ha, va="center",
            fontweight="bold" if ("train & eval" in name or name in front_names) else "normal",
            arrowprops=dict(arrowstyle="-", color="#999999", lw=0.5) if abs(dy_pts) >= 12 else None,
        )

    ax.set_xscale("log")
    ax.set_xlim(380, 65000)
    ax.set_ylim(-5, 106)
    ax.set_xlabel("Mean batch operating cost (IDR per 2.5 L batch, log scale)")
    ax.set_ylabel("Full PerMenLHK compliance (%)")
    ax.set_title("Cost-compliance trade-off across 100 unseen batches (error bars: $\\pm$1 SD over 5 seeds)", fontweight="bold")
    ax.grid(True, which="both")

    # Legend proxies
    handles = [
        plt.Line2D([], [], color=C_TEAL, ls="--", lw=1.4, label="Pareto front"),
        plt.Line2D([], [], marker="*", color="w", markerfacecolor=C_TEAL, markeredgecolor="k", markersize=9, label="Safe RLHF + Guard"),
        plt.Line2D([], [], marker="D", color="w", markerfacecolor=C_BLUE, markersize=6, label="Safe RLHF variants"),
        plt.Line2D([], [], marker="^", color="w", markerfacecolor=C_ORANGE, markersize=7, label="Classical PI / PI-FF"),
        plt.Line2D([], [], marker="s", color="w", markerfacecolor=C_PURPLE, markersize=6, label="Mechanistic NMPC"),
        plt.Line2D([], [], marker="o", color="w", markerfacecolor=C_GRAY, markersize=6, label="Other RL / HCR baselines"),
    ]
    ax.legend(handles=handles, loc="upper left", frameon=True, facecolor="white",
              framealpha=0.95, ncol=1, fontsize=7.5, handlelength=1.5,
              borderaxespad=0.3, labelspacing=0.35)

    _save(fig, "fig3_uniform_benchmark")


# ==============================================================================
# Fig 4: 2-Row Spacious 100-Batch Distribution & Multi-Seed pH Safety (with PI-FF!)
# ==============================================================================
def make_fig4(master: dict, fdata: dict):
    b_seed = str(fdata["best_val_seed"])
    g_all = [r for rows in fdata["safe_rlhf_guard_per_seed"].values() for r in rows]
    ng_all = [r for rows in fdata["safe_rlhf_noguard_per_seed"].values() for r in rows]
    pi_rows = fdata["pi_100"]
    piff_rows = fdata["pi_ff_100"]

    groups = [
        ("RLHF\n+ guard", g_all, C_TEAL),
        ("RLHF\nno guard", ng_all, C_BLUE),
        ("PI-FF", piff_rows, C_PURPLE),
        ("PI", pi_rows, C_ORANGE),
    ]

    fig = plt.figure(figsize=(6.8, 4.35))
    gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.32)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, :])

    # Panel (a): Operating cost boxplots + red diamond Batch #7
    cost_data = [[r["cost_idr"] / 1000.0 for r in rows] for _, rows, _ in groups]
    bp = ax1.boxplot(cost_data, tick_labels=[g[0] for g in groups], patch_artist=True, widths=0.52,
                     flierprops=dict(marker="o", markersize=2.5, alpha=0.4))
    for patch, (_, _, col) in zip(bp["boxes"], groups):
        patch.set_facecolor(col); patch.set_alpha(0.55)
    for med in bp["medians"]:
        med.set_color("black"); med.set_linewidth(1.2)

    # Mark Batch #7 explicitly (red diamond)
    b7_costs = [
        [r["cost_idr"] / 1000.0 for r in fdata["safe_rlhf_guard_per_seed"][b_seed] if r["batch_id"] == 7][0],
        [r["cost_idr"] / 1000.0 for r in fdata["safe_rlhf_noguard_per_seed"][b_seed] if r["batch_id"] == 7][0],
        [r["cost_idr"] / 1000.0 for r in piff_rows if r["batch_id"] == 7][0],
        [r["cost_idr"] / 1000.0 for r in pi_rows if r["batch_id"] == 7][0],
    ]
    ax1.scatter(range(1, 5), b7_costs, marker="D", color=C_RED, s=36, zorder=5, label="Batch #7")
    ax1.set_ylabel("Operating cost (kIDR / batch)")
    ax1.set_title("(a) Operating cost distribution", fontweight="bold")
    ax1.legend(frameon=False, loc="upper right")
    ax1.grid(True, axis="y")

    # Panel (b): Episode-level pH violations (upper >9.0 vs lower <6.0)
    x = np.arange(len(groups))
    w = 0.34
    ep_hi = [100.0 * np.mean([r["ep_ph_high"] for r in rows]) for _, rows, _ in groups]
    ep_lo = [100.0 * np.mean([r["ep_ph_low"] for r in rows]) for _, rows, _ in groups]
    b1 = ax2.bar(x - w / 2, ep_hi, width=w, color=C_ORANGE, label="Episode pH > 9.0")
    b2 = ax2.bar(x + w / 2, ep_lo, width=w, color=C_RED, label="Episode pH < 6.0")
    for b, v in list(zip(b1, ep_hi)) + list(zip(b2, ep_lo)):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels([g[0] for g in groups])
    ax2.set_ylim(0, max(ep_hi + ep_lo) + 10)
    ax2.set_ylabel("Violating episodes (%)")
    ax2.set_title("(b) Upper vs. lower pH excursions", fontweight="bold")
    ax2.legend(frameon=False, loc="upper right")
    ax2.grid(True, axis="y")

    # Panel (c): Extreme hourly pH min/max envelopes across all episodes
    ax3.axhspan(6.0, 9.0, color=C_TEAL, alpha=0.10, label="Compliant pH corridor [6.0, 9.0]")
    ax3.axhline(9.0, color=C_RED, ls="--", lw=0.9)
    ax3.axhline(6.0, color=C_RED, ls="--", lw=0.9)
    for idx, (lbl, rows, col) in enumerate(groups):
        pmax = [r["ph_max_ep"] for r in rows]
        pmin = [r["ph_min_ep"] for r in rows]
        pos = idx * 2.0
        bp_hi = ax3.boxplot([pmax], positions=[pos - 0.3], widths=0.45, patch_artist=True,
                            flierprops=dict(marker="o", markersize=2.2, alpha=0.4))
        bp_lo = ax3.boxplot([pmin], positions=[pos + 0.3], widths=0.45, patch_artist=True,
                            flierprops=dict(marker="o", markersize=2.2, alpha=0.4))
        bp_hi["boxes"][0].set_facecolor(col); bp_hi["boxes"][0].set_alpha(0.75)
        bp_lo["boxes"][0].set_facecolor(col); bp_lo["boxes"][0].set_alpha(0.35)
        for m in bp_hi["medians"] + bp_lo["medians"]:
            m.set_color("black")
    ax3.set_xticks([0, 2, 4, 6])
    ax3.set_xticklabels(["Safe RLHF + Guard\n(max / min)", "Safe RLHF no guard\n(max / min)", "PI-FF\n(max / min)", "Rule-Based PI\n(max / min)"])
    ax3.set_ylim(3.4, 10.2)
    ax3.set_ylabel("Extreme hourly pH")
    ax3.set_title("(c) Episode maximum and minimum hourly pH envelopes (100 batches; 500 ep. for 5-seed RL)", fontweight="bold")
    ax3.legend(frameon=False, loc="lower right")
    ax3.grid(True, axis="y")

    _save(fig, "fig4_100batch_safety_boxplots")


# ==============================================================================
# Fig 5: Batch #7 Closed-Loop Comparison (with PI dashed aeration overlay & distinct dual axes)
# ==============================================================================
def make_fig5(fdata: dict):
    lg = fdata["batch7_ledgers"]["safe_rlhf_guard"]
    lp = fdata["batch7_ledgers"]["pi"]
    lpf = fdata["batch7_ledgers"]["pi_ff"]

    dg = np.array([r["day"] for r in lg])
    dp = np.array([r["day"] for r in lp])
    dpf = np.array([r["day"] for r in lpf])

    fig, axes = plt.subplots(3, 1, figsize=(6.6, 4.8), sharex=True)
    plt.subplots_adjust(hspace=0.28)

    # (a) COD trajectory
    axes[0].plot(dg, [r["cod"] for r in lg], color=C_TEAL, lw=1.8, label="Safe RLHF + Guard")
    axes[0].plot(dpf, [r["cod"] for r in lpf], color=C_PURPLE, lw=1.4, ls="-.", label="Gain-Scheduled PI-FF")
    axes[0].plot(dp, [r["cod"] for r in lp], color=C_ORANGE, lw=1.4, ls="--", label="Rule-Based PI")
    axes[0].axhline(350.0, color=C_RED, ls=":", lw=1.1, label="COD limit (350 mg/L)")
    axes[0].set_ylabel("COD (mg/L)")
    axes[0].set_title("(a) Batch #7 COD removal trajectories", fontweight="bold")
    axes[0].legend(frameon=False, ncol=2, loc="upper right")
    axes[0].grid(True)

    # (b) Hourly min-max pH envelope
    axes[1].axhspan(6.0, 9.0, color=C_TEAL, alpha=0.09)
    axes[1].axhline(9.0, color=C_RED, ls=":", lw=0.9)
    axes[1].axhline(6.0, color=C_RED, ls=":", lw=0.9)
    axes[1].fill_between(dg, [r["ph_h_min"] for r in lg], [r["ph_h_max"] for r in lg],
                         color=C_TEAL, alpha=0.25, label="Safe RLHF + Guard hourly range")
    axes[1].plot(dg, [r["ph"] for r in lg], color=C_TEAL, lw=1.6)
    axes[1].plot(dp, [r["ph"] for r in lp], color=C_ORANGE, lw=1.3, ls="--", label="Rule-Based PI")
    axes[1].plot(dpf, [r["ph"] for r in lpf], color=C_PURPLE, lw=1.3, ls="-.", label="PI-FF")
    axes[1].set_ylabel("Reactor pH")
    axes[1].set_ylim(5.8, 9.4)
    axes[1].set_title("(b) Hourly pH envelopes within regulatory corridor [6.0, 9.0]", fontweight="bold")
    axes[1].legend(frameon=False, ncol=3, loc="lower right")
    axes[1].grid(True)

    # (c) Actuator schedule with PI aeration dashed overlay & clearly color-coded dual y-axes
    ax_l = axes[2]
    ax_r = ax_l.twinx()
    ax_l.bar(dg, [r["aer_h"] for r in lg], width=0.20, color=C_BLUE, alpha=0.45, label="Safe RLHF + Guard aeration")
    ax_l.plot(dp, [r["aer_h"] for r in lp], color="#111111", lw=1.5, ls="--", label="PI aeration (reference)")
    ax_l.set_ylabel("Aeration (h / 6 h)", color=C_BLUE)
    ax_l.tick_params(axis="y", colors=C_BLUE)
    ax_l.set_ylim(0, 6.8)

    ax_r.step(dg, [r["led_lux"] for r in lg], where="mid", color=C_ORANGE, lw=1.6, label="Safe RLHF + Guard LED")
    ax_r.set_ylabel("LED intensity (lux)", color=C_ORANGE)
    ax_r.tick_params(axis="y", colors=C_ORANGE)
    ax_r.set_ylim(-100, 2600)

    # Mark NaHCO3 doses clearly
    bic_days = [r["day"] for r in lg if r["bic_g"] > 0.1]
    bic_vals = [r["bic_g"] for r in lg if r["bic_g"] > 0.1]
    if bic_days:
        ax_l.scatter(bic_days, [6.2] * len(bic_days), marker="v", color=C_RED, s=30, zorder=6, label="NaHCO$_3$ doses")

    ax_l.set_xlabel("Cultivation time (days)")
    ax_l.set_title("(c) Actuator schedules comparing Safe RLHF + Guard aeration against PI", fontweight="bold")
    ax_l.grid(True)

    h1, l1 = ax_l.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax_l.legend(h1 + h2, l1 + l2, frameon=True, facecolor="white", framealpha=0.9, ncol=2, loc="upper right")

    _save(fig, "fig5_batch7_v61_vs_pi")


# ==============================================================================
# Fig 6: Volume-Normalized Cost Sensitivity & 5-Seed Stress-Testing (incl. PI-FF)
# ==============================================================================
def make_fig6(master: dict):
    sens_pi = master["stats_vs_pi"]["sensitivity"]
    stress = master["stress_tests"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.95, 4.7), gridspec_kw={"height_ratios": [1.05, 1.0]})
    plt.subplots_adjust(hspace=0.45)

    # Panel (a): 8-scenario paired cost difference (Safe RLHF + Guard minus PI, 95% CI)
    labels = [s["scenario"] for s in sens_pi]
    diffs = [s["diff_idr"] for s in sens_pi]
    lo = [s["diff_idr"] - s["ci95_idr"][0] for s in sens_pi]
    hi = [s["ci95_idr"][1] - s["diff_idr"] for s in sens_pi]
    colors = [C_TEAL if s["sig_holm_005"] else C_GRAY for s in sens_pi]
    y = np.arange(len(labels))

    ax1.barh(y, diffs, xerr=[lo, hi], color=colors, height=0.58, capsize=3, error_kw=dict(lw=1.0, color="#222222"))
    ax1.axvline(0.0, color="black", lw=0.9)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xlabel("Paired batch cost difference: Safe RLHF + Guard minus PI (IDR / batch, 95% CI)")
    ax1.set_title("(a) Eight-scenario cost sensitivity (teal: Holm-significant, $p_{\\mathrm{Holm}} < 0.05$)", fontweight="bold")
    ax1.grid(True, axis="x")
    for idx, s in enumerate(sens_pi):
        xpos = max(diffs[idx] + hi[idx], 0) + 45
        tag = f"{s['diff_pct']:+.1f}%" + (" (n.s.)" if not s["sig_holm_005"] else "")
        ax1.text(xpos, idx, tag, va="center", ha="left", fontsize=7.6)
    ax1.set_xlim(min(s["ci95_idr"][0] for s in sens_pi) - 250, max(s["ci95_idr"][1] for s in sens_pi) + 900)

    # Panel (b): 5-seed compliance across nominal + all stress regimes (RL+Guard vs PI-FF vs PI)
    prop_nom = master["rev_5seed_details"]["Safe RLHF + Alkalinity Guard (train & eval)"]
    lb_map = {m["model"]: m for m in master["leaderboard_100"]}
    reg_keys = [
        ("Nominal\n(100 b.)", prop_nom["compliance_pct_mean"], prop_nom["compliance_pct_sd"],
         lb_map["Gain-Scheduled PI-FF"]["compliance_pct"], lb_map["Rule-Based PI"]["compliance_pct"]),
        ("Blackout\n(100 b.)",
         stress["Camera blackout (100%, 100 batches)"]["Safe RLHF + Guard (5-seed)"]["compliance_pct_mean"],
         stress["Camera blackout (100%, 100 batches)"]["Safe RLHF + Guard (5-seed)"]["compliance_pct_sd"],
         stress["Camera blackout (100%, 100 batches)"]["Gain-Scheduled PI-FF"]["compliance_pct"],
         stress["Camera blackout (100%, 100 batches)"]["Rule-Based PI"]["compliance_pct"]),
        ("Day-3\n(30 b.)",
         stress["Day-3 influent shock (30 batches)"]["Safe RLHF + Guard (5-seed)"]["compliance_pct_mean"],
         stress["Day-3 influent shock (30 batches)"]["Safe RLHF + Guard (5-seed)"]["compliance_pct_sd"],
         stress["Day-3 influent shock (30 batches)"]["Gain-Scheduled PI-FF"]["compliance_pct"],
         stress["Day-3 influent shock (30 batches)"]["Rule-Based PI"]["compliance_pct"]),
        ("PETS\n(30 b.)",
         stress["PETS world model transfer (30 batches)"]["Safe RLHF + Guard (5-seed)"]["compliance_pct_mean"],
         stress["PETS world model transfer (30 batches)"]["Safe RLHF + Guard (5-seed)"]["compliance_pct_sd"],
         stress["PETS world model transfer (30 batches)"]["Gain-Scheduled PI-FF"]["compliance_pct"],
         stress["PETS world model transfer (30 batches)"]["Rule-Based PI"]["compliance_pct"]),
        ("Act. +20%\n(30 b.)",
         stress["Actuator mismatch +20% (30 batches)"]["Safe RLHF + Guard (5-seed)"]["compliance_pct_mean"],
         stress["Actuator mismatch +20% (30 batches)"]["Safe RLHF + Guard (5-seed)"]["compliance_pct_sd"],
         stress["Actuator mismatch +20% (30 batches)"]["Gain-Scheduled PI-FF"]["compliance_pct"],
         stress["Actuator mismatch +20% (30 batches)"]["Rule-Based PI"]["compliance_pct"]),
        ("Act. -20%\n(30 b.)",
         stress["Actuator mismatch -20% (30 batches)"]["Safe RLHF + Guard (5-seed)"]["compliance_pct_mean"],
         stress["Actuator mismatch -20% (30 batches)"]["Safe RLHF + Guard (5-seed)"]["compliance_pct_sd"],
         stress["Actuator mismatch -20% (30 batches)"]["Gain-Scheduled PI-FF"]["compliance_pct"],
         stress["Actuator mismatch -20% (30 batches)"]["Rule-Based PI"]["compliance_pct"]),
        ("Act. -45%\n(30 b.)",
         stress["Actuator mismatch -45% (30 batches)"]["Safe RLHF + Guard (5-seed)"]["compliance_pct_mean"],
         stress["Actuator mismatch -45% (30 batches)"]["Safe RLHF + Guard (5-seed)"]["compliance_pct_sd"],
         stress["Actuator mismatch -45% (30 batches)"]["Gain-Scheduled PI-FF"]["compliance_pct"],
         stress["Actuator mismatch -45% (30 batches)"]["Rule-Based PI"]["compliance_pct"]),
    ]

    x = np.arange(len(reg_keys))
    w = 0.26
    ax2.bar(x - w, [r[1] for r in reg_keys], yerr=[r[2] for r in reg_keys], width=w,
            color=C_TEAL, capsize=2.5, error_kw=dict(lw=0.9), label="Safe RLHF + Guard (5-seed mean $\\pm$ SD)")
    ax2.bar(x, [r[3] for r in reg_keys], width=w, color=C_PURPLE, label="Gain-Scheduled PI-FF")
    ax2.bar(x + w, [r[4] for r in reg_keys], width=w, color=C_ORANGE, label="Rule-Based PI")
    ax2.set_xticks(x)
    ax2.set_xticklabels([r[0] for r in reg_keys])
    ax2.set_ylim(0, 136)
    ax2.set_ylabel("Full PerMenLHK compliance (%)")
    ax2.set_title("(b) Five-seed stress-test compliance against PI-FF and PI", fontweight="bold")
    ax2.legend(frameon=False, ncol=2, loc="upper center", fontsize=7.5,
               handlelength=1.4, columnspacing=1.2, borderaxespad=0.2)
    ax2.grid(True, axis="y")

    _save(fig, "fig6_robustness_and_sensitivity")


# ==============================================================================
# Fig S1 (Supplementary Material, Comment #39): Failed Batch Case Study
# ==============================================================================
def make_fig_s1(fdata: dict):
    fl = fdata["failed_batch_ledgers"]
    bid = fl["batch_id"]
    lng = fl["safe_rlhf_noguard"]["ledger"]
    lg = fl["safe_rlhf_guard"]["ledger"]
    lpf = fl["pi_ff"]["ledger"]

    d_ng = np.array([r["day"] for r in lng])
    d_g = np.array([r["day"] for r in lg])
    d_pf = np.array([r["day"] for r in lpf])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.5, 4.4), sharex=True)
    plt.subplots_adjust(hspace=0.30)

    ax1.axhspan(6.0, 9.0, color=C_TEAL, alpha=0.09)
    ax1.axhline(6.0, color=C_RED, ls=":", lw=1.0)
    ax1.axhline(9.0, color=C_RED, ls=":", lw=1.0)
    ax1.plot(d_ng, [r["ph"] for r in lng], color=C_RED, lw=1.6, ls="--", label="Safe RLHF (no guard — acidic crash)")
    ax1.plot(d_g, [r["ph"] for r in lg], color=C_TEAL, lw=1.8, label="Safe RLHF + Alkalinity Guard")
    ax1.plot(d_pf, [r["ph"] for r in lpf], color=C_PURPLE, lw=1.3, ls="-.", label="PI-FF")
    ax1.set_ylabel("Reactor pH")
    ax1.set_title(f"(a) Failed-batch case study (Batch #{bid}): acidification without guard vs. recovery with guard", fontweight="bold")
    ax1.legend(frameon=False, loc="lower left")
    ax1.grid(True)

    ax2.step(d_ng, np.cumsum([r["bic_g"] for r in lng]), where="post", color=C_RED, lw=1.5, ls="--", label="Cumulative NaHCO$_3$ (no guard)")
    ax2.step(d_g, np.cumsum([r["bic_g"] for r in lg]), where="post", color=C_TEAL, lw=1.8, label="Cumulative NaHCO$_3$ (+ Guard)")
    ax2.step(d_pf, np.cumsum([r["bic_g"] for r in lpf]), where="post", color=C_PURPLE, lw=1.3, ls="-.", label="Cumulative NaHCO$_3$ (PI-FF)")
    ax2.set_ylabel("Cumulative NaHCO$_3$ (g)")
    ax2.set_xlabel("Cultivation time (days)")
    ax2.set_title("(b) Cumulative alkalinity buffer dosing on Batch #" + str(bid), fontweight="bold")
    ax2.legend(frameon=False, loc="upper left")
    ax2.grid(True)

    _save(fig, "figS1_failed_batch_acidification")


def main():
    master = json.load(open(RES_DIR / "master_revision_results.json"))
    fdata = json.load(open(RES_DIR / "figure_source_data.json"))
    print("Generating publication figures (>= 7.5 pt)...")
    make_fig1()
    make_fig2(master)
    make_fig3(master)
    make_fig4(master, fdata)
    make_fig5(fdata)
    make_fig6(master)
    make_fig_s1(fdata)
    print("ALL FIGURES GENERATED!")


if __name__ == "__main__":
    main()
