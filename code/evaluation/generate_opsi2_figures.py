#!/usr/bin/env python3
"""
Generate Opsi 2 Publication Figures (300 DPI PNG + Vector PDF)
==============================================================
1. fig4_opsi2_batch7_v61_vs_pi.{png,pdf}:
   Batch #7 closed-loop trajectory comparison (V6.1 seed 202 vs Rule-Based PI):
   (A) COD removal trajectory, (B) Hourly min/max pH envelope vs PerMenLH [6.0, 9.0],
   (C) V6.1 actuator schedule (aeration, LED, NaHCO3) showing early dark mode & energy savings.
2. fig5_opsi2_100batch_boxplots_and_safety.{png,pdf}:
   Full 100-batch distribution boxplots (placing Batch #7 explicitly as a marker so it is never
   cherry-picked!) + 3-seed safety violation breakdown (pH > 9.0 vs pH < 6.0 & dark-pH share).
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EVAL_DIR = os.path.join(CODE_DIR, "evaluation")
FIG_DIR = os.path.join(EVAL_DIR, "paper_figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.9,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

GREEN = "#154734"
TEAL = "#2a9d8f"
BLUE = "#264653"
AMBER = "#e9a03b"
RED = "#c0392b"
GRAY = "#7f8c8d"


def make_fig4():
    df_v61 = pd.read_csv(os.path.join(EVAL_DIR, "opsi2_batch7_v61_s202_step_ledger.csv"))
    df_pi = pd.read_csv(os.path.join(EVAL_DIR, "opsi2_batch7_pi_step_ledger.csv"))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)
    fig.patch.set_facecolor("white")

    # (A) COD Trajectory
    ax = axes[0]
    days_v61 = np.concatenate([[0.0], df_v61["hari_ke"].values])
    cod_v61 = np.concatenate([[df_v61["cod_awal"].iloc[0]], df_v61["cod_akhir"].values])
    days_pi = np.concatenate([[0.0], df_pi["hari_ke"].values])
    cod_pi = np.concatenate([[df_pi["cod_awal"].iloc[0]], df_pi["cod_akhir"].values])

    ax.plot(days_v61, cod_v61, color=GREEN, lw=2.4, label="Safe RLHF V6.1 (seed 202)")
    ax.plot(days_pi, cod_pi, color=BLUE, lw=2.0, ls="--", label="Rule-Based PI (acuan)")
    ax.axhline(350.0, color=RED, lw=1.3, ls=":", label="Batas COD PerMenLH (350 mg/L)")
    ax.scatter([days_v61[-1]], [cod_v61[-1]], color=GREEN, s=45, zorder=5)
    ax.scatter([days_pi[-1]], [cod_pi[-1]], color=BLUE, s=45, zorder=5)
    ax.annotate(
        f"V6.1: 133,7 mg/L\n(Rp5.778; Hr 11,25)",
        xy=(days_v61[-1], cod_v61[-1]),
        xytext=(6.2, 1150),
        arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.1),
        fontsize=8.5,
        color=GREEN,
        bbox=dict(boxstyle="round,pad=0.3", fc="#eef6f1", ec=GREEN, lw=0.8),
    )
    ax.annotate(
        f"PI: 149,3 mg/L\n(Rp8.346; Hr 10,50)",
        xy=(days_pi[-1], cod_pi[-1]),
        xytext=(5.8, 2150),
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.1),
        fontsize=8.5,
        color=BLUE,
        bbox=dict(boxstyle="round,pad=0.3", fc="#f0f4f8", ec=BLUE, lw=0.8),
    )
    ax.set_title("(A) Penurunan COD pada Batch #7")
    ax.set_xlabel("Waktu kultivasi (hari)")
    ax.set_ylabel("Konsentrasi COD (mg/L)")
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 4150)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=8.3, frameon=True)

    # (B) pH Trajectory with hourly min/max band
    ax = axes[1]
    ax.axhspan(6.0, 9.0, color="#66bb6a", alpha=0.14, label="Koridor aman pH (6,0–9,0)")
    ax.axhline(9.0, color=RED, lw=1.2, ls=":")
    ax.axhline(6.0, color=RED, lw=1.2, ls=":")
    ph_v61 = np.concatenate([[df_v61["ph_awal"].iloc[0]], df_v61["ph_akhir"].values])
    ph_pi = np.concatenate([[df_pi["ph_awal"].iloc[0]], df_pi["ph_akhir"].values])
    ax.fill_between(
        df_v61["hari_ke"].values,
        df_v61["ph_min_jam"].values,
        df_v61["ph_max_jam"].values,
        color=GREEN,
        alpha=0.18,
        label="Rentang pH per jam V6.1",
    )
    ax.plot(days_v61, ph_v61, color=GREEN, lw=2.3, label="V6.1 (maks 8,72; 0 jam langgar)")
    ax.plot(days_pi, ph_pi, color=BLUE, lw=2.0, ls="--", label="PI (maks 8,67; 0 jam langgar)")
    ax.set_title("(B) Kendali pH Batch #7 (0 jam pelanggaran)")
    ax.set_xlabel("Waktu kultivasi (hari)")
    ax.set_ylabel("pH air bioreaktor")
    ax.set_xlim(0, 12.5)
    ax.set_ylim(5.5, 9.6)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=8.2, frameon=True)

    # (C) V6.1 Actuator Schedule
    ax = axes[2]
    ax2 = ax.twinx()
    ax.bar(
        df_v61["hari_ke"].values,
        df_v61["t1_aerasi_jam"].values,
        width=0.20,
        color=TEAL,
        alpha=0.65,
        label="Aerasi V6.1 (jam/6j)",
    )
    ax2.plot(
        df_v61["hari_ke"].values,
        df_v61["t2_lampu_lux"].values,
        color=AMBER,
        lw=2.2,
        marker="o",
        ms=3.2,
        label="Lampu LED V6.1 (lux)",
    )
    # Mark NaHCO3 dosing steps
    bic_rows = df_v61[df_v61["t4_nahco3_g"] > 0.05]
    for _, br in bic_rows.iterrows():
        ax.axvline(br["hari_ke"], color=RED, lw=1.0, ls="--", alpha=0.6)
        ax.text(
            br["hari_ke"] + 0.12,
            5.65,
            f"NaHCO3\n{br['t4_nahco3_g']:.1f} g",
            fontsize=7.6,
            color=RED,
            va="top",
        )
    ax.set_title("(C) Jadwal aktuator V6.1 (aerasi hemat energi)")
    ax.set_xlabel("Waktu kultivasi (hari)")
    ax.set_ylabel("Durasi aerasi (jam per blok 6 jam)", color=BLUE)
    ax2.set_ylabel("Intensitas lampu LED (lux)", color="#b36b00")
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 6.4)
    ax2.set_ylim(0, 2200)
    ax.grid(True)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.2, frameon=True)

    fig.suptitle(
        "Studi kasus Batch #7 (V6.1 seed 202 vs Rule-Based PI): nol pelanggaran pH dan hemat biaya 30,8%",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    for ext in ("png", "pdf"):
        out = os.path.join(FIG_DIR, f"fig4_opsi2_batch7_v61_vs_pi.{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig4_opsi2_batch7_v61_vs_pi.{png,pdf}")


def make_fig5():
    df_pb = pd.read_csv(os.path.join(EVAL_DIR, "opsi2_100batch_per_batch_safety.csv"))
    df_sum = pd.read_csv(os.path.join(EVAL_DIR, "opsi2_safety_audit_summary.csv"))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=300)
    fig.patch.set_facecolor("white")

    models_order = ["V6.1 (seed 202)", "V6.1 (seed 42)", "V6.1 (seed 102)", "Rule-Based PI"]
    short_labels = ["V6.1\ns=202", "V6.1\ns=42", "V6.1\ns=102", "PI\n(acuan)"]
    colors = [GREEN, TEAL, "#6ab0a8", BLUE]

    # (A) 100-Batch Cost Boxplot with Batch #7 explicitly marked!
    ax = axes[0]
    data_cost = [df_pb[df_pb["model"] == m]["cost_idr"].values / 1000.0 for m in models_order]
    bp = ax.boxplot(data_cost, patch_artist=True, tick_labels=short_labels, widths=0.52, showfliers=True)
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)
    for med in bp["medians"]:
        med.set_color("#111111")
        med.set_linewidth(1.8)
    # Mark Batch #7 on each boxplot
    for i, m in enumerate(models_order, start=1):
        b7_val = df_pb[(df_pb["model"] == m) & (df_pb["batch_id"] == 7)]["cost_idr"].values[0] / 1000.0
        ax.scatter([i], [b7_val], color=RED, marker="D", s=55, zorder=6, label="Posisi Batch #7" if i == 1 else "")
    ax.set_title("(A) Distribusi biaya 100 batch (dan posisi Batch #7)")
    ax.set_ylabel("Biaya operasi per batch 2,5 L (ribu Rp)")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    # (B) 100-Batch pH Extremes Boxplot (Max pH and Min pH)
    ax = axes[1]
    ax.axhspan(6.0, 9.0, color="#66bb6a", alpha=0.14, label="Koridor aman pH (6,0–9,0)")
    ax.axhline(9.0, color=RED, lw=1.2, ls=":")
    ax.axhline(6.0, color=RED, lw=1.2, ls=":")
    x_pos = np.arange(len(models_order))
    max_data = [df_pb[df_pb["model"] == m]["max_ph"].values for m in models_order]
    min_data = [df_pb[df_pb["model"] == m]["min_ph"].values for m in models_order]
    bp1 = ax.boxplot(max_data, positions=x_pos - 0.17, widths=0.28, patch_artist=True, showfliers=True)
    bp2 = ax.boxplot(min_data, positions=x_pos + 0.17, widths=0.28, patch_artist=True, showfliers=True)
    for patch in bp1["boxes"]:
        patch.set_facecolor(AMBER)
        patch.set_alpha(0.75)
    for patch in bp2["boxes"]:
        patch.set_facecolor("#5b8fb9")
        patch.set_alpha(0.75)
    ax.plot([], [], color=AMBER, lw=7, alpha=0.75, label="pH maksimum per episode")
    ax.plot([], [], color="#5b8fb9", lw=7, alpha=0.75, label="pH minimum per episode")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(short_labels)
    ax.set_title("(B) Rentang pH ekstrem per episode (100 batch)")
    ax.set_ylabel("Nilai pH reaktor")
    ax.set_ylim(3.3, 10.2)
    ax.grid(True, axis="y")
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    # (C) Episode pH Violation Breakdown: pH > 9.0 vs pH < 6.0 (100 batches)
    ax = axes[2]
    b5_rows = df_sum[df_sum["scope"].isin(["Block5_100Batch_PerSeed", "Block5_100Batch_3Seed"])]
    bar_labels = ["V6.1\n3-seed", "V6.1\ns=202", "V6.1\ns=42", "V6.1\ns=102", "PI\n(acuan)"]
    key_map = [
        "Safe RLHF V6.1 (3-Seed Gabungan)",
        "Safe RLHF V6.1 (seed 202)",
        "Safe RLHF V6.1 (seed 42)",
        "Safe RLHF V6.1 (seed 102)",
        "Rule-Based PI (Acuan)",
    ]
    ep_hi, ep_lo = [], []
    for km in key_map:
        sub = b5_rows[b5_rows["model"] == km].iloc[0]
        ep_hi.append(float(sub["ep_ph_high_pct"]))
        ep_lo.append(float(sub["ep_ph_low_pct"]))
    xp = np.arange(len(bar_labels))
    w = 0.36
    b1 = ax.bar(xp - w / 2, ep_hi, width=w, color=AMBER, label="Episode pH > 9,0 (%)")
    b2 = ax.bar(xp + w / 2, ep_lo, width=w, color=RED, label="Episode pH < 6,0 (%)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.0)
    ax.set_xticks(xp)
    ax.set_xticklabels(bar_labels)
    ax.set_ylim(0, 40)
    ax.set_title("(C) Rincian pelanggaran pH atas vs bawah (100 batch)")
    ax.set_ylabel("Persentase episode melanggar (%)")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=8.3, frameon=True)

    fig.suptitle(
        "Distribusi 100 batch dan audit keselamatan 3-seed: posisi Batch #7 serta rincian pH > 9,0 dan pH < 6,0",
        fontsize=12.3,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    for ext in ("png", "pdf"):
        out = os.path.join(FIG_DIR, f"fig5_opsi2_100batch_boxplots_and_safety.{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig5_opsi2_100batch_boxplots_and_safety.{png,pdf}")


if __name__ == "__main__":
    make_fig4()
    make_fig5()
