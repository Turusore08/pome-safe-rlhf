#!/usr/bin/env python3
"""Generate 300 DPI PNG + Vector PDF for Opsi 3 Uniform 100-Batch Benchmark (All RL + NMPC + PI-FF + PI)."""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EVAL_DIR = "code/evaluation"
FIG_DIR = os.path.join(EVAL_DIR, "paper_figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

df = pd.read_csv(os.path.join(EVAL_DIR, "opsi3_uniform_100batch_leaderboard.csv"))

# Select the 14 distinct canonical rows (exclude individual s=42 / s=102 duplicates since 3-seed mean + s=202 are shown)
drop_models = {"Safe RLHF V6.1 (seed 42)", "Safe RLHF V6.1 (seed 102)"}
df_plot = df[~df["model"].isin(drop_models)].copy()

short_map = {
    "Mechanistic NMPC (H=24 jam)": "NMPC (H=24j)",
    "Gain-Scheduled / Feedforward PI (PI-FF)": "PI-FF (klasik+)",
    "Rule-Based PI (Acuan klasik)": "Rule-Based PI",
    "Safe RLHF V6.1 (seed 202)": "V6.1 (seed 202)",
    "Safe RLHF V6.1 (rata-rata 3 seed)": "V6.1 (3-seed)",
    "Lagrangian-SAC (M=1)": "Lag-SAC (M=1)",
    "DPPO (preferensi langsung)": "DPPO",
    "HCR / SFT (Mirda et al., 2026)": "HCR (Mirda 26)",
    "CQL (offline saja)": "CQL (offline)",
    "Safe RLHF V5 Post-Fix": "V5 Post-Fix",
    "Safe RLHF No-Pref (r_rig saja)": "No-Pref (r_rig)",
    "Standard SAC (tanpa kendala)": "Standard SAC",
    "IQL (offline saja)": "IQL (offline)",
    "PPO-Lagrangian": "PPO-Lagrangian",
    "PPO (tanpa kendala)": "PPO",
    "SAC-Lagrangian (M=4, No-RLHF)": "SAC-Lag (M=4)",
    "TD3 / DDPG": "TD3 / DDPG",
}
df_plot["short"] = df_plot["model"].map(lambda x: short_map.get(x, x))
df_plot = df_plot.sort_values("pareto_mean", ascending=True)

fam_color = {
    "Kontrol optimal berbasis model": "#1f4e79",
    "Kontrol proses klasik": "#2c7da0",
    "Safe RLHF usulan": "#154734",
    "RL sadar kendala": "#2a9d8f",
    "RL preferensi offline": "#e9a03b",
    "Behavioral cloning operator": "#d97706",
    "RL offline": "#9ca3af",
    "Safe RLHF pendahulu": "#6b7280",
    "Ablasi tanpa preferensi": "#94a3b8",
    "RL tanpa kendala": "#c0392b",
}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 6.4), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.0]})
fig.patch.set_facecolor("white")

# Panel (A): Official Pareto Score Horizontal Bar Chart across all 17 models
y = np.arange(len(df_plot))
colors = [fam_color.get(f, "#666666") for f in df_plot["family"]]
bars = ax1.barh(y, df_plot["pareto_mean"], color=colors, alpha=0.88, height=0.68)
ax1.set_yticks(y)
ax1.set_yticklabels(df_plot["short"], fontsize=9.0)
ax1.set_xlabel("Skor Pareto resmi deterministik (0–100, 100 batch acak)")
ax1.set_title("(A) Peringkat Pareto seragam: NMPC, PI, V6.1, dan baseline RL")
ax1.set_xlim(0, 106)
ax1.grid(True, axis="x")
for bar, (_, r) in zip(bars, df_plot.iterrows()):
    w = bar.get_width()
    ax1.text(w + 1.1, bar.get_y() + bar.get_height() / 2, f"{w:.1f} ({r['compliance_pct']:.0f}% patuh)", va="center", fontsize=8.0, color="#222222")

# Panel (B): Cost vs Compliance Trade-Off Scatter (key models <= Rp25k so main trade-off is crystal clear)
sub_sc = df_plot[df_plot["cost_mean_idr"] <= 25000].copy()
for _, r in sub_sc.iterrows():
    col = fam_color.get(r["family"], "#555555")
    sz = 130 if r["short"] in ("NMPC (H=24j)", "PI-FF (klasik+)", "Rule-Based PI", "V6.1 (seed 202)", "Lag-SAC (M=1)") else 60
    mk = "*" if r["short"] == "V6.1 (seed 202)" else ("D" if "PI" in r["short"] or "NMPC" in r["short"] else "o")
    ax2.scatter(r["cost_mean_idr"] / 1000.0, r["compliance_pct"], s=sz, color=col, marker=mk, edgecolors="#111111", lw=0.7, zorder=5)

label_offsets = {
    "NMPC (H=24j)": (-1.6, -13.0),
    "PI-FF (klasik+)": (-4.4, 5.5),
    "Rule-Based PI": (1.4, 4.5),
    "V6.1 (seed 202)": (2.2, -3.0),
    "V6.1 (3-seed)": (1.8, -5.0),
    "Lag-SAC (M=1)": (2.8, -3.5),
    "PPO-Lagrangian": (-5.5, 6.0),
    "HCR (Mirda 26)": (1.6, 1.0),
    "DPPO": (-2.5, 11.5),
    "V5 Post-Fix": (1.6, 5.0),
}
for _, r in sub_sc.iterrows():
    if r["short"] in label_offsets:
        dx, dy = label_offsets[r["short"]]
        ax2.annotate(
            f"{r['short']}\n(Rp{r['cost_mean_idr']/1000:.1f}rb; {r['compliance_pct']:.0f}%)",
            xy=(r["cost_mean_idr"] / 1000.0, r["compliance_pct"]),
            xytext=(r["cost_mean_idr"] / 1000.0 + dx, r["compliance_pct"] + dy),
            fontsize=7.6,
            color="#1a1a1a",
            arrowprops=dict(arrowstyle="-", color="#777777", lw=0.6),
        )

ax2.set_title("(B) Trade-off biaya vs kepatuhan PerMenLH (kiri-atas ideal)")
ax2.set_xlabel("Biaya operasi rerata per batch 2,5 L (ribu Rp)")
ax2.set_ylabel("Kepatuhan penuh PerMenLH (%)")
ax2.set_xlim(0, 25.5)
ax2.set_ylim(-5, 107)
ax2.grid(True)
ax2.text(
    0.46, 0.42,
    "Catatan: Standard SAC (Rp45,7 rb; 14%) di luar sumbu X.\nKiri-atas = paling hemat dan paling patuh.",
    transform=ax2.transAxes,
    fontsize=7.8,
    color="#444444",
    bbox=dict(boxstyle="round,pad=0.3", fc="#f8f7f4", ec="#cccccc", lw=0.8),
)

fig.suptitle(
    "Benchmark seragam 100 batch resmi: kontrol berbasis model (NMPC/PI-FF) vs Safe RLHF V6.1 vs 11 baseline RL",
    fontsize=12.2,
    fontweight="bold",
    y=0.985,
)
plt.tight_layout(rect=[0, 0, 1, 0.94])
for ext in ("png", "pdf"):
    out = os.path.join(FIG_DIR, f"fig6_opsi3_uniform_benchmark.{ext}")
    fig.savefig(out, dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved fig6_opsi3_uniform_benchmark.{png,pdf}")
