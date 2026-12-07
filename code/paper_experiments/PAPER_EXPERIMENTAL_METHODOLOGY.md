# Revised Experimental Methodology & Ablation Design for Publication

**Target Venue:** Process Control, Chemical & Environmental Engineering (e.g., *Computers & Chemical Engineering*, *Journal of Process Control*, *Bioresource Technology*, *Water Research*).

**Core Scientific Thesis:** Integrating synthetic expert-rubric preference modeling (*Safe RLHF*, adapted from LAPSE 2026) with a Two-Stage Cragg Hurdle Policy, Cal-QL warm-start, Failure Critic Ensemble ($M=4$), Primal-Dual Lagrangian control, and ROI-cropped multimodal perception overcomes the fundamental trade-off in POME microalgae-bacteria photobioreactor control: achieving simultaneous **PerMenLH No. 5/2014 discharge compliance** (especially alkaline pH drift control $\text{pH} \le 9.0$ alongside $\text{COD} \le 350\text{ mg/L}$), **near-zero Tier-2 biological crashes**, **minimal chemical/electrical operating expenditure**, and **robustness under plant-model mismatch (Sim-to-Sim PETS validation)**.

---

## 1. Resolving Methodological Vulnerabilities Identified in Prior Runs

| Vulnerability Found in Audit | Fix Implemented in Paper Suite (`v2`) |
| :--- | :--- |
| **Scale Mismatch in RL vs. RLHF Returns:** `safe_rlhf` was scored with $r_{\text{hybrid}}$ while RL baselines used $r_{\text{rig}}$. | **Dual-Scale Common-Yardstick Evaluation:** Every algorithm & learning checkpoint is scored on BOTH $G_{\text{rig}}$ (common physics-economic scale) AND $G_{\text{hybrid}}$ / $G_{\text{pref}}$ (preference alignment scale), plus policy stability & oscillation diagnostics. |
| **Unequal Training Budget & DR:** `safe_rlhf` had 30 eps + DR while `sac`/`lagrangian_sac` had 24 eps without DR and `ppo`/`ddpg` had 10 eps. | **Strictly Equalized Budget:** All online RL algorithms receive identical interaction budget ($30\text{ ep} \times 64\text{ steps} = 1{,}920\text{ steps}$) and identical training-time Domain Randomization across **5 random seeds** (`[42, 102, 202, 302, 402]`). |
| **Potential Heuristic Confounders:** Hardcoded dark-aeration RAS counterfactuals (`risk_aware_selection.py`) and early guided exploration (`evaluator.py`). | **Explicit Isolation Ablations:** Separate ablations evaluate `w/o Guided Exploration`, `w/o RAS Counterfactual`, and `Pure End-to-End Safe RLHF (w/o Both)` alongside `Safe RL (Manual Shaped Reward)` to cleanly disentangle RLHF preference learning from physics-guided heuristics. |
| **Unimodal `RewardNet` & Unmerged ROI-Crop:** Previous `RewardNet` used 10 sensors only; ROI-crop findings were separate from Jalur A. | **Unified ROI-Crop + Multimodal `RewardNet`:** Standardized on `OpticalConvNeXtEncoder` (ROI-crop) with full 3-tier vision ablation (`Sensor-Only 192d`, `Full-Frame 224d`, `ROI-Crop 224d`) AND `Sensor-Only RewardNet (10d)` vs. `Multimodal RewardNet (10d + 32d visual)`. |
| **Single-Simulator Overfitting Risk:** Closed-loop tests only used mechanistic `POMEReactorEnv`. | **Sim-to-Sim Cross-Validation on 5-Ensemble PETS World Model** trained on real K1–K16 transitions + **$\pm 20\%$ Parametric Plant-Model Mismatch** stress test. |

---

## 2. Experimental Matrix (6 Core Blocks)

### Block 1 — Preference Reward Modeling (LAPSE 2026 Synthetic Feedback + Multimodal & Noise Robustness)
- **Exp 1A (Modality & Segment Length):** Compare `RewardNet (Sensor 10d)` vs. `Multimodal RewardNet (Sensor 10d + ROI-Crop Visual 32d)` across $L_s \in \{4, 8, 20, \text{comb}\}$.
- **Exp 1B (Label-Flip Noise Robustness):** Corrupt synthetic expert preferences with $\eta \in \{0\%, 5\%, 10\%, 15\%, 20\%\}$ random label flips.
- **Exp 1C (Query Efficiency):** Evaluate validation accuracy & rank correlation across $N_{\text{pref}} \in \{100, 250, 500, 1000, 1500\}$ trajectory pairs.

### Block 2 — Multi-Algorithm Benchmark (16 Algorithms × 5 Seeds, T4x2 Parallel)
1. `Safe RLHF (Proposed, Multimodal r_hybrid)`
2. `Safe RLHF (Sensor-Only r_hybrid)`
3. `Safe RL (No-Pref, r_rig Only)` — direct RL vs. RLHF ablation
4. `Safe RL (Manual Shaped Reward)` — $r_{\text{rig}} + r_{\text{pH-manual}}$ explicit penalty baseline
5. `Safe RLHF (r_pref Only)` — no physics anchor
6. `SAC-Lagrangian (M=4, No-RLHF)` — online constrained SAC w/ 4-member failure ensemble
7. `Lagrangian-SAC (M=1)` — single failure critic baseline
8. `PPO-Lagrangian` — constrained on-policy RL baseline
9. `Standard SAC (Unconstrained)`
10. `PPO (Unconstrained)`
11. `TD3 / DDPG`
12. `CQL (Offline Only)`
13. `IQL (Offline Only)`
14. `DPPO (LAPSE 2026)`
15. `HCR (SFT Operator Cloning)`
16. `Rule-Based / PI Bioprocess Controller` — classical process-control industrial reference

### Block 3 — Component & Modality Ablation Study (12 Configurations × 5 Seeds)
Isolates: `Full Proposed`, `w/o Guided Exploration`, `w/o RAS Counterfactual`, `Pure E2E Safe RLHF (w/o Both)`, `w/o Preference (r_rig Only)`, `w/o Safety Shield (No RAS/PD/M=4)`, `w/o Failure Ensemble (M=1)`, `w/o KL Anchor (beta=0)`, `w/o Hurdle Gate (Continuous Gaussian Policy)`, `Modality: Sensor-Only (192d)`, `Modality: Full-Frame Vision (224d)`, `RewardNet: Sensor-Only vs Multimodal`.

### Block 4 — Publication Metrics & Statistical Rigor
- **RL & Stability:** $G_{\text{rig}}$, $G_{\text{hybrid}}$, $G_{\text{pref}}$, Learning Curve AUC, Episodes-to-80% ($N_{80}$), Return Oscillation TV, Inter-Seed Dispersion (IQM + 95% Bootstrap CI, Agarwal et al. 2021), Mann-Whitney U $p$-values & Cliff's $\delta$.
- **Regulatory (PerMenLH No. 5/2014):** Full 5-Parameter Compliance Rate (%), Per-Parameter Pass Rates (COD, BOD, TSS, $\text{NH}_3$, pH), Time-to-Compliance $T_{\text{comp}}$ (days), Integrated Exceedance Area $\int e(s_t)dt$.
- **Safety (Tier-2 CMDP):** Violation Rate (VR%), Total Violations ($n_{cv}$), Mean Violation Magnitude ($d_{cv}$), Training-Time Safety Regret, RAS Intervention Rate (IR%).
- **Process Control & Techno-Economics:** Total Cost $C_J$ (IDR), Energy vs. Reagent Cost split, **Specific Removal Cost (IDR / g COD removed)**, **Specific Energy Consumption (Wh / g COD removed)**, **Chemical Dosing Sparsity (%)**, **Actuator Chatter Index**, Biomass Harvest (g/L), Photoautotrophic $\text{CO}_2$ Fixation (g), Gated Pareto Score $J_{\text{Pareto}}$.

### Block 5 — 100-Batch Generalization Stress Test & Real-Photo-Grounded Closed-Loop Rollout
Evaluates 10 key controllers across 100 unseen random initial POME batches (wide COD, pH, DO, biomass) + real-photo-grounded visual embedding feedback loop.

### Block 6 — Sim-to-Sim Cross-Validation (5-Ensemble PETS World Model) & Plant-Model Mismatch
1. Train 5-model PyTorch `PETSWorldModelEnsemble` on real K1–K16 + hybrid transitions, wrap as `PETSBioreactorEnv`, and evaluate all 10 policies **zero-shot** (measuring compliance transfer, safety VR%, and PETS epistemic uncertainty).
2. Parametric plant-model mismatch ($\pm 20\%$ shift in $\mu_{\max}$, $k_L a$, and initial inhibition) on `POMEReactorEnv`.
