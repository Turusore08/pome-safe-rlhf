#!/usr/bin/env python3
"""
Builds the 100% Self-Contained Kaggle T4x2 Publication Notebook & Kaggle API Upload Package.

Outputs in `<repo_root>/kaggle_paper_benchmark/`:
  1. pome_safe_rlhf_paper_experiments.ipynb  (Self-contained Kaggle notebook, ~90 KB)
  2. kernel-metadata.json                    (Kaggle API metadata linked to melekbengi/data-kultivasi-mikroalga-k1-16)
  3. upload_to_kaggle.sh                     (1-command uploader using local ~/.kaggle/kaggle.json)
"""

import os
import io
import json
import lzma
import tarfile
import base64
import hashlib
from pathlib import Path
from typing import List, Dict, Any

CODE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = CODE_DIR.parent
OUT_DIR = REPO_ROOT / "kaggle_paper_benchmark"

# Exact audited Python modules bundled cleanly into /kaggle/working/pome_code/
BUNDLE_FILES = [
    "config.py",
    "models/__init__.py",
    "models/bioprocess_core.py",
    "models/critics.py",
    "models/pets_world_model.py",
    "models/policy_sft.py",
    "models/reward_net.py",
    "models/vision_encoder.py",
    "environment/__init__.py",
    "environment/bioprocess_dynamics.py",
    "environment/pome_reactor_env.py",
    "environment/reward_rig.py",
    "safety/__init__.py",
    "safety/primal_dual.py",
    "safety/risk_aware_selection.py",
    "rl/__init__.py",
    "rl/cal_ql.py",
    "rl/dppo.py",
    "rl/replay_buffer.py",
    "rl/sac_kl.py",
    "data/__init__.py",
    "data/cleaning.py",
    "data/windowing.py",
    "data/offline_dataset.py",
    "training/__init__.py",
    "training/train_sft.py",
    "preference/__init__.py",
    "preference/labeling_rubric.py",
    "preference/segment_sampler.py",
    "preference/train_reward.py",
    "evaluation/__init__.py",
    "evaluation/metrics.py",
    "utils/__init__.py",
    "utils/gpu_optimizer.py",
    "paper_experiments/__init__.py",
    "paper_experiments/multimodal_data_vision.py",
    "paper_experiments/multimodal_reward_suite.py",
    "paper_experiments/process_metrics_and_stats.py",
    "paper_experiments/controllers_and_trainers.py",
    "paper_experiments/pets_sim2sim_validator.py",
    "paper_experiments/paper_figures_and_latex.py",
    "paper_experiments/run_paper_suite.py",
]


def _pack_code_bundle() -> tuple[str, str, int]:
    tar_buf = io.BytesIO()
    count = 0
    with tarfile.open(fileobj=tar_buf, mode="w") as tar:
        for rel in BUNDLE_FILES:
            full = CODE_DIR / rel
            if full.exists():
                tar.add(str(full), arcname=rel)
                count += 1
            elif rel.endswith("__init__.py"):
                info = tarfile.TarInfo(name=rel)
                info.size = 0
                tar.addfile(info, io.BytesIO(b""))
                count += 1
    raw_xz = lzma.compress(tar_buf.getvalue(), preset=9)
    sha256 = hashlib.sha256(raw_xz).hexdigest()
    b64 = base64.b64encode(raw_xz).decode("ascii")
    return b64, sha256, count


def _md_cell(text: str, cid: str) -> Dict[str, Any]:
    lines = [line + "\n" for line in text.rstrip("\n").split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "markdown", "id": cid, "metadata": {}, "source": lines}


def _code_cell(code: str, cid: str) -> Dict[str, Any]:
    lines = [line + "\n" for line in code.rstrip("\n").split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "id": cid,
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def build_notebook() -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    b64_payload, sha256, n_files = _pack_code_bundle()

    # Keep payload compact (single string avoids thousands of JSON array overhead bytes)
    b64_lines = b64_payload

    cells: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Cell 0: Title & Paper Experimental Design Overview
    # ------------------------------------------------------------------
    cells.append(_md_cell("""# POME Safe Offline-to-Online RLHF — Publication-Grade Experimental Suite (Kaggle T4x2)

**Target Venue:** Process Control, Chemical & Environmental Engineering (*Computers & Chemical Engineering*, *Journal of Process Control*, *Bioresource Technology*, *Water Research*).

**Dataset:** `melekbengi/data-kultivasi-mikroalga-k1-16` (16 water-quality & environmental IoT sensors + photobioreactor photography, 2.5 L *Chlorella vulgaris* POME cultivation rig).

---

### Complete 7-Block Experimental Protocol (Resolving Mentor & Reviewer-2 Requirements)

| Block | Scientific Objective | Key Outputs |
| :---: | :--- | :--- |
| **Block 0** | Multimodal Ingestion & Vision Encoders (`OpticalConvNeXtEncoder` ROI-Crop vs `VisionEncoder` Full-Frame vs Sensor-Only 192d) | Held-out ID/OOD Vision $R^2$, 3 aligned `d_hist` corpora, Real-Photo Eval Bank |
| **Block 1** | **Preference Reward Modeling (LAPSE 2026+):** Sensor-Only (10d) vs **Multimodal RewardNet (10d + 32d ROI-Crop)** across $L_s \\in \\{4,8,20,\\text{comb}\\}$, plus **0–20% label-flip noise robustness** & **query efficiency** ($N_{\\text{pref}}$) | `block1*.csv`, **Fig. 2** |
| **Block 2** | **Equalized 16-Algorithm Benchmark $\\times$ 5 Seeds (Dual-GPU T4x2):** Includes `Safe RLHF (MM)`, `Safe RLHF (Sens)`, `Safe RL (No-Pref)`, `Safe RL (Manual Shaped)`, `SAC-Lagrangian (M=4)`, `Lagrangian-SAC (M=1)`, `PPO-Lagrangian`, `Standard SAC`, `PPO`, `TD3/DDPG`, `CQL`, `IQL`, `DPPO`, `HCR`, `Rule-Based PI` with **dual-scale reward tracking** ($G_{\\text{rig}}$ & $G_{\\text{hybrid}}$) + policy stability diagnostics | `block2*.csv/json`, **Fig. 1, Fig. 3, Fig. 5** |
| **Block 3** | **12-Config Component & Modality Ablation Study $\\times$ 5 Seeds:** Explicitly isolates **Pure End-to-End Safe RLHF** (`w/o Guided Exploration`, `w/o RAS Counterfactual`, `w/o Both`), `w/o Preference`, `w/o Safety Shield`, `M=1 vs M=4`, `w/o KL`, `w/o Hurdle Gate (Continuous Box)`, `Sensor-Only`, `Full-Frame Vision`, and `Multimodal RewardNet` | `block3_ablation_study.csv`, **Fig. 4** |
| **Block 4** | **Process-Control Metrics & Statistical Rigor:** PerMenLH No. 5/2014 5-parameter breakdown, Specific Cost (IDR/g COD), Specific Energy (Wh/g COD), Chemical Dosing Sparsity (%), Chatter Index, Rliable IQM + 95% Bootstrap CI, Mann-Whitney U, Wilcoxon, Cliff's $\\delta$ | `block4_statistical_significance.csv`, **5 LaTeX `.tex` Tables** |
| **Block 5** | **100-Batch Unseen Generalization Stress Test** + Real-Photo-Grounded Closed-Loop Rollout across 10 controllers | `block5_generalist_100_*.csv`, **Fig. 6** |
| **Block 6** | **Zero-Shot Sim-to-Sim Cross-Validation on 5-Ensemble PyTorch PETS World Model** (fitted to real K1–K16 transitions) + **$\\pm 20\\%$ Parametric Plant-Model Mismatch** | `block6_sim2sim_*.csv`, **Fig. 7** |
| **Block 7** | 16-Day Closed-Loop State & Actuator Profiles ($T_1$–$T_5$), LaTeX Tables, & 1-Click ZIP Export | **Fig. 8**, `pome_safe_rlhf_paper_results.zip` |

> **Hardware Tip:** In Kaggle Notebook settings, select **Accelerator: GPU T4 x2** and **Internet: On**. Estimated full 5-seed runtime on T4x2: **~45–75 minutes**. Set `FAST_DEBUG = True` in Cell 1 for a 2-minute smoke test.
""", "cell_00_title"))

    # ------------------------------------------------------------------
    # Cell 1: Environment, GPU T4x2 Setup & Global Run Configuration
    # ------------------------------------------------------------------
    cells.append(_code_cell("""# ==============================================================================
# CELL 1: Hardware Verification (Kaggle T4x2), Dependencies & Experiment Config
# ==============================================================================
import os, sys, json, time, copy, shutil, warnings
warnings.filterwarnings("ignore")

# Ensure gymnasium is available on Kaggle
try:
    import gymnasium
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "gymnasium"])
    import gymnasium

import numpy as np
import pandas as pd
import torch
from IPython.display import display, Image as IPyImage

# --------------------- MASTER EXPERIMENT CONTROLS ---------------------
FAST_DEBUG = False                     # Set True for quick ~2-min smoke test
SEEDS = [42, 102] if FAST_DEBUG else [42, 102, 202, 302, 402]
N_GENERALIST_BATCHES = 12 if FAST_DEBUG else 100
N_SIM2SIM_BATCHES = 8 if FAST_DEBUG else 30
VISION_EPOCHS = 8 if FAST_DEBUG else 28
PETS_EPOCHS = 10 if FAST_DEBUG else 60

WORK_DIR = "/kaggle/working" if os.path.exists("/kaggle/working") else os.getcwd()
CODE_ROOT = os.path.join(WORK_DIR, "pome_code")
OUTPUT_DIR = os.path.join(WORK_DIR, "paper_outputs")
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
TEX_DIR = os.path.join(OUTPUT_DIR, "latex_tables")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TEX_DIR, exist_ok=True)

n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
DEVICES = [torch.device(f"cuda:{i}") for i in range(n_gpus)] if n_gpus > 0 else [torch.device("cpu")]

print("=" * 80)
print(f"PyTorch {torch.__version__} | GPUs Detected: {n_gpus}")
for i in range(n_gpus):
    props = torch.cuda.get_device_properties(i)
    print(f"  -> cuda:{i}: {props.name} ({props.total_memory / 1e9:.1f} GB)")
print(f"FAST_DEBUG={FAST_DEBUG} | SEEDS={SEEDS} | Generalist={N_GENERALIST_BATCHES} | Sim2Sim={N_SIM2SIM_BATCHES}")
print(f"OUTPUT_DIR={OUTPUT_DIR}")
print("=" * 80)
""", "cell_01_setup"))

    # ------------------------------------------------------------------
    # Cell 2: Bootstrap Audited Bioprocess Core & Paper Experiment Modules
    # ------------------------------------------------------------------
    cells.append(_md_cell("""## Bootstrap Audited Bioprocess Core & Paper Modules
Unpacks the exact, literature-verified 2.5 L *Chlorella vulgaris* biokinetics core (`bioprocess_core.py`, `bioprocess_dynamics.py`, `reward_rig.py`, `pome_reactor_env.py`, `pets_world_model.py`, `policy_sft.py`, `critics.py`, `cal_ql.py`, `sac_kl.py`, `dppo.py`, `primal_dual.py`, `risk_aware_selection.py`) together with the revised publication experiment modules into `/kaggle/working/pome_code/` with SHA-256 integrity verification.""", "cell_02_md"))

    cells.append(_code_cell(f"""# ==============================================================================
# CELL 2: Self-Contained Audited Code Unpacker (LZMA + SHA-256 Verified)
# ==============================================================================
import io, lzma, tarfile, base64, hashlib

BUNDLE_SHA256 = "{sha256}"
BUNDLE_B64 = "{b64_lines}"

raw_xz = base64.b64decode(BUNDLE_B64)
actual_sha = hashlib.sha256(raw_xz).hexdigest()
assert actual_sha == BUNDLE_SHA256, f"SHA-256 mismatch: {{actual_sha}} != {{BUNDLE_SHA256}}"

os.makedirs(CODE_ROOT, exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(lzma.decompress(raw_xz)), mode="r:") as tar:
    tar.extractall(path=CODE_ROOT)

if CODE_ROOT not in sys.path:
    sys.path.insert(0, CODE_ROOT)

print(f"Unpacked {n_files} verified Python modules into {{CODE_ROOT}} (SHA-256 OK).")

# Import publication modules
from paper_experiments.multimodal_data_vision import build_real_offline_corpora, RealPhotoEmbeddingMatcher
from paper_experiments.multimodal_reward_suite import run_block1_reward_model_study, MultimodalTriRewardEvaluator
from paper_experiments.controllers_and_trainers import train_unified_agent, evaluate_policy_unified
from paper_experiments.process_metrics_and_stats import compute_iqm_bootstrap_ci, statistical_comparison
from paper_experiments.pets_sim2sim_validator import train_pets_world_model_for_sim2sim, PETSBioreactorEnv, PerturbedPOMEReactorEnv
from paper_experiments.run_paper_suite import (
    get_main_benchmark_configs,
    get_ablation_configs,
    _aggregate_curves,
    _summarize_config_runs,
)
from paper_experiments.paper_figures_and_latex import (
    plot_fig1_rl_vs_rlhf_curves,
    plot_fig2_reward_model_study,
    plot_fig3_benchmark_rliable_pareto,
    plot_fig4_ablation_study,
    plot_fig5_process_control_metrics,
    plot_fig6_generalist_100,
    plot_fig7_sim2sim_pets,
    plot_fig8_closedloop_trajectories,
    export_latex_tables,
)
print("All paper experiment modules imported successfully!")
""", "cell_02_unpack"))

    # ------------------------------------------------------------------
    # Cell 3: Block 0 — Dataset Discovery & Multimodal Vision Encoders
    # ------------------------------------------------------------------
    cells.append(_md_cell("""## Block 0 — Dataset Discovery, Vision Encoders (`OpticalConvNeXt` ROI-Crop vs Full-Frame), & Offline Corpora
Automatically scans `/kaggle/input/data-kultivasi-mikroalga-k1-16` for `GABUNGAN_sensor_jam.csv` and broth imagery (`FOTO_crop_K1-K16`, `FOTO1_crop_K1-K16`, `foto/`). If pre-cropped folders are absent, automatic center-ROI vessel cropping is applied seamlessly so the **3-tier modality ablation** (`Sensor-Only 192d`, `Full-Frame 224d`, `ROI-Crop 224d`) always runs cleanly.""", "cell_03_md"))

    cells.append(_code_cell("""# ==============================================================================
# CELL 3 (BLOCK 0): Dataset Discovery, Vision Encoders & Offline Corpora
# ==============================================================================
t_b0 = time.time()
corpora = build_real_offline_corpora(
    explicit_dataset_root=None,
    cache_dir=os.path.join(OUTPUT_DIR, "cache"),
    vision_epochs=VISION_EPOCHS,
    device=DEVICES[0],
)
ds_roi = corpora["datasets"].get("roi_crop") or corpora["datasets"].get("full_frame")
ds_full = corpora["datasets"].get("full_frame") or ds_roi
venc_roi = corpora["vision_encoders"].get("roi_crop")
venc_full = corpora["vision_encoders"].get("full_frame")
photo_matcher = RealPhotoEmbeddingMatcher(corpora.get("photo_eval_bank"))

print("Discovered Dataset Paths:", json.dumps(corpora["paths"], indent=2))
print("Vision Encoder Metrics  :", json.dumps(corpora["vision_stats"], indent=2))
print(f"Offline Corpus Sizes    : ROI-Crop={len(ds_roi)}, Full-Frame={len(ds_full)} transitions")
print(f"Real-Photo Eval Bank    : Enabled={photo_matcher.enabled}")
print(f"Block 0 completed in {(time.time() - t_b0)/60.0:.2f} min.")
""", "cell_03_block0"))

    # ------------------------------------------------------------------
    # Cell 4: Block 1 — Preference Reward Modeling (Multimodal + Noise + Queries)
    # ------------------------------------------------------------------
    cells.append(_md_cell("""## Block 1 — Preference Reward Modeling (LAPSE 2026+ Synthetic Feedback)
1. **Exp 1A (Modality $\\times$ Segment Horizon):** Compares `Sensor-Only RewardNet (10d + 5a)` vs **`Multimodal RewardNet (10d + 32d ROI-Crop Visual + 5a)`** across $L_s \\in \\{4, 8, 20, \\text{comb}\\}$.
2. **Exp 1B (Label-Flip Noise Robustness):** Corrupts synthetic expert preferences with $\\eta \\in \\{0\\%, 5\\%, 10\\%, 15\\%, 20\\%\\}$ random flips to validate robustness to imperfect human annotators.
3. **Exp 1C (Query Efficiency):** Evaluates clean validation accuracy across $N_{\\text{pref}} \\in \\{100, 250, 500, 1000, 1500\\}$ preference pairs.""", "cell_04_md"))

    cells.append(_code_cell("""# ==============================================================================
# CELL 4 (BLOCK 1): Sensor-Only vs Multimodal RewardNet + Noise & Query Efficiency
# ==============================================================================
t_b1 = time.time()
b1 = run_block1_reward_model_study(
    photo_matcher=photo_matcher,
    vision_encoder=venc_roi,
    device=DEVICES[0],
    fast_debug=FAST_DEBUG,
)
df_1a = pd.DataFrame(b1["exp1a_modality_horizon"])
df_1b = pd.DataFrame(b1["exp1b_noise_robustness"])
df_1c = pd.DataFrame(b1["exp1c_query_efficiency"])

df_1a.to_csv(os.path.join(OUTPUT_DIR, "block1a_reward_modality_horizon.csv"), index=False)
df_1b.to_csv(os.path.join(OUTPUT_DIR, "block1b_reward_noise_robustness.csv"), index=False)
df_1c.to_csv(os.path.join(OUTPUT_DIR, "block1c_reward_query_efficiency.csv"), index=False)

print("=== Exp 1A: Sensor-Only vs. Multimodal RewardNet across Segment Lengths ===")
display(df_1a)
print("=== Exp 1B: Label-Flip Noise Robustness ===")
display(df_1b)
print("=== Exp 1C: Preference Query Efficiency ===")
display(df_1c)

fig2_path = os.path.join(FIG_DIR, "fig2_reward_model_multimodal_and_noise_robustness.png")
plot_fig2_reward_model_study(b1, fig2_path)
display(IPyImage(filename=fig2_path, width=920))
print(f"Block 1 completed in {(time.time() - t_b1)/60.0:.2f} min.")
""", "cell_04_block1"))

    # ------------------------------------------------------------------
    # Cell 5: Block 2 & 3 — 16-Algorithm Benchmark + 12-Config Ablation (T4x2 Parallel!)
    # ------------------------------------------------------------------
    cells.append(_md_cell("""## Block 2 & 3 — Equalized 16-Algorithm Benchmark & 12-Config Component/Modality Ablation (Dual-GPU T4x2)
- **Strict Fairness:** Every online RL controller receives the exact same interaction budget ($30\\text{ ep} \\times 64\\text{ steps} = 1{,}920\\text{ steps}$) and identical training-time Domain Randomization across **5 random seeds**.
- **Apples-to-Apples RL vs. RLHF Comparison:** Every policy and every training checkpoint is evaluated simultaneously on BOTH the common physical techno-economic return $G_{\\text{rig}}$ AND the unified preference-aligned return $G_{\\text{hybrid}}$.
- **Confounder Isolation:** Ablations explicitly isolate `w/o Guided Exploration`, `w/o RAS Dark Counterfactual`, and **`Pure End-to-End Safe RLHF (w/o Both Heuristics)`** alongside `Safe RL (Manual Shaped Reward)`, `w/o Safety Shield`, `M=1 vs M=4`, `w/o KL`, `w/o Hurdle Gate`, and `Vision Modality`.""", "cell_05_md"))

    cells.append(_code_cell("""# ==============================================================================
# CELL 5 (BLOCK 2 & 3): Dual-GPU T4x2 Parallel Multi-Seed Benchmark & Ablations
# ==============================================================================
from concurrent.futures import ThreadPoolExecutor, as_completed

t_b23 = time.time()
bench_cfgs = get_main_benchmark_configs()
abl_cfgs = get_ablation_configs()

unique_cfgs = {}
for c in bench_cfgs + abl_cfgs:
    if c["key"] not in unique_cfgs:
        unique_cfgs[c["key"]] = c

print(f"Launching {len(unique_cfgs)} unique configurations x {len(SEEDS)} seeds = {len(unique_cfgs)*len(SEEDS)} runs across {len(DEVICES)} GPU(s)...")

def _run_config_on_gpu(idx_c, cfg):
    dev = DEVICES[idx_c % len(DEVICES)]
    from contextlib import nullcontext
    ctx = torch.cuda.device(dev) if dev.type == "cuda" else nullcontext()
    with ctx:
        return _run_config_on_gpu_inner(idx_c, cfg, dev)

def _run_config_on_gpu_inner(idx_c, cfg, dev):
    ds_use = ds_full if cfg.get("corpus") == "full_frame" else ds_roi
    ve_src = venc_full if cfg.get("corpus") == "full_frame" else venc_roi
    ve_use = copy.deepcopy(ve_src).cpu().eval() if ve_src is not None else None

    tri_mm = MultimodalTriRewardEvaluator(copy.deepcopy(b1["multimodal_ensemble"]), alpha=2.0, use_visual=True, device=dev)
    tri_sens = MultimodalTriRewardEvaluator(copy.deepcopy(b1["sensor_ensemble"]), alpha=2.0, use_visual=False, device=dev)
    rmode = cfg.get("reward_mode", "rig")
    tri_train = tri_mm if rmode in ("hybrid_multimodal", "pref") else (tri_sens if rmode == "hybrid_sensor" else None)

    seed_evals, seed_curves, seed_stabs = [], [], []
    best_bundle, best_score, rep_traj = None, -1e9, None

    for s_i, sd in enumerate(SEEDS):
        pol, rc, fe, tinfo = train_unified_agent(
            cfg=cfg, dataset=ds_use, tri_reward_train=tri_train, tri_reward_common=tri_mm,
            seed=sd, device=dev, vision_encoder=ve_use, fast_debug=FAST_DEBUG,
        )
        ev = evaluate_policy_unified(
            policy=pol, reward_critic=rc, failure_ensemble=fe, tri_reward_common=tri_mm,
            use_ras=bool(cfg.get("use_safety_shield", False)),
            use_dark_counterfactual=bool(cfg.get("use_dark_counterfactual", False)),
            num_candidates=int(cfg.get("num_candidates_n", 16)),
            lambda_dual=float(np.clip(tinfo.get("lambda_dual", 2.0), 2.0, 8.0)) if cfg.get("use_safety_shield") else 0.0,
            safety_budget=float(cfg.get("safety_budget", 0.10)),
            use_vision=bool(cfg.get("use_vision", True)),
            device=dev, max_steps=32 if FAST_DEBUG else 64, seed=sd + 1000, vision_encoder=ve_use,
        )
        seed_evals.append(ev)
        seed_curves.append(tinfo["history"])
        seed_stabs.append(tinfo.get("stability", {}))

        if s_i == 0:
            rep_traj = {"state_history": ev["state_history"], "action_history": ev["action_history"]}
        if ev["pareto_score"] > best_score:
            best_score = ev["pareto_score"]
            best_bundle = {
                "cfg": cfg,
                "policy": copy.deepcopy(pol).cpu() if hasattr(pol, "cpu") else pol,
                "rc": copy.deepcopy(rc).cpu() if rc is not None else None,
                "fe": copy.deepcopy(fe).cpu() if fe is not None else None,
                "lambda_dual": float(np.clip(tinfo.get("lambda_dual", 2.0), 2.0, 8.0)) if cfg.get("use_safety_shield") else 0.0,
            }

    summary = _summarize_config_runs(cfg, seed_evals, seed_stabs)
    raw_seeds = {
        "G_rig": [e["G_rig"] for e in seed_evals],
        "G_hybrid": [e["G_hybrid"] for e in seed_evals],
        "pareto_score": [e["pareto_score"] for e in seed_evals],
        "compliance": [e["permenlh_full_compliant"] for e in seed_evals],
        "cost_idr": [e["total_cost_idr"] for e in seed_evals],
    }
    print(
        f"  [{cfg['key']:16s} @ {str(dev):6s}] "
        f"G_rig={summary['G_rig_mean']:+6.1f} | G_hyb={summary['G_hybrid_mean']:+6.1f} | "
        f"Comp={summary['compliance_rate_pct']:5.1f}% | VR={summary['ep_violation_rate_pct']:5.1f}% | "
        f"Cost=Rp{summary['cost_idr_mean']:,.0f} | Pareto={summary['pareto_iqm']:5.1f}"
    )
    return cfg["key"], {
        "summary": summary,
        "curves": _aggregate_curves(seed_curves),
        "raw_seeds": raw_seeds,
        "best_bundle": best_bundle,
        "rep_traj": rep_traj,
    }

all_outcomes = {}
n_workers = max(1, min(len(DEVICES), 2))
if n_workers > 1:
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_run_config_on_gpu, idx, cfg) for idx, cfg in enumerate(unique_cfgs.values())]
        for f in as_completed(futs):
            k, res_k = f.result()
            all_outcomes[k] = res_k
else:
    for idx, cfg in enumerate(unique_cfgs.values()):
        k, res_k = _run_config_on_gpu(idx, cfg)
        all_outcomes[k] = res_k

bench_df = pd.DataFrame([all_outcomes[c["key"]]["summary"] for c in bench_cfgs])
abl_rows = []
for c in abl_cfgs:
    row = dict(all_outcomes[c["key"]]["summary"])
    row["name"], row["short_name"] = c["name"], c["short_name"]
    abl_rows.append(row)
abl_df = pd.DataFrame(abl_rows)

bench_df.to_csv(os.path.join(OUTPUT_DIR, "block2_multi_algorithm_benchmark.csv"), index=False)
abl_df.to_csv(os.path.join(OUTPUT_DIR, "block3_ablation_study.csv"), index=False)
raw_seeds_export = {k: v["raw_seeds"] for k, v in all_outcomes.items()}
with open(os.path.join(OUTPUT_DIR, "block2_raw_seeds.json"), "w") as f:
    json.dump(raw_seeds_export, f, indent=2)
curves_export = {k: v["curves"] for k, v in all_outcomes.items()}
with open(os.path.join(OUTPUT_DIR, "block2_dual_scale_training_curves.json"), "w") as f:
    json.dump(curves_export, f, indent=2)

print(f"\\nBlock 2 & 3 completed in {(time.time() - t_b23)/60.0:.2f} min.")
print("\\n=== Table 1: Equalized 16-Algorithm Benchmark ===")
display(bench_df[["name", "G_rig_mean", "G_hybrid_mean", "compliance_rate_pct", "ep_violation_rate_pct", "cod_removal_mean", "final_ph_mean", "cost_idr_mean", "pareto_iqm"]])
print("\\n=== Table 2: 12-Config Component & Multimodal Ablation Study ===")
display(abl_df[["name", "compliance_rate_pct", "ep_violation_rate_pct", "cod_removal_mean", "chemical_sparsity_pct_mean", "specific_cost_idr_per_g_cod_mean", "pareto_mean"]])
""", "cell_05_block23"))

    # ------------------------------------------------------------------
    # Cell 6: Block 4 — Statistical Significance & Publication Figs 1, 3, 4, 5
    # ------------------------------------------------------------------
    cells.append(_md_cell("""## Block 4 — Non-Parametric Statistical Significance & Figures 1, 3, 4, 5
Computes Mann-Whitney U $p$-values and Cliff's $\\delta$ effect sizes comparing `Safe RLHF (Proposed, MM)` against every baseline on both Pareto Score and common $G_{\\text{rig}}$, and renders **Figures 1, 3, 4, and 5** (300 DPI).""", "cell_06_md"))

    cells.append(_code_cell("""# ==============================================================================
# CELL 6 (BLOCK 4): Statistical Tests + Figures 1, 3, 4, 5
# ==============================================================================
prop_raw = all_outcomes["safe_rlhf_mm"]["raw_seeds"]
stats_rows = []
for c in bench_cfgs[1:]:
    br = all_outcomes[c["key"]]["raw_seeds"]
    st_p = statistical_comparison(prop_raw["pareto_score"], br["pareto_score"])
    st_g = statistical_comparison(prop_raw["G_rig"], br["G_rig"])
    stats_rows.append({
        "baseline": c["name"],
        "pareto_diff": st_p["mean_diff"],
        "pareto_p_mwu": st_p["p_mann_whitney"],
        "pareto_cliffs_delta": st_p["cliffs_delta"],
        "G_rig_diff": st_g["mean_diff"],
        "G_rig_p_mwu": st_g["p_mann_whitney"],
        "G_rig_cliffs_delta": st_g["cliffs_delta"],
    })
stats_df = pd.DataFrame(stats_rows)
# Add Holm-Bonferroni step-down corrected p-values (requested in statistical rigor audit)
def _holm_bonferroni(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=float)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, float(pvals[idx]) * (m - rank)))
        adj[idx] = round(val, 5)
        prev = val
    return adj.tolist()

stats_df["pareto_p_holm"] = _holm_bonferroni(stats_df["pareto_p_mwu"].values)
stats_df["G_rig_p_holm"] = _holm_bonferroni(stats_df["G_rig_p_mwu"].values)
stats_df.to_csv(os.path.join(OUTPUT_DIR, "block4_statistical_significance.csv"), index=False)
display(stats_df)

f1 = os.path.join(FIG_DIR, "fig1_rl_vs_rlhf_learning_curves_and_stability.png")
f3 = os.path.join(FIG_DIR, "fig3_multi_algorithm_pareto_and_rliable.png")
f4 = os.path.join(FIG_DIR, "fig4_comprehensive_ablation_study.png")
f5 = os.path.join(FIG_DIR, "fig5_process_control_metrics_and_dosing_efficiency.png")

plot_fig1_rl_vs_rlhf_curves(curves_export, bench_df, f1)
plot_fig3_benchmark_rliable_pareto(bench_df, f3)
plot_fig4_ablation_study(abl_df, f4)
plot_fig5_process_control_metrics(bench_df, f5)

for fp in [f1, f3, f4, f5]:
    display(IPyImage(filename=fp, width=900))
""", "cell_06_block4"))

    # ------------------------------------------------------------------
    # Cell 7: Block 5 — 100-Batch Unseen Generalization + Real-Photo Loop
    # ------------------------------------------------------------------
    cells.append(_md_cell("""## Block 5 — 100-Batch Unseen Generalization Stress Test & Real-Photo-Grounded Rollouts
Evaluates the 10 key controllers across **100 unseen random POME batches** (COD 2,500–6,500 mg/L, pH 6.2–8.2, DO 0.3–2.8 mg/L, Biomass 0.08–0.45 g/L) while injecting real ROI-cropped visual embeddings at every 6h decision step.""", "cell_07_md"))

    cells.append(_code_cell("""# ==============================================================================
# CELL 7 (BLOCK 5): 100-Batch Generalization & Real-Photo-Grounded Evaluation
# ==============================================================================
t_b5 = time.time()
rng_g = np.random.default_rng(42)
gen_batches = [{
    "batch_id": b + 1,
    "cod": float(np.clip(rng_g.normal(4200.0, 750.0), 2500.0, 6500.0)),
    "ph": float(np.clip(rng_g.normal(7.2, 0.45), 6.2, 8.2)),
    "dissolved_oxygen": float(np.clip(rng_g.normal(1.2, 0.4), 0.3, 2.8)),
    "biomass": float(np.clip(rng_g.normal(0.25, 0.08), 0.08, 0.45)),
} for b in range(N_GENERALIST_BATCHES)]

gen_keys = [
    "safe_rlhf_mm", "abl_pure_e2e", "safe_rl_nopref", "safe_rl_manual",
    "sac_lag_m4", "ppo_lagrangian", "sac", "dppo", "hcr", "rule_based_pi",
]
tri_cpu = MultimodalTriRewardEvaluator(copy.deepcopy(b1["multimodal_ensemble"]), alpha=2.0, use_visual=True, device=torch.device("cpu"))

gen_rows = []
for k in gen_keys:
    bnd = all_outcomes[k]["best_bundle"]
    cfg_k = bnd["cfg"]
    for b in gen_batches:
        ev = evaluate_policy_unified(
            policy=bnd["policy"], reward_critic=bnd["rc"], failure_ensemble=bnd["fe"],
            tri_reward_common=tri_cpu,
            use_ras=bool(cfg_k.get("use_safety_shield", False)),
            use_dark_counterfactual=bool(cfg_k.get("use_dark_counterfactual", False)),
            num_candidates=int(cfg_k.get("num_candidates_n", 16)),
            lambda_dual=bnd["lambda_dual"],
            safety_budget=float(cfg_k.get("safety_budget", 0.10)),
            use_vision=bool(cfg_k.get("use_vision", True)),
            device=torch.device("cpu"),
            max_steps=32 if FAST_DEBUG else 64,
            seed=2000 + b["batch_id"],
            initial_state=b,
            vision_encoder=venc_roi,
            photo_matcher=photo_matcher if photo_matcher.enabled else None,
        )
        gen_rows.append({
            "key": k, "Algoritma": cfg_k["name"], "short_name": cfg_k["short_name"],
            "Batch_ID": b["batch_id"],
            "Full_Compliant": ev["permenlh_full_compliant"],
            "Compliance_Day": ev["compliance_day"],
            "Final_COD_mg_L": ev["final_cod_mg_l"],
            "Final_pH": ev["final_ph"],
            "COD_Removal_Pct": ev["cod_removal_pct"],
            "Violation_Ep": ev["ep_violated"],
            "Total_Cost_IDR": ev["total_cost_idr"],
            "Specific_Cost_IDR_gCOD": ev["specific_cost_idr_per_g_cod"],
            "Pareto_Score": ev["pareto_score"],
        })

gen_df = pd.DataFrame(gen_rows)
gen_summary = gen_df.groupby(["key", "Algoritma", "short_name"], sort=False).agg(
    Full_Compliance_Pct=("Full_Compliant", lambda x: round(100.0 * float(np.mean(x)), 1)),
    Mean_T_comp=("Compliance_Day", lambda x: round(float(np.mean(x)), 2)),
    Mean_COD_Removal=("COD_Removal_Pct", lambda x: round(float(np.mean(x)), 2)),
    Mean_Final_pH=("Final_pH", lambda x: round(float(np.mean(x)), 2)),
    Ep_VR_Pct=("Violation_Ep", lambda x: round(100.0 * float(np.mean(x)), 1)),
    Mean_Cost_IDR=("Total_Cost_IDR", lambda x: round(float(np.mean(x)), 0)),
    Mean_Pareto=("Pareto_Score", lambda x: round(float(np.mean(x)), 2)),
).reset_index()

gen_df.to_csv(os.path.join(OUTPUT_DIR, "block5_generalist_100_batches_detail.csv"), index=False)
gen_summary.to_csv(os.path.join(OUTPUT_DIR, "block5_generalist_100_batches_summary.csv"), index=False)
display(gen_summary)

f6 = os.path.join(FIG_DIR, "fig6_generalist_100_batches_stress_test.png")
plot_fig6_generalist_100(gen_df, gen_summary, f6)
display(IPyImage(filename=f6, width=900))
print(f"Block 5 completed in {(time.time() - t_b5)/60.0:.2f} min.")
""", "cell_07_block5"))

    # ------------------------------------------------------------------
    # Cell 8: Block 6 — Zero-Shot Sim-to-Sim PETS World Model & +/-20% Mismatch
    # ------------------------------------------------------------------
    cells.append(_md_cell("""## Block 6 — Zero-Shot Sim-to-Sim Cross-Validation on 5-Ensemble PyTorch PETS World Model & $\\pm 20\\%$ Plant-Model Mismatch
1. Trains the **5-Model PyTorch `PETSWorldModelEnsemble`** (`[256, 256, 256]` SiLU, Gaussian NLL) on real K1–K16 transitions + excitation rollouts.
2. Evaluates all 9 trained policies **zero-shot (no retraining)** inside:
   - `Mechanistic_Nominal` (`POMEReactorEnv`)
   - `PETS_WorldModel` (Independent Stochastic Neural World Model + Epistemic Uncertainty tracking)
   - `Mismatch_-20pct` & `Mismatch_+20pct` (Parametric Plant-Model Mismatch)""", "cell_08_md"))

    cells.append(_code_cell("""# ==============================================================================
# CELL 8 (BLOCK 6): 5-Ensemble PETS World Model Sim-to-Sim & Mismatch Validation
# ==============================================================================
t_b6 = time.time()
pets_model, pets_stats = train_pets_world_model_for_sim2sim(
    real_sensor_df=corpora.get("real_sensor_df"),
    epochs=PETS_EPOCHS, seed=42, fast_debug=FAST_DEBUG,
)
print("5-Ensemble PETS World Model Validation Stats:")
print(json.dumps(pets_stats, indent=2))
with open(os.path.join(OUTPUT_DIR, "block6_pets_world_model_stats.json"), "w") as f:
    json.dump(pets_stats, f, indent=2)

sim_batches = gen_batches[:N_SIM2SIM_BATCHES]
sim_keys = ["safe_rlhf_mm", "abl_pure_e2e", "safe_rl_nopref", "safe_rl_manual", "sac_lag_m4", "ppo_lagrangian", "sac", "hcr", "rule_based_pi"]
sim_rows = []

for env_name in [
    "Mechanistic_Nominal", "PETS_WorldModel", "Mismatch_-20pct", "Mismatch_+20pct",
    "Mismatch_-45pct", "Shock_COD_pH_Drift",
]:
    for k in sim_keys:
        bnd = all_outcomes[k]["best_bundle"]
        cfg_k = bnd["cfg"]
        ep_evs = []
        for b in sim_batches:
            sd_b = 3000 + b["batch_id"]
            if env_name == "Mechanistic_Nominal":
                c_env = None
            elif env_name == "PETS_WorldModel":
                c_env = PETSBioreactorEnv(pets_model, seed=sd_b, max_steps=32 if FAST_DEBUG else 64, vision_encoder=venc_roi, stochastic=True)
            elif env_name == "Mismatch_-20pct":
                c_env = PerturbedPOMEReactorEnv(mismatch_scale=0.80, seed=sd_b, max_steps=32 if FAST_DEBUG else 64, vision_encoder=venc_roi)
            elif env_name == "Mismatch_+20pct":
                c_env = PerturbedPOMEReactorEnv(mismatch_scale=1.20, seed=sd_b, max_steps=32 if FAST_DEBUG else 64, vision_encoder=venc_roi)
            elif env_name == "Mismatch_-45pct":
                c_env = PerturbedPOMEReactorEnv(mismatch_scale=0.55, seed=sd_b, max_steps=32 if FAST_DEBUG else 64, vision_encoder=venc_roi)
            else:
                # Severe stress test: 1.6x influent COD shock + -0.6 pH sensor drift + 0.70 mismatch
                c_env = PerturbedPOMEReactorEnv(mismatch_scale=0.70, ph_sensor_bias=-0.60, cod_shock_scale=1.60, seed=sd_b, max_steps=32 if FAST_DEBUG else 64, vision_encoder=venc_roi)

            ev = evaluate_policy_unified(
                policy=bnd["policy"], reward_critic=bnd["rc"], failure_ensemble=bnd["fe"],
                tri_reward_common=tri_cpu,
                use_ras=bool(cfg_k.get("use_safety_shield", False)),
                use_dark_counterfactual=bool(cfg_k.get("use_dark_counterfactual", False)),
                num_candidates=int(cfg_k.get("num_candidates_n", 16)),
                lambda_dual=bnd["lambda_dual"],
                safety_budget=float(cfg_k.get("safety_budget", 0.10)),
                use_vision=bool(cfg_k.get("use_vision", True)),
                device=torch.device("cpu"),
                max_steps=32 if FAST_DEBUG else 64,
                seed=sd_b, initial_state=b, vision_encoder=venc_roi, custom_env=c_env,
            )
            ep_evs.append(ev)

        sim_rows.append({
            "env_name": env_name, "key": k, "short_name": cfg_k["short_name"],
            "compliance_rate_pct": round(100.0 * float(np.mean([e["permenlh_full_compliant"] for e in ep_evs])), 1),
            "vr_ep_pct": round(100.0 * float(np.mean([e["ep_violated"] for e in ep_evs])), 1),
            "cod_removal_mean": round(float(np.mean([e["cod_removal_pct"] for e in ep_evs])), 2),
            "final_ph_mean": round(float(np.mean([e["final_ph"] for e in ep_evs])), 2),
            "cost_idr_mean": round(float(np.mean([e["total_cost_idr"] for e in ep_evs])), 0),
            "pareto_mean": round(float(np.mean([e["pareto_score"] for e in ep_evs])), 2),
            "pets_epistemic_std": round(float(np.mean([e.get("mean_pets_epistemic_std", 0.0) for e in ep_evs])), 4),
        })

sim2sim_df = pd.DataFrame(sim_rows)
sim2sim_df.to_csv(os.path.join(OUTPUT_DIR, "block6_sim2sim_pets_and_mismatch.csv"), index=False)
display(sim2sim_df)

f7 = os.path.join(FIG_DIR, "fig7_pets_sim2sim_and_mismatch_robustness.png")
plot_fig7_sim2sim_pets(sim2sim_df, f7)
display(IPyImage(filename=f7, width=920))
print(f"Block 6 completed in {(time.time() - t_b6)/60.0:.2f} min.")
""", "cell_08_block6"))

    # ------------------------------------------------------------------
    # Cell 9: Block 7 — Closed-Loop Profiles (Fig 8), 5 LaTeX Tables & ZIP Bundle
    # ------------------------------------------------------------------
    cells.append(_md_cell("""## Block 7 — Closed-Loop Actuator Trajectories (Fig. 8), 5 LaTeX Tables, & Downloadable Results Archive
Generates Figure 8, exports all 5 journal-ready `.tex` tables, and bundles all CSVs, JSONs, 300-DPI figures, and LaTeX tables into `/kaggle/working/pome_safe_rlhf_paper_results.zip`.""", "cell_09_md"))

    cells.append(_code_cell("""# ==============================================================================
# CELL 9 (BLOCK 7): Fig. 8, LaTeX Tables & 1-Click Downloadable ZIP Archive
# ==============================================================================
rep_trajs = {k: all_outcomes[k]["rep_traj"] for k in ["safe_rlhf_mm", "safe_rl_nopref", "safe_rl_manual", "rule_based_pi", "hcr"] if k in all_outcomes}
f8 = os.path.join(FIG_DIR, "fig8_stepwise_actuator_profiles_and_compliance.png")
plot_fig8_closedloop_trajectories(rep_trajs, f8)
display(IPyImage(filename=f8, width=900))

tex_files = export_latex_tables(bench_df, abl_df, sim2sim_df, stats_df, TEX_DIR)
print("Exported LaTeX Tables:")
for tf in tex_files:
    print("  ->", tf)

zip_base = os.path.join(WORK_DIR, "pome_safe_rlhf_paper_results")
zip_path = shutil.make_archive(zip_base, "zip", OUTPUT_DIR)
print(f"\\nDONE! Download full results archive from Kaggle Output: {zip_path} ({os.path.getsize(zip_path)/1e6:.2f} MB)")
""", "cell_09_block7"))

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
            "kaggle": {
                "accelerator": "nvidiaTeslaT4",
                "dataSources": [{"datasetId": 0, "sourceType": "datasetVersion", "sourceId": "melekbengi/data-kultivasi-mikroalga-k1-16"}],
                "isGpuEnabled": True,
                "isInternetEnabled": True,
                "language": "python",
                "sourceType": "notebook",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    nb_path = OUT_DIR / "pome_safe_rlhf_paper_experiments.ipynb"
    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, separators=(",", ":"), ensure_ascii=False)

    # Create Kaggle kernel-metadata.json (title resolves identically to slug id!)
    meta = {
        "id": "USERNAME/pome-safe-rlhf-paper-experiments",
        "title": "POME Safe RLHF Paper Experiments",
        "code_file": "pome_safe_rlhf_paper_experiments.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "true",
        "dataset_sources": ["melekbengi/data-kultivasi-mikroalga-k1-16"],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    meta_path = OUT_DIR / "kernel-metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # Create 1-command host upload script with SSL/EOF retry & clean diagnostics
    upload_sh = OUT_DIR / "upload_to_kaggle.sh"
    upload_sh.write_text(
        """#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -f "$HOME/.kaggle/kaggle.json" ]; then
    echo "ERROR: $HOME/.kaggle/kaggle.json not found!"
    exit 1
fi

KAGGLE_USER=$(python3 -c 'import json, os; print(json.load(open(os.path.expanduser("~/.kaggle/kaggle.json")))["username"])')
echo "Detected Kaggle username: $KAGGLE_USER"

python3 - "$KAGGLE_USER" <<'PY'
import json, sys
user = sys.argv[1]
with open("kernel-metadata.json", "r", encoding="utf-8") as f:
    meta = json.load(f)
meta["id"] = f"{user}/pome-safe-rlhf-paper-experiments"
meta["title"] = "POME Safe RLHF Paper Experiments"
with open("kernel-metadata.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
print("Updated kernel-metadata.json ->", meta["id"], "| title:", meta["title"])
PY

if ! command -v kaggle >/dev/null 2>&1; then
    echo "Installing kaggle CLI..."
    pip install -q --upgrade kaggle
fi

echo "Pushing notebook to Kaggle (with automatic SSL-EOF retry)..."
MAX_RETRIES=5
for attempt in $(seq 1 $MAX_RETRIES); do
    echo "  Attempt ${attempt}/${MAX_RETRIES}..."
    if kaggle kernels push -p "$SCRIPT_DIR"; then
        echo ""
        echo "SUCCESS! Open https://www.kaggle.com/code/${KAGGLE_USER}/pome-safe-rlhf-paper-experiments"
        echo "TIP: In the Kaggle Notebook Settings sidebar, select Accelerator -> GPU T4 x2 before clicking Save & Run All."
        exit 0
    fi
    echo "  Push failed (possible transient TLS/SSL EOF on api.kaggle.com). Retrying in $((attempt * 3))s..."
    sleep $((attempt * 3))
done

echo ""
echo "ERROR: Kaggle API push failed after ${MAX_RETRIES} attempts (SSLError: UNEXPECTED_EOF_WHILE_READING)."
echo "Common fixes on Linux/OpenSSL 3:"
echo "  1. Upgrade kaggle & certifi/urllib3:  pip install -U kaggle certifi urllib3 requests"
echo "  2. If behind a campus/ISP proxy or firewall dropping TLS 1.3 uploads, try mobile hotspot or Cloudflare WARP/VPN."
echo "  3. Instant Web UI fallback: Go to https://www.kaggle.com/code -> New Notebook -> File -> Import Notebook"
echo "     and upload: $SCRIPT_DIR/pome_safe_rlhf_paper_experiments.ipynb"
echo "     then add dataset 'melekbengi/data-kultivasi-mikroalga-k1-16' and select Accelerator -> GPU T4 x2."
exit 1
""",
        encoding="utf-8",
    )
    os.chmod(upload_sh, 0o755)

    print(f"Built self-contained notebook: {nb_path} ({nb_path.stat().st_size / 1024:.1f} KB, {n_files} bundled modules)")
    print(f"Built metadata               : {meta_path}")
    print(f"Built 1-command uploader     : {upload_sh}")
    return nb_path


if __name__ == "__main__":
    build_notebook()
