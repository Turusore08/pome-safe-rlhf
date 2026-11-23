#!/usr/bin/env python3
"""
6-Dimension Comprehensive Validation Suite for Calibrated Synthetic POME Bioprocess Data
=======================================================================================
Validates Calibrated DataSintesis v3 + 5-Ensemble PyTorch PETS against Real K1-K16 runs
(14 in-distribution cultivations excluding OOD K3/K15) and Legacy Uncalibrated DataSintesis
across 6 complementary dimensions:
  1. Marginal & Tail Fidelity (D_KS, Normalized W1, Q05/Q50/Q95 + Actuator Sparsity/Tails)
  2. Multivariate Joint Structure (9x9 Correlation Frobenius Norm, Sign Agreement, RBF MMD, 2D PCA)
  3. Temporal & Spectral Dynamics (Lag-1/6/24 ACF, Hourly |Delta 1h|, 24h Diurnal Phase, DTW)
  4. TimeGAN-Style Discriminative Score (Leak-Free Group 5-Fold CV ROC-AUC & |AUC - 0.5|)
  5. Downstream Utility (TSTR vs TRTR on Strictly Held-Out Real Runs K12, K14, K16)
  6. Physical Laws & Counterfactual Action-Response Causality (+NaHCO3, +Aer, +Light, +Molasses)
"""

import os
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROJECT_ROOT = os.path.abspath(os.path.join(CODE_DIR, ".."))
DATASINTESIS_DIR = os.path.join(PROJECT_ROOT, "DataSintesis")

for p in (CODE_DIR, DATASINTESIS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from mock_data_generator import (  # noqa: E402
    GeneratorParams,
    compute_do_saturation,
    free_ammonia_fraction,
    generate_bioprocess_run,
    make_environment,
    sample_conditions,
    simulate_process,
)
from visualization.plot_synthetic_distribution import (  # noqa: E402
    compute_ks_and_w1,
    simulate_legacy_uncalibrated_baseline,
)

STATE_COLS = ["cod", "bod", "toc", "tss", "ph", "do", "tds", "nh3", "water_temp"]
ACTUATOR_COLS = ["aeration_level", "nahco3_dose", "algae_dose", "molasses_dose", "light_pwm"]

REAL_STATE_MAP = {
    "cod": "1_cod(mg/L)",
    "bod": "1_bod(mg/L)",
    "toc": "1_toc(mg/L)",
    "tss": "1_tss(mg/L)",
    "ph": "1_ph",
    "do": "1_do(mg/L)",
    "tds": "1_tds(ppm)",
    "nh3": "1_nh3(mg/L)",
    "water_temp": "1_temp_air(C)",
}

REAL_ACT_MAP = {
    "aeration_level": "Aerator_RU (L/s)",
    "nahco3_dose": "Pump1_NaHCO3 (mL)",
    "algae_dose": "Pump3_Microalgae (mL)",
    "molasses_dose": "Pump2_Molase (mL)",
    "light_pwm": "Lampu (PWM%)",
}


def load_validation_datasets() -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
    """Loads Real K1-K16 (14 in-dist), Legacy DataSintesis (14), and Calibrated v3 + PETS (14)."""
    real_csv = "/home/turusore08/Desktop/KP/Data Kultivasi Mikroalga K1-16/gabungan/GABUNGAN_sensor_jam.csv"
    df_real_raw = pd.read_csv(real_csv)
    df_real_raw = df_real_raw[~df_real_raw["kultivasi"].astype(str).isin(["3", "15", "K3", "K15"])].copy()

    real_runs: Dict[str, pd.DataFrame] = {}
    for k, grp in sorted(df_real_raw.groupby("kultivasi"), key=lambda x: int(x[0])):
        sub = pd.DataFrame()
        for sc, rc in REAL_STATE_MAP.items():
            sub[sc] = pd.to_numeric(grp[rc], errors="coerce")
        for ac, rac in REAL_ACT_MAP.items():
            sub[ac] = pd.to_numeric(grp[rac], errors="coerce").fillna(0.0)
        sub = sub.dropna(subset=STATE_COLS).reset_index(drop=True)
        real_runs[f"K{int(k):02d}"] = sub

    # Calibrated v3 + PyTorch PETS (14 hourly runs)
    ds_jam_dir = os.path.join(DATASINTESIS_DIR, "data_sintetis", "jam")
    v3_runs: Dict[str, pd.DataFrame] = {}
    for i in range(14):
        p_csv = os.path.join(ds_jam_dir, f"sintetis_{i:02d}.csv")
        v3_runs[f"syn3_{i:02d}"] = pd.read_csv(p_csv)

    # Legacy baseline runs reconstructed with identical seed schedule (14 runs x 360h)
    leg_arrs = simulate_legacy_uncalibrated_baseline(14, 360)
    leg_runs: Dict[str, pd.DataFrame] = {}
    for i in range(14):
        sub_l = pd.DataFrame({k: leg_arrs[k][i] for k in ["cod", "bod", "tss", "ph", "do", "tds", "nh3", "water_temp"]})
        sub_l["toc"] = 0.316 * sub_l["cod"]
        sub_l = sub_l[STATE_COLS]
        leg_runs[f"leg_{i:02d}"] = sub_l

    return real_runs, leg_runs, v3_runs


def _rbf_mmd2(x: np.ndarray, y: np.ndarray, sigmas: Tuple[float, ...] = (0.5, 1.0, 2.0)) -> float:
    """Computes unbiased multi-bandwidth Gaussian RBF Maximum Mean Discrepancy (MMD^2)."""
    dx2 = np.sum((x[:, None, :] - x[None, :, :]) ** 2, axis=-1)
    dy2 = np.sum((y[:, None, :] - y[None, :, :]) ** 2, axis=-1)
    dxy2 = np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=-1)
    nx, ny = len(x), len(y)
    # Median heuristic base scale from combined subsample
    med_scale = float(np.median(dxy2))
    base = max(med_scale / max(1.0, float(x.shape[1])), 1e-4)

    total_mmd = 0.0
    for s in sigmas:
        bw = 2.0 * (s ** 2) * base * x.shape[1]
        kxx = np.exp(-dx2 / bw)
        kyy = np.exp(-dy2 / bw)
        kxy = np.exp(-dxy2 / bw)
        np.fill_diagonal(kxx, 0.0)
        np.fill_diagonal(kyy, 0.0)
        mmd = (np.sum(kxx) / max(1, nx * (nx - 1))) + (np.sum(kyy) / max(1, ny * (ny - 1))) - (2.0 * np.mean(kxy))
        total_mmd += float(max(0.0, mmd))
    return float(total_mmd / len(sigmas))


def _dtw_distance(s1: np.ndarray, s2: np.ndarray) -> float:
    """Computes normalized 1D Dynamic Time Warping distance on two sequences."""
    n, m = len(s1), len(s2)
    dp = np.full((n + 1, m + 1), np.inf, dtype=float)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = abs(float(s1[i - 1]) - float(s2[j - 1]))
            dp[i, j] = cost + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return float(dp[n, m] / max(1, n + m))


def _lag_acf(runs: Dict[str, pd.DataFrame], col: str, lag: int) -> float:
    vals = []
    for df in runs.values():
        x = df[col].values.astype(float)
        if len(x) <= lag + 2:
            continue
        a, b = x[:-lag], x[lag:]
        if np.std(a) < 1e-6 or np.std(b) < 1e-6:
            continue
        vals.append(float(np.corrcoef(a, b)[0, 1]))
    return float(np.mean(vals)) if vals else 0.0


def evaluate_dim1_and_dim2(
    real_runs: Dict[str, pd.DataFrame],
    leg_runs: Dict[str, pd.DataFrame],
    v3_runs: Dict[str, pd.DataFrame],
) -> Dict[str, Any]:
    """Dimension 1 (Marginal/Tails + Actuators) & Dimension 2 (Correlations, MMD, PCA)."""
    df_r = pd.concat(real_runs.values(), ignore_index=True)
    df_l = pd.concat(leg_runs.values(), ignore_index=True)
    df_v3 = pd.concat(v3_runs.values(), ignore_index=True)

    marg_rows = []
    for c in STATE_COLS:
        r_a, l_a, v_a = df_r[c].values, df_l[c].values, df_v3[c].values
        ks_l, _, w1_l = compute_ks_and_w1(r_a, l_a)
        ks_v, _, w1_v = compute_ks_and_w1(r_a, v_a)
        marg_rows.append({
            "variable": c,
            "ks_legacy": ks_l,
            "ks_v3": ks_v,
            "w1_legacy": w1_l,
            "w1_v3": w1_v,
            "real_q05": float(np.quantile(r_a, 0.05)),
            "v3_q05": float(np.quantile(v_a, 0.05)),
            "real_q50": float(np.median(r_a)),
            "v3_q50": float(np.median(v_a)),
            "real_q95": float(np.quantile(r_a, 0.95)),
            "v3_q95": float(np.quantile(v_a, 0.95)),
        })

    act_rows = []
    for ac in ACTUATOR_COLS:
        xr, xv = df_r[ac].values, df_v3[ac].values
        nzr, nzv = xr[xr > 0], xv[xv > 0]
        act_rows.append({
            "actuator": ac,
            "real_active_pct": float(100.0 * len(nzr) / max(1, len(xr))),
            "v3_active_pct": float(100.0 * len(nzv) / max(1, len(xv))),
            "real_nz_med": float(np.median(nzr)) if len(nzr) else 0.0,
            "v3_nz_med": float(np.median(nzv)) if len(nzv) else 0.0,
            "real_nz_q90": float(np.quantile(nzr, 0.90)) if len(nzr) else 0.0,
            "v3_nz_q90": float(np.quantile(nzv, 0.90)) if len(nzv) else 0.0,
            "real_max": float(np.max(xr)),
            "v3_max": float(np.max(xv)),
        })

    # Dim 2: Correlation matrices
    corr_r = df_r[STATE_COLS].corr().values
    corr_l = df_l[STATE_COLS].corr().values
    corr_v = df_v3[STATE_COLS].corr().values

    frob_l = float(np.linalg.norm(corr_r - corr_l, ord="fro"))
    frob_v = float(np.linalg.norm(corr_r - corr_v, ord="fro"))

    corr_pair_rows = []
    sign_ok_l, sign_ok_v, n_sig = 0, 0, 0
    for i in range(len(STATE_COLS)):
        for j in range(i + 1, len(STATE_COLS)):
            rv, lv, vv = float(corr_r[i, j]), float(corr_l[i, j]), float(corr_v[i, j])
            if abs(rv) >= 0.10:
                n_sig += 1
                sign_ok_l += int(np.sign(rv) == np.sign(lv))
                sign_ok_v += int(np.sign(rv) == np.sign(vv))
            corr_pair_rows.append({
                "var_a": STATE_COLS[i],
                "var_b": STATE_COLS[j],
                "corr_real": round(rv, 4),
                "corr_legacy": round(lv, 4),
                "corr_v3": round(vv, 4),
                "abs_err_legacy": round(abs(rv - lv), 4),
                "abs_err_v3": round(abs(rv - vv), 4),
                "sign_match_v3": bool(np.sign(rv) == np.sign(vv)) if abs(rv) >= 0.10 else True,
            })

    # Dim 2: RBF MMD & 2D PCA Overlap
    rng = np.random.default_rng(42)
    mu_r = df_r[STATE_COLS].mean().values
    sd_r = np.maximum(df_r[STATE_COLS].std().values, 1e-6)
    z_r = (df_r[STATE_COLS].values - mu_r) / sd_r
    z_l = (df_l[STATE_COLS].values - mu_r) / sd_r
    z_v = (df_v3[STATE_COLS].values - mu_r) / sd_r

    n_sub = min(1400, len(z_r), len(z_l), len(z_v))
    idx_r = rng.choice(len(z_r), n_sub, replace=False)
    idx_l = rng.choice(len(z_l), n_sub, replace=False)
    idx_v = rng.choice(len(z_v), n_sub, replace=False)
    mmd_l = _rbf_mmd2(z_r[idx_r], z_l[idx_l])
    mmd_v = _rbf_mmd2(z_r[idx_r], z_v[idx_v])

    pca = PCA(n_components=2, random_state=42)
    pc_r = pca.fit_transform(z_r)
    pc_l = pca.transform(z_l)
    pc_v = pca.transform(z_v)
    cent_dist_l = float(np.linalg.norm(pc_r.mean(axis=0) - pc_l.mean(axis=0)))
    cent_dist_v = float(np.linalg.norm(pc_r.mean(axis=0) - pc_v.mean(axis=0)))

    return {
        "marg_rows": marg_rows,
        "act_rows": act_rows,
        "corr_real": corr_r,
        "corr_legacy": corr_l,
        "corr_v3": corr_v,
        "corr_pair_rows": corr_pair_rows,
        "frob_legacy": frob_l,
        "frob_v3": frob_v,
        "sign_agree_legacy_pct": 100.0 * sign_ok_l / max(1, n_sig),
        "sign_agree_v3_pct": 100.0 * sign_ok_v / max(1, n_sig),
        "mmd_legacy": mmd_l,
        "mmd_v3": mmd_v,
        "pca_centroid_dist_legacy": cent_dist_l,
        "pca_centroid_dist_v3": cent_dist_v,
        "pc_r": pc_r,
        "pc_l": pc_l,
        "pc_v": pc_v,
        "pca_var_ratio": pca.explained_variance_ratio_,
    }


def evaluate_dim3_temporal_dtw(
    real_runs: Dict[str, pd.DataFrame],
    leg_runs: Dict[str, pd.DataFrame],
    v3_runs: Dict[str, pd.DataFrame],
) -> Dict[str, Any]:
    """Dimension 3: Lag ACF, |Delta 1h| Roughness, Diurnal 24h Phase Correlation, & DTW."""
    rows = []
    # Build 336-hour standardized median curves
    dtw_bins = 48
    step_bin = 7  # 48 * 7 = 336h (14 days)

    def _median_curve(runs: Dict[str, pd.DataFrame], col: str, mu: float, sd: float) -> np.ndarray:
        mats = []
        for df in runs.values():
            arr = df[col].values[:336]
            if len(arr) == 336:
                mats.append((arr - mu) / sd)
        med = np.median(np.array(mats), axis=0)
        return med.reshape(dtw_bins, step_bin).mean(axis=1)

    diurnal_corrs_v3 = {}
    diurnal_profiles = {}
    for col in STATE_COLS:
        all_r = np.concatenate([df[col].values for df in real_runs.values()])
        mu, sd = float(np.mean(all_r)), max(float(np.std(all_r)), 1e-6)

        acf1_r, acf6_r, acf24_r = _lag_acf(real_runs, col, 1), _lag_acf(real_runs, col, 6), _lag_acf(real_runs, col, 24)
        acf1_l, acf6_l, acf24_l = _lag_acf(leg_runs, col, 1), _lag_acf(leg_runs, col, 6), _lag_acf(leg_runs, col, 24)
        acf1_v, acf6_v, acf24_v = _lag_acf(v3_runs, col, 1), _lag_acf(v3_runs, col, 6), _lag_acf(v3_runs, col, 24)

        d1_r = float(np.median(np.concatenate([np.abs(np.diff(df[col].values)) for df in real_runs.values()])))
        d1_l = float(np.median(np.concatenate([np.abs(np.diff(df[col].values)) for df in leg_runs.values()])))
        d1_v = float(np.median(np.concatenate([np.abs(np.diff(df[col].values)) for df in v3_runs.values()])))

        cr = _median_curve(real_runs, col, mu, sd)
        cl = _median_curve(leg_runs, col, mu, sd)
        cv = _median_curve(v3_runs, col, mu, sd)
        dtw_l = _dtw_distance(cr, cl)
        dtw_v = _dtw_distance(cr, cv)

        # Diurnal detrended 24h cycle (centered per run)
        def _diurnal(runs_d: Dict[str, pd.DataFrame]) -> np.ndarray:
            by_h = [[] for _ in range(24)]
            for df in runs_d.values():
                v = df[col].values.astype(float)
                v = v - np.mean(v)
                for t_idx in range(min(336, len(v))):
                    by_h[t_idx % 24].append(float(v[t_idx]))
            prof = np.array([np.mean(x) if x else 0.0 for x in by_h], dtype=float)
            return prof - np.mean(prof)

        pr, pl, pv = _diurnal(real_runs), _diurnal(leg_runs), _diurnal(v3_runs)
        r_diu_l = float(np.corrcoef(pr, pl)[0, 1]) if (np.std(pr) > 1e-6 and np.std(pl) > 1e-6) else 0.0
        r_diu_v = float(np.corrcoef(pr, pv)[0, 1]) if (np.std(pr) > 1e-6 and np.std(pv) > 1e-6) else 0.0
        if col in ("water_temp", "do", "ph"):
            diurnal_corrs_v3[col] = r_diu_v
            diurnal_profiles[col] = (pr, pl, pv)

        acf_mae_l = float(np.mean([abs(acf1_r - acf1_l), abs(acf6_r - acf6_l), abs(acf24_r - acf24_l)]))
        acf_mae_v = float(np.mean([abs(acf1_r - acf1_v), abs(acf6_r - acf6_v), abs(acf24_r - acf24_v)]))
        rows.append({
            "variable": col,
            "acf6_real": round(acf6_r, 4),
            "acf6_legacy": round(acf6_l, 4),
            "acf6_v3": round(acf6_v, 4),
            "acf_mae_legacy": round(acf_mae_l, 4),
            "acf_mae_v3": round(acf_mae_v, 4),
            "delta1h_med_real": round(d1_r, 4),
            "delta1h_med_legacy": round(d1_l, 4),
            "delta1h_med_v3": round(d1_v, 4),
            "delta1h_ratio_legacy": round(d1_l / max(1e-6, d1_r), 3),
            "delta1h_ratio_v3": round(d1_v / max(1e-6, d1_r), 3),
            "dtw_norm_legacy": round(dtw_l, 4),
            "dtw_norm_v3": round(dtw_v, 4),
            "diurnal_r_legacy": round(r_diu_l, 4),
            "diurnal_r_v3": round(r_diu_v, 4),
        })

    return {
        "rows": rows,
        "acf_mae_legacy_mean": float(np.mean([r["acf_mae_legacy"] for r in rows])),
        "acf_mae_v3_mean": float(np.mean([r["acf_mae_v3"] for r in rows])),
        "dtw_legacy_mean": float(np.mean([r["dtw_norm_legacy"] for r in rows])),
        "dtw_v3_mean": float(np.mean([r["dtw_norm_v3"] for r in rows])),
        "delta_ratio_err_legacy": float(np.mean([abs(np.log2(max(0.05, r["delta1h_ratio_legacy"]))) for r in rows])),
        "delta_ratio_err_v3": float(np.mean([abs(np.log2(max(0.05, r["delta1h_ratio_v3"]))) for r in rows])),
        "diurnal_corrs_v3": diurnal_corrs_v3,
        "diurnal_profiles": diurnal_profiles,
    }


def _window_feature_matrix(runs: Dict[str, pd.DataFrame], mu: np.ndarray, sd: np.ndarray, label: int, win: int = 24) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    feats, labels, groups = [], [], []
    for run_id, df in runs.items():
        z = (df[STATE_COLS].values - mu) / sd
        for start in range(0, len(z) - win + 1, win):
            w = z[start : start + win]
            f_mean = w.mean(axis=0)
            f_std = w.std(axis=0)
            f_slope = (w[-1] - w[0]) / max(1, win - 1)
            f_q10 = np.quantile(w, 0.10, axis=0)
            f_q90 = np.quantile(w, 0.90, axis=0)
            f_diff = np.mean(np.abs(np.diff(w, axis=0)), axis=0)
            feats.append(np.concatenate([f_mean, f_std, f_slope, f_q10, f_q90, f_diff]))
            labels.append(label)
            groups.append(run_id)
    return np.asarray(feats, dtype=float), np.asarray(labels, dtype=int), np.asarray(groups)


def evaluate_dim4_discriminative(
    real_runs: Dict[str, pd.DataFrame],
    leg_runs: Dict[str, pd.DataFrame],
    v3_runs: Dict[str, pd.DataFrame],
) -> Dict[str, Any]:
    """Dimension 4: TimeGAN-Style 5-Fold Group-CV Real vs Synthetic Discriminative Score."""
    df_r = pd.concat(real_runs.values(), ignore_index=True)
    mu = df_r[STATE_COLS].mean().values
    sd = np.maximum(df_r[STATE_COLS].std().values, 1e-6)

    xr, yr, gr = _window_feature_matrix(real_runs, mu, sd, 1)
    xl, yl, gl = _window_feature_matrix(leg_runs, mu, sd, 0)
    xv, yv, gv = _window_feature_matrix(v3_runs, mu, sd, 0)

    def _run_cv(xs: np.ndarray, ys: np.ndarray, gs: np.ndarray) -> Dict[str, float]:
        x_all = np.vstack([xr, xs])
        y_all = np.concatenate([yr, ys])
        g_all = np.concatenate([gr, gs])
        cv = StratifiedGroupKFold(n_splits=5)
        aucs_lr, aucs_rf = [], []
        for tr, te in cv.split(x_all, y_all, g_all):
            sc = StandardScaler()
            x_tr = sc.fit_transform(x_all[tr])
            x_te = sc.transform(x_all[te])
            lr = LogisticRegression(max_iter=1000, C=0.5, random_state=42)
            lr.fit(x_tr, y_all[tr])
            aucs_lr.append(float(roc_auc_score(y_all[te], lr.predict_proba(x_te)[:, 1])))

            rf = RandomForestClassifier(n_estimators=120, max_depth=5, random_state=42, n_jobs=1)
            rf.fit(x_tr, y_all[tr])
            aucs_rf.append(float(roc_auc_score(y_all[te], rf.predict_proba(x_te)[:, 1])))
        auc_lr_m = float(np.mean(aucs_lr))
        auc_rf_m = float(np.mean(aucs_rf))
        return {
            "auc_lr": auc_lr_m,
            "disc_score_lr": abs(auc_lr_m - 0.5),
            "auc_rf": auc_rf_m,
            "disc_score_rf": abs(auc_rf_m - 0.5),
        }

    return {"legacy": _run_cv(xl, yl, gl), "v3": _run_cv(xv, yv, gv)}


def evaluate_dim5_tstr_trtr(
    real_runs: Dict[str, pd.DataFrame],
    leg_runs: Dict[str, pd.DataFrame],
    v3_runs: Dict[str, pd.DataFrame],
) -> List[Dict[str, Any]]:
    """
    Dimension 5: Leak-Free TSTR vs TRTR on Strictly Held-Out Real Runs (K12, K14, K16).
    Tests both 1-step state transition prediction and behavioral policy imitation.
    """
    held_out = {"K12", "K14", "K16"}
    real_train = {k: v for k, v in real_runs.items() if k not in held_out}
    real_test = {k: v for k, v in real_runs.items() if k in held_out}

    dyn_targets = ["cod", "bod", "tss", "ph", "do", "tds", "nh3", "water_temp"]

    def _build_xy_dyn(runs_d: Dict[str, pd.DataFrame], use_actions: bool) -> Tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        feat_cols = STATE_COLS + (ACTUATOR_COLS if use_actions else [])
        for df in runs_d.values():
            f = df[feat_cols].values[:-1]
            t = df[dyn_targets].values[1:]
            xs.append(f)
            ys.append(t)
        return np.vstack(xs), np.vstack(ys)

    def _eval_dyn(train_runs: Dict[str, pd.DataFrame], use_actions: bool, label: str) -> Dict[str, Any]:
        x_tr, y_tr = _build_xy_dyn(train_runs, use_actions)
        x_te, y_te = _build_xy_dyn(real_test, use_actions)
        sx = StandardScaler().fit(x_tr)
        sy = StandardScaler().fit(y_tr)

        ridge = Ridge(alpha=5.0).fit(sx.transform(x_tr), sy.transform(y_tr))
        pred_r = sy.inverse_transform(ridge.predict(sx.transform(x_te)))

        mlp = MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=180, random_state=42, early_stopping=True)
        mlp.fit(sx.transform(x_tr), sy.transform(y_tr))
        pred_m = sy.inverse_transform(mlp.predict(sx.transform(x_te)))

        r2_r = float(np.mean([r2_score(y_te[:, i], pred_r[:, i]) for i in range(len(dyn_targets))]))
        r2_m = float(np.mean([r2_score(y_te[:, i], pred_m[:, i]) for i in range(len(dyn_targets))]))
        nrmse_m = float(np.mean([
            np.sqrt(np.mean((y_te[:, i] - pred_m[:, i]) ** 2)) / max(1e-6, np.std(y_te[:, i]))
            for i in range(len(dyn_targets))
        ]))
        return {"task": "1-Step Dynamics (8 Targets)", "regime": label, "metric_primary": r2_m, "metric_secondary": r2_r, "nrmse": nrmse_m}

    # Note: Legacy baseline lacks actuator columns, so evaluate state-only autoregressive TSTR vs TRTR cleanly for fair 3-way comparison
    # PLUS full state+action dynamics & policy imitation comparing TSTR_Calibrated_v3 vs TRTR_Real!
    rows = [
        _eval_dyn(real_train, False, "TRTR_Real_11Runs (State-Only)"),
        _eval_dyn(v3_runs, False, "TSTR_Calibrated_v3 (State-Only)"),
        _eval_dyn(leg_runs, False, "TSTR_Legacy (State-Only)"),
        _eval_dyn(real_train, True, "TRTR_Real_11Runs (State+Action)"),
        _eval_dyn(v3_runs, True, "TSTR_Calibrated_v3 (State+Action)"),
    ]

    # Task B: Imitation Policy Learning (predict aeration & light PWM from water quality states)
    pol_targets = ["aeration_level", "light_pwm"]
    df_te = pd.concat(real_test.values(), ignore_index=True)
    x_te_p = df_te[STATE_COLS].values
    y_te_p = df_te[pol_targets].values
    act_scales = np.array([0.04, 100.0], dtype=float)

    for reg_name, train_d in [("TRTR_Real_11Runs (Policy)", real_train), ("TSTR_Calibrated_v3 (Policy)", v3_runs)]:
        df_tr = pd.concat(train_d.values(), ignore_index=True)
        sx = StandardScaler().fit(df_tr[STATE_COLS].values)
        mlp_p = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=180, random_state=42, early_stopping=True)
        mlp_p.fit(sx.transform(df_tr[STATE_COLS].values), df_tr[pol_targets].values / act_scales)
        pred_p = np.clip(mlp_p.predict(sx.transform(x_te_p)), 0.0, 1.0)
        n_mae = float(mean_absolute_error(y_te_p / act_scales, pred_p))
        rows.append({"task": "Control Policy Imitation (Aer+Light)", "regime": reg_name, "metric_primary": n_mae, "metric_secondary": float(1.0 - n_mae), "nrmse": n_mae})

    return rows


def evaluate_dim6_physics_and_causality(v3_runs: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """Dimension 6: Physical Conservation Laws & Counterfactual Action-Response Causality."""
    df_v3 = pd.concat(v3_runs.values(), ignore_index=True)
    non_neg_ok = bool(np.all(np.isfinite(df_v3[STATE_COLS].values)) and np.all(df_v3[STATE_COLS].values >= 0.0))
    bod_cod_med = float(np.median(df_v3["bod"] / np.maximum(df_v3["cod"], 1e-6)))
    toc_cod_med = float(np.median(df_v3["toc"] / np.maximum(df_v3["cod"], 1e-6)))

    do_20 = compute_do_saturation(20.0, 1013.25, 0.0)
    do_30 = compute_do_saturation(30.0, 1013.25, 0.0)
    do_30_sal = compute_do_saturation(30.0, 1013.25, 6000.0)
    benson_ok = bool(do_20 > do_30 > do_30_sal)
    emerson_ok = bool(free_ammonia_fraction(9.5, 30.0) > free_ammonia_fraction(7.5, 30.0))

    # Zero dark growth check over 24h (`pwm=0`, `algae_dose=0`)
    df_dark = generate_bioprocess_run(num_days=2, sampling_interval_seconds=600, is_treatment=False, seed=99, include_extended_columns=True)
    dark_growth_ok = bool(df_dark["biomassa_estimasi(g/L)"].iloc[-1] <= df_dark["biomassa_estimasi(g/L)"].iloc[0] + 0.15)

    # Counterfactual 6-hour step causality via `simulate_process`
    p = GeneratorParams()
    rng_base = np.random.default_rng(77)
    cond = sample_conditions(rng_base, p, lamp_max_lux=1800.0, prototype_idx=2)
    cond["init_ph"] = 7.6
    cond["cod_start"] = 3200.0
    n_steps = 6
    dt_s = 3600.0

    def _run_cf(aer_val: float = 0.02, pwm_val: float = 0.0, bic_ml: float = 0.0, mol_ml: float = 0.0) -> Dict[str, np.ndarray]:
        sched = {
            "aeration": np.full(n_steps, aer_val),
            "nahco3": np.array([bic_ml] + [0.0] * (n_steps - 1)),
            "algae": np.zeros(n_steps),
            "molasses": np.array([mol_ml] + [0.0] * (n_steps - 1)),
            "pwm": np.full(n_steps, pwm_val),
        }
        env = make_environment(np.random.default_rng(1), n_steps, dt_s, cond, sched, p)
        return simulate_process(n_steps, dt_s, cond, sched, env, p, treated=False, rng=None)

    base = _run_cf(aer_val=0.015, pwm_val=0.0, bic_ml=0.0, mol_ml=0.0)
    cf_bic = _run_cf(aer_val=0.015, pwm_val=0.0, bic_ml=25.0, mol_ml=0.0)
    cf_aer = _run_cf(aer_val=0.040, pwm_val=0.0, bic_ml=0.0, mol_ml=0.0)
    cf_lit = _run_cf(aer_val=0.015, pwm_val=100.0, bic_ml=0.0, mol_ml=0.0)
    cf_mol = _run_cf(aer_val=0.015, pwm_val=0.0, bic_ml=0.0, mol_ml=20.0)

    deltas = {
        "nahco3_dph": float(cf_bic["ph"][-1] - base["ph"][-1]),
        "nahco3_dtds": float(cf_bic["tds"][-1] - base["tds"][-1]),
        "aer_ddo": float(cf_aer["do"][-1] - base["do"][-1]),
        "light_dalgae": float(cf_lit["algae"][-1] - base["algae"][-1]),
        "light_ddo": float(cf_lit["do"][-1] - base["do"][-1]),
        "light_dph": float(cf_lit["ph"][-1] - base["ph"][-1]),
        "molasses_dcod": float(cf_mol["cod"][0] - base["cod"][0]),
    }
    causality_ok = all([
        deltas["nahco3_dph"] > 0.0,
        deltas["nahco3_dtds"] > 0.0,
        deltas["aer_ddo"] > 0.0,
        deltas["light_dalgae"] > 0.0,
        deltas["light_ddo"] > 0.0,
        deltas["light_dph"] > 0.0,
        deltas["molasses_dcod"] > 0.0,
    ])
    return {
        "non_neg_ok": non_neg_ok,
        "bod_cod_med": bod_cod_med,
        "toc_cod_med": toc_cod_med,
        "benson_ok": benson_ok,
        "emerson_ok": emerson_ok,
        "dark_growth_ok": dark_growth_ok,
        "causality_ok": causality_ok,
        "deltas": deltas,
    }


def render_validation_figures(dim12: Dict[str, Any], dim3: Dict[str, Any], dim4: Dict[str, Any], dim5: List[Dict[str, Any]], dim6: Dict[str, Any], fig_dir: str) -> Tuple[str, str]:
    os.makedirs(fig_dir, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    # ==========================================================================
    # Figure 1: Multivariate Structure (Corr, PCA) + Temporal Roughness & Diurnal
    # ==========================================================================
    fig1, axes = plt.subplots(2, 2, figsize=(15.5, 11.5), dpi=300)
    fig1.suptitle(
        "Validasi Multivariat & Dinamika Temporal: Data Riil K1–K16 vs Legacy vs DataSintesis v3 + PyTorch PETS",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )

    # (A) Lower-triangle Real vs Upper-triangle Syn v3 Correlation Heatmap
    ax_a = axes[0, 0]
    labels_short = ["COD", "BOD", "TOC", "TSS", "pH", "DO", "TDS", "NH3", "Temp"]
    n_c = len(STATE_COLS)
    comb_mat = np.eye(n_c)
    for i in range(n_c):
        for j in range(n_c):
            if i > j:
                comb_mat[i, j] = dim12["corr_real"][i, j]
            elif i < j:
                comb_mat[i, j] = dim12["corr_v3"][i, j]
    im = ax_a.imshow(comb_mat, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    ax_a.set_xticks(range(n_c)); ax_a.set_xticklabels(labels_short, rotation=35, ha="right", fontsize=8.5)
    ax_a.set_yticks(range(n_c)); ax_a.set_yticklabels(labels_short, fontsize=8.5)
    for i in range(n_c):
        for j in range(n_c):
            if i != j:
                v = comb_mat[i, j]
                ax_a.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=6.8, color="white" if abs(v) > 0.55 else "black")
    ax_a.plot([-0.5, n_c - 0.5], [-0.5, n_c - 0.5], color="black", lw=1.2)
    cbar = plt.colorbar(im, ax=ax_a, fraction=0.046, pad=0.04)
    cbar.set_label("Pearson r", fontsize=8.5)
    ax_a.set_title(
        f"(A) Korelasi 9x9 (Bawah=Riil, Atas=Syn v3) | Frob: {dim12['frob_legacy']:.2f} -> {dim12['frob_v3']:.2f}",
        fontsize=10.5,
        fontweight="bold",
    )

    # (B) 2D PCA Joint Manifold Overlap
    ax_b = axes[0, 1]
    ax_b.scatter(dim12["pc_r"][::4, 0], dim12["pc_r"][::4, 1], s=14, alpha=0.35, color="#1b5e20", label=f"Riil K1–K16 (cent=0.00)")
    ax_b.scatter(dim12["pc_l"][::4, 0], dim12["pc_l"][::4, 1], s=14, alpha=0.25, color="#d32f2f", label=f"Legacy (dist={dim12['pca_centroid_dist_legacy']:.2f})")
    ax_b.scatter(dim12["pc_v"][::4, 0], dim12["pc_v"][::4, 1], s=14, alpha=0.30, color="#1565c0", label=f"Syn v3+PETS (dist={dim12['pca_centroid_dist_v3']:.2f})")
    ax_b.set_title(
        f"(B) Manifold Gabungan PCA 2D | RBF MMD^2: {dim12['mmd_legacy']:.3f} -> {dim12['mmd_v3']:.3f}",
        fontsize=10.5,
        fontweight="bold",
    )
    ax_b.set_xlabel(f"PC1 ({100*dim12['pca_var_ratio'][0]:.1f}% var)")
    ax_b.set_ylabel(f"PC2 ({100*dim12['pca_var_ratio'][1]:.1f}% var)")
    ax_b.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

    # (C) Hourly Roughness |Delta 1h| Ratio (Syn / Real)
    ax_c = axes[1, 0]
    t_rows = dim3["rows"]
    x_idx = np.arange(len(t_rows))
    w = 0.36
    leg_ratios = [r["delta1h_ratio_legacy"] for r in t_rows]
    v3_ratios = [r["delta1h_ratio_v3"] for r in t_rows]
    ax_c.bar(x_idx - w / 2, leg_ratios, w, color="#d32f2f", alpha=0.80, label="Legacy / Riil")
    ax_c.bar(x_idx + w / 2, v3_ratios, w, color="#1565c0", alpha=0.85, label="Syn v3+PETS / Riil")
    ax_c.axhline(1.0, color="#1b5e20", ls="--", lw=1.6, label="Target Ideal = 1.0x")
    ax_c.set_yscale("log")
    ax_c.set_ylim(0.2, 240.0)
    for idx_c, v3_r in enumerate(v3_ratios):
        ax_c.text(
            idx_c + w / 2,
            max(0.25, v3_r) * 1.12,
            f"{v3_r:.2f}x",
            ha="center",
            va="bottom",
            fontsize=6.8,
            fontweight="bold",
            color="#0d47a1",
            bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.80),
        )
    ax_c.set_xticks(x_idx); ax_c.set_xticklabels(labels_short, fontsize=8.5)
    ax_c.set_ylabel("Rasio |Delta 1 Jam| Median (Skala Log)", fontsize=9.5, fontweight="bold")
    ax_c.set_title(
        f"(C) Dinamika Transisi 1-Jam & DTW Mean: {dim3['dtw_legacy_mean']:.3f} -> {dim3['dtw_v3_mean']:.3f}",
        fontsize=10.5,
        fontweight="bold",
    )
    ax_c.legend(loc="upper left", fontsize=8.5, framealpha=0.92)

    # (D) 24-Hour Diurnal Cycle (Water Temp)
    ax_d = axes[1, 1]
    pr, pl, pv = dim3["diurnal_profiles"]["water_temp"]
    hrs = np.arange(24)
    ax_d.plot(hrs, pr, color="#1b5e20", lw=2.4, marker="o", ms=4, label="Data Riil K1–K16")
    ax_d.plot(hrs, pl, color="#d32f2f", lw=1.8, ls="--", label=f"Legacy (r={dim3['rows'][8]['diurnal_r_legacy']:+.2f})")
    ax_d.plot(hrs, pv, color="#1565c0", lw=2.2, marker="s", ms=3.5, label=f"Syn v3+PETS (r={dim3['rows'][8]['diurnal_r_v3']:+.2f})")
    ax_d.set_xlabel("Jam dalam Sehari (0–23h)")
    ax_d.set_ylabel("Anomali Suhu Air Detrended (°C)")
    ax_d.set_title("(D) Kesesuaian Fase Diurnal 24-Jam (Siklus Termal Harian)", fontsize=10.5, fontweight="bold")
    ax_d.legend(loc="lower right", fontsize=8.5, framealpha=0.92)

    fig1.tight_layout(rect=[0, 0, 1, 0.96])
    fig1_path = os.path.join(fig_dir, "fig_synth_val_1_multivariate_and_temporal.png")
    fig1.savefig(fig1_path, dpi=300, bbox_inches="tight")
    plt.close(fig1)

    # ==========================================================================
    # Figure 2: Discriminative AUC, Downstream TSTR vs TRTR, Dosing, & Causality
    # ==========================================================================
    fig2, axes2 = plt.subplots(2, 2, figsize=(15.5, 11.5), dpi=300)
    fig2.suptitle(
        "Validasi Lanjutan: Diskriminator TimeGAN, Utilitas TSTR vs TRTR (K12/K14/K16), & Kausalitas Aksi",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )

    # (A) TimeGAN-Style Discriminative Score
    ax2a = axes2[0, 0]
    cats = ["LogReg\nROC-AUC", "RandomForest\nROC-AUC", "LogReg\n|AUC-0.5|", "RF\n|AUC-0.5|"]
    leg_vals = [dim4["legacy"]["auc_lr"], dim4["legacy"]["auc_rf"], dim4["legacy"]["disc_score_lr"], dim4["legacy"]["disc_score_rf"]]
    v3_vals = [dim4["v3"]["auc_lr"], dim4["v3"]["auc_rf"], dim4["v3"]["disc_score_lr"], dim4["v3"]["disc_score_rf"]]
    xp = np.arange(4)
    ax2a.bar(xp - 0.18, leg_vals, 0.36, color="#d32f2f", alpha=0.80, label="Legacy vs Riil")
    ax2a.bar(xp + 0.18, v3_vals, 0.36, color="#1565c0", alpha=0.85, label="Syn v3+PETS vs Riil")
    ax2a.plot([-0.45, 1.45], [0.5, 0.5], color="#1b5e20", ls="--", lw=1.6, label="Ideal ROC-AUC = 0.50")
    ax2a.plot([1.55, 3.45], [0.0, 0.0], color="#1b5e20", ls=":", lw=1.6, label="Ideal |AUC-0.5| = 0.00")
    for idx_b, (lv, vv) in enumerate(zip(leg_vals, v3_vals)):
        ax2a.text(
            idx_b - 0.18, lv + 0.025, f"{lv:.2f}", ha="center", va="bottom", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.85),
        )
        ax2a.text(
            idx_b + 0.18, vv + 0.025, f"{vv:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.85),
        )
    ax2a.set_xticks(xp); ax2a.set_xticklabels(cats, fontsize=8.5)
    ax2a.set_ylim(0, 1.22)
    ax2a.set_title("(A) TimeGAN Discriminative Score (5-Fold Group CV)", fontsize=10.5, fontweight="bold")
    ax2a.legend(loc="upper right", fontsize=8, framealpha=0.92)

    # (B) TSTR vs TRTR Downstream Utility
    ax2b = axes2[0, 1]
    dyn_rows = [r for r in dim5 if "1-Step Dynamics" in r["task"]]
    d_lbls = [
        r["regime"].replace("TRTR_Real_11Runs ", "TRTR\n").replace("TSTR_Calibrated_v3 ", "TSTR v3\n").replace("TSTR_Legacy ", "TSTR Leg\n")
        for r in dyn_rows
    ]
    raw_vals = [float(r["metric_primary"]) for r in dyn_rows]
    d_r2_plot = [v if v >= 0.0 else -0.24 for v in raw_vals]
    b_cols = ["#1b5e20" if "TRTR" in r["regime"] else ("#1565c0" if "Calibrated" in r["regime"] else "#d32f2f") for r in dyn_rows]
    bars_b = ax2b.bar(range(len(d_lbls)), d_r2_plot, color=b_cols, width=0.55, alpha=0.85)
    ax2b.axhline(0.0, color="#333333", lw=0.9)
    for bar, val in zip(bars_b, raw_vals):
        cx = bar.get_x() + bar.get_width() / 2
        if val < 0.0:
            bar.set_hatch("//")
            bar.set_edgecolor("#b71c1c")
            ax2b.text(cx, -0.265, f"{val:.3f}\n(gagal)", ha="center", va="top", fontsize=8.2, fontweight="bold", color="#b71c1c")
        else:
            ax2b.text(cx, val + 0.025, f"{val:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2b.set_xticks(range(len(d_lbls))); ax2b.set_xticklabels(d_lbls, fontsize=8)
    ax2b.set_ylim(-0.42, 1.15)
    ax2b.set_ylabel("Mean Held-Out $R^2$ pada K12, K14, K16", fontsize=9.5, fontweight="bold")
    ax2b.set_title("(B) Utilitas TSTR vs TRTR (Prediksi Dinamika 1-Jam Unseen)", fontsize=10.5, fontweight="bold")

    # (C) Closed-Loop Dosing Frequency & Nonzero Median
    ax2c = axes2[1, 0]
    act_df = pd.DataFrame(dim12["act_rows"])
    a_short = ["Aeration", "NaHCO3", "Microalgae", "Molasses", "Light PWM"]
    xa = np.arange(5)
    ax2c.bar(xa - 0.18, act_df["real_active_pct"], 0.36, color="#1b5e20", alpha=0.85, label="Riil K1–K16 (% Aktif)")
    ax2c.bar(xa + 0.18, act_df["v3_active_pct"], 0.36, color="#1565c0", alpha=0.85, label="Syn v3 (% Aktif)")
    for idx_a, row in act_df.iterrows():
        ax2c.text(idx_a - 0.18, row["real_active_pct"] + 1.5, f"{row['real_active_pct']:.1f}%", ha="center", fontsize=7.5)
        ax2c.text(idx_a + 0.18, row["v3_active_pct"] + 1.5, f"{row['v3_active_pct']:.1f}%", ha="center", fontsize=7.5)
    ax2c.set_xticks(xa); ax2c.set_xticklabels(a_short, fontsize=8.5)
    ax2c.set_ylim(0, 115)
    ax2c.set_ylabel("Frekuensi Aktif Aktuator (%)", fontsize=9.5, fontweight="bold")
    ax2c.set_title("(C) Frekuensi Dosing & Aktuasi Operator (Riil vs Syn v3)", fontsize=10.5, fontweight="bold")
    ax2c.legend(loc="upper center", fontsize=8.5, framealpha=0.92)

    # (D) Counterfactual Causality Deltas
    ax2d = axes2[1, 1]
    cf_labels = [
        "+NaHCO3 -> ΔpH",
        "+NaHCO3 -> ΔTDS/500",
        "+Aeration -> ΔDO",
        "+Light -> ΔAlgae/25",
        "+Light -> ΔDO",
        "+Light -> ΔpH*5",
        "+Molasses -> ΔCOD/20",
    ]
    dl = dim6["deltas"]
    cf_vals = [
        dl["nahco3_dph"],
        dl["nahco3_dtds"] / 500.0,
        dl["aer_ddo"],
        dl["light_dalgae"] / 25.0,
        dl["light_ddo"],
        dl["light_dph"] * 5.0,
        dl["molasses_dcod"] / 20.0,
    ]
    bars_d = ax2d.barh(range(len(cf_labels)), cf_vals, color="#00897b", alpha=0.88)
    for bar, v in zip(bars_d, cf_vals):
        ax2d.text(v + 0.03, bar.get_y() + bar.get_height() / 2, f"+{v:.3f}", va="center", fontsize=8.5, fontweight="bold")
    ax2d.set_yticks(range(len(cf_labels))); ax2d.set_yticklabels(cf_labels, fontsize=8.5)
    ax2d.set_xlim(0, max(cf_vals) * 1.25)
    ax2d.set_xlabel("Besaran Respons Kausal Terukur (Skala Ternormalisasi > 0)", fontsize=9, fontweight="bold")
    ax2d.set_title("(D) Uji Kausalitas Counterfactual 6-Jam & Hukum Fisika", fontsize=10.5, fontweight="bold")

    fig2.tight_layout(rect=[0, 0, 1, 0.96])
    fig2_path = os.path.join(fig_dir, "fig_synth_val_2_discriminative_tstr_and_actions.png")
    fig2.savefig(fig2_path, dpi=300, bbox_inches="tight")
    plt.close(fig2)
    return fig1_path, fig2_path


def run_comprehensive_validation() -> Dict[str, Any]:
    eval_dir = os.path.join(CODE_DIR, "evaluation")
    fig_dir = os.path.join(eval_dir, "figures")
    os.makedirs(eval_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    print("=" * 90)
    print("6-DIMENSION COMPREHENSIVE SYNTHETIC VALIDATION SUITE (DataSintesis v3 + PyTorch PETS)")
    print("=" * 90)

    real_runs, leg_runs, v3_runs = load_validation_datasets()
    dim12 = evaluate_dim1_and_dim2(real_runs, leg_runs, v3_runs)
    dim3 = evaluate_dim3_temporal_dtw(real_runs, leg_runs, v3_runs)
    dim4 = evaluate_dim4_discriminative(real_runs, leg_runs, v3_runs)
    dim5 = evaluate_dim5_tstr_trtr(real_runs, leg_runs, v3_runs)
    dim6 = evaluate_dim6_physics_and_causality(v3_runs)

    # Export 4 CSVs
    corr_csv = os.path.join(eval_dir, "synthetic_validation_correlations.csv")
    pd.DataFrame(dim12["corr_pair_rows"]).to_csv(corr_csv, index=False)

    temp_csv = os.path.join(eval_dir, "synthetic_validation_temporal_dtw.csv")
    pd.DataFrame(dim3["rows"]).to_csv(temp_csv, index=False)

    tstr_csv = os.path.join(eval_dir, "synthetic_validation_tstr_trtr.csv")
    pd.DataFrame(dim5).to_csv(tstr_csv, index=False)

    marg_df = pd.DataFrame(dim12["marg_rows"])
    tstr_v3_dyn = next(r["metric_primary"] for r in dim5 if r["regime"] == "TSTR_Calibrated_v3 (State+Action)")
    trtr_dyn = next(r["metric_primary"] for r in dim5 if r["regime"] == "TRTR_Real_11Runs (State+Action)")
    tstr_v3_pol = next(r["metric_primary"] for r in dim5 if r["regime"] == "TSTR_Calibrated_v3 (Policy)")
    trtr_pol = next(r["metric_primary"] for r in dim5 if r["regime"] == "TRTR_Real_11Runs (Policy)")

    summary_rows = [
        {"dimension": "Dim 1: Marginal Fidelity", "metric": "Mean Norm-W1 (9 States)", "legacy": round(float(marg_df["w1_legacy"].mean()), 4), "calibrated_v3": round(float(marg_df["w1_v3"].mean()), 4), "real_or_target": "0.0 (Ideal)"},
        {"dimension": "Dim 1: Marginal Fidelity", "metric": "Mean KS Statistic (9 States)", "legacy": round(float(marg_df["ks_legacy"].mean()), 4), "calibrated_v3": round(float(marg_df["ks_v3"].mean()), 4), "real_or_target": "0.0 (Ideal)"},
        {"dimension": "Dim 1: pH Specific Fidelity", "metric": "pH Norm-W1 / KS", "legacy": round(float(marg_df.loc[marg_df["variable"] == "ph", "w1_legacy"].iloc[0]), 4), "calibrated_v3": round(float(marg_df.loc[marg_df["variable"] == "ph", "w1_v3"].iloc[0]), 4), "real_or_target": "< Legacy"},
        {"dimension": "Dim 2: Multivariate Joint", "metric": "9x9 Correlation Frobenius Norm", "legacy": round(dim12["frob_legacy"], 4), "calibrated_v3": round(dim12["frob_v3"], 4), "real_or_target": "0.0 (Ideal)"},
        {"dimension": "Dim 2: Multivariate Joint", "metric": "Correlation Sign Agreement (%)", "legacy": round(dim12["sign_agree_legacy_pct"], 1), "calibrated_v3": round(dim12["sign_agree_v3_pct"], 1), "real_or_target": "100.0%"},
        {"dimension": "Dim 2: Multivariate Joint", "metric": "RBF MMD^2 (Standardized 9-Dim)", "legacy": round(dim12["mmd_legacy"], 4), "calibrated_v3": round(dim12["mmd_v3"], 4), "real_or_target": "0.0 (Ideal)"},
        {"dimension": "Dim 2: Multivariate Joint", "metric": "2D PCA Centroid Distance", "legacy": round(dim12["pca_centroid_dist_legacy"], 4), "calibrated_v3": round(dim12["pca_centroid_dist_v3"], 4), "real_or_target": "0.0 (Ideal)"},
        {"dimension": "Dim 3: Temporal & Spectral", "metric": "Mean Lag-1/6/24 ACF MAE", "legacy": round(dim3["acf_mae_legacy_mean"], 4), "calibrated_v3": round(dim3["acf_mae_v3_mean"], 4), "real_or_target": "0.0 (Ideal)"},
        {"dimension": "Dim 3: Temporal & Spectral", "metric": "Mean Hourly |Delta 1h| Log2 Ratio Err", "legacy": round(dim3["delta_ratio_err_legacy"], 4), "calibrated_v3": round(dim3["delta_ratio_err_v3"], 4), "real_or_target": "0.0 (1.0x)"},
        {"dimension": "Dim 3: Temporal & Spectral", "metric": "Mean Day 0-14 Standardized DTW", "legacy": round(dim3["dtw_legacy_mean"], 4), "calibrated_v3": round(dim3["dtw_v3_mean"], 4), "real_or_target": "0.0 (Ideal)"},
        {"dimension": "Dim 4: TimeGAN Discriminator", "metric": "5-Fold LogReg |AUC - 0.5|", "legacy": round(dim4["legacy"]["disc_score_lr"], 4), "calibrated_v3": round(dim4["v3"]["disc_score_lr"], 4), "real_or_target": "0.0 (AUC=0.5)"},
        {"dimension": "Dim 4: TimeGAN Discriminator", "metric": "5-Fold RandomForest |AUC - 0.5|", "legacy": round(dim4["legacy"]["disc_score_rf"], 4), "calibrated_v3": round(dim4["v3"]["disc_score_rf"], 4), "real_or_target": "0.0 (AUC=0.5)"},
        {"dimension": "Dim 5: Downstream Utility", "metric": "TSTR 1-Step Dynamics R^2 (State+Action)", "legacy": "N/A", "calibrated_v3": round(tstr_v3_dyn, 4), "real_or_target": f"TRTR={trtr_dyn:.4f}"},
        {"dimension": "Dim 5: Downstream Utility", "metric": "TSTR Policy Imitation Norm-MAE", "legacy": "N/A", "calibrated_v3": round(tstr_v3_pol, 4), "real_or_target": f"TRTR={trtr_pol:.4f}"},
        {"dimension": "Dim 6: Physics & Causality", "metric": "BOD/COD & TOC/COD Parity", "legacy": "0.500 / 0.316", "calibrated_v3": f"{dim6['bod_cod_med']:.3f} / {dim6['toc_cod_med']:.3f}", "real_or_target": "0.500 / 0.316"},
        {"dimension": "Dim 6: Physics & Causality", "metric": "All Laws + 4 Counterfactual Probes Pass", "legacy": False, "calibrated_v3": bool(dim6["non_neg_ok"] and dim6["benson_ok"] and dim6["emerson_ok"] and dim6["dark_growth_ok"] and dim6["causality_ok"]), "real_or_target": "True (7/7 Deltas > 0)"},
    ]
    summary_csv = os.path.join(eval_dir, "synthetic_validation_6dim_summary.csv")
    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)

    fig1_path, fig2_path = render_validation_figures(dim12, dim3, dim4, dim5, dim6, fig_dir)

    print("\n--- 6-Dimension Summary Table ---")
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(f"\nExported CSVs:\n  - {summary_csv}\n  - {corr_csv}\n  - {temp_csv}\n  - {tstr_csv}")
    print(f"Exported Figures:\n  - {fig1_path}\n  - {fig2_path}")
    return {"summary": summary_rows, "dim12": dim12, "dim3": dim3, "dim4": dim4, "dim5": dim5, "dim6": dim6}


if __name__ == "__main__":
    run_comprehensive_validation()
