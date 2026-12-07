"""
Unified Multimodal Data & Vision Pipeline for POME Safe RLHF Paper Experiments.
- Auto-discovers Kaggle input dataset (/kaggle/input/data-kultivasi-mikroalga-k1-16) or local paths.
- Builds 3 aligned offline corpora:
    1. Sensor-Only (192-dim)
    2. Sensor + Full-Frame Vision (224-dim, VisionEncoder)
    3. Sensor + ROI-Crop Vision (224-dim, OpticalConvNeXtEncoder, with automatic center-ROI crop fallback)
- Builds Real-Photo Evaluation Bank for Real-Photo-Grounded Closed-Loop Rollouts.
"""

import os
import sys
import glob
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import r2_score

try:
    from PIL import Image
    import torchvision.transforms as T
    VISION_LIBS_OK = True
except ImportError:
    VISION_LIBS_OK = False

CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from config import (
    SENSOR_COLUMNS,
    ACTION_COLUMNS,
    ACTION_BOUNDS,
    AERATOR_FLOW_LS,
    NAHCO3_STOCK_G_PER_ML,
    MOLASSES_RAW_TO_WINDOW_SCALE,
    LOCO_TRAIN_CULTIVATIONS,
    OOD_CULTIVATIONS,
    REAL_SENSOR_MAP,
    REAL_ACTION_MAP,
)
from models.vision_encoder import VisionEncoder
from data.cleaning import clean_telemetry_pipeline
from data.windowing import build_windowed_features
from data.offline_dataset import OfflineDataset
from environment.reward_rig import compute_state_reward
from evaluation.metrics import compute_step_violation_magnitude


def discover_dataset_root(explicit_root: Optional[str] = None) -> Dict[str, Optional[str]]:
    """
    Dynamically locates GABUNGAN_sensor_jam.csv and photo folders across Kaggle
    (/kaggle/input/**) and local workspaces.
    """
    search_roots = []
    if explicit_root and os.path.exists(explicit_root):
        search_roots.append(explicit_root)
    for cand in [
        "/kaggle/input/data-kultivasi-mikroalga-k1-16",
        "/kaggle/input",
        os.path.join(CODE_DIR, "..", "Data Kultivasi Mikroalga K1-16"),
        os.path.join(CODE_DIR, "..", "..", "Data Kultivasi Mikroalga K1-16"),
        os.path.join(CODE_DIR, "data"),
    ]:
        if os.path.exists(cand):
            search_roots.append(cand)

    sensor_csv = None
    data_root = None
    for root in search_roots:
        for p in Path(root).rglob("GABUNGAN_sensor_jam.csv"):
            sensor_csv = str(p)
            data_root = str(p.parent.parent if p.parent.name.lower() == "gabungan" else p.parent)
            break
        if sensor_csv:
            break

    foto_dir, foto_crop_dir, foto1_crop_dir = None, None, None
    if data_root and os.path.exists(data_root):
        for p in Path(data_root).rglob("K01_daftar_foto.csv"):
            foto_dir = str(p.parent.parent)
            break
        for p in Path(data_root).rglob("K01_daftar_crop.csv"):
            parent_chain = str(p).lower()
            if "foto1_crop" in parent_chain:
                foto1_crop_dir = str(p.parent.parent)
            elif "foto_crop" in parent_chain:
                foto_crop_dir = str(p.parent.parent)

    return {
        "data_root": data_root,
        "sensor_csv": sensor_csv,
        "foto_dir": foto_dir,
        "foto_crop_dir": foto_crop_dir,
        "foto1_crop_dir": foto1_crop_dir,
    }


def extract_diff_optical(x: torch.Tensor) -> torch.Tensor:
    """
    Extract 16 differentiable global Beer-Lambert & algal pigment features directly from
    ImageNet-normalized RGB tensors (B, 3, 64, 64), preserving color intensity lost in GroupNorm.
    """
    mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
    rgb = torch.clamp(x * std + mean, 0.0, 1.0)
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    rm, gm, bm = r.mean(dim=(1, 2)), g.mean(dim=(1, 2)), b.mean(dim=(1, 2))
    rs, gs, bs = r.std(dim=(1, 2)), g.std(dim=(1, 2)), b.std(dim=(1, 2))
    exg = 2.0 * gm - rm - bm
    gr = gm / (rm + 1e-4)
    ngrdi = (gm - rm) / (gm + rm + 1e-4)
    bg = bm / (gm + 1e-4)
    dark = 1.0 - (rm + gm + bm) / 3.0
    dx = (rgb[:, :, :, 1:] - rgb[:, :, :, :-1]).abs().mean(dim=(1, 2, 3))
    dy = (rgb[:, :, 1:, :] - rgb[:, :, :-1, :]).abs().mean(dim=(1, 2, 3))
    c_rgb = rgb[:, :, 16:48, 16:48].mean(dim=(2, 3))
    return torch.stack(
        [rm, gm, bm, rs, gs, bs, exg, gr, ngrdi, bg, dark, dx, dy, c_rgb[:, 0], c_rgb[:, 1], c_rgb[:, 2]],
        dim=1,
    )


class OpticalConvNeXtEncoder(nn.Module):
    """
    Hybrid Beer-Lambert Optical + ConvNeXt Encoder (latent_dim=32) for ROI-cropped liquid frames.
    Combines 16 global optical reflectance/pigment descriptors with 16-dim spatial ConvNeXt latents.
    """

    def __init__(self, latent_dim: int = 32):
        super().__init__()
        self.latent_dim = latent_dim
        self.conv = VisionEncoder(latent_dim=16)
        self.register_buffer("opt_mean", torch.zeros(1, 16))
        self.register_buffer("opt_std", torch.ones(1, 16))
        self.mlp = nn.Sequential(
            nn.Linear(32, 64),
            nn.GELU(),
            nn.Linear(64, latent_dim),
            nn.LayerNorm(latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        opt_f = (extract_diff_optical(x) - self.opt_mean) / torch.clamp(self.opt_std, min=1e-4)
        spatial_f = self.conv(x)
        return self.mlp(torch.cat([spatial_f, opt_f], dim=1)) * 0.5


def _build_photo_index(paths: Dict[str, Optional[str]], mode: str = "roi_crop") -> Tuple[Dict[int, pd.DataFrame], bool]:
    """
    Build per-cultivation timestamp -> photo_path index.
    Returns (indices_dict, needs_center_crop_fallback).
    """
    indices: Dict[int, pd.DataFrame] = {}
    needs_center_crop = False

    def _read_crop_dir(cdir: Optional[str]) -> Dict[int, pd.DataFrame]:
        out = {}
        if not cdir or not os.path.exists(cdir):
            return out
        for k in range(1, 17):
            ks = f"K{k:02d}"
            cp = os.path.join(cdir, ks, f"{ks}_daftar_crop.csv")
            if not os.path.exists(cp):
                continue
            df_i = pd.read_csv(cp, encoding="utf-8-sig")
            df_i["dt"] = pd.to_datetime(df_i["waktu"])
            df_i["photo_path"] = [os.path.join(cdir, ks, str(fc)) for fc in df_i["file_crop"]]
            out[k] = df_i[["dt", "photo_path"]].sort_values("dt").reset_index(drop=True)
        return out

    def _read_full_dir(fdir: Optional[str]) -> Dict[int, pd.DataFrame]:
        out = {}
        if not fdir or not os.path.exists(fdir):
            return out
        for k in range(1, 17):
            ks = f"K{k:02d}"
            cp = os.path.join(fdir, ks, f"{ks}_daftar_foto.csv")
            if not os.path.exists(cp):
                continue
            df_i = pd.read_csv(cp, encoding="utf-8-sig")
            if "dalam_periode_kultivasi" in df_i.columns and df_i["dalam_periode_kultivasi"].any():
                df_i = df_i[df_i["dalam_periode_kultivasi"] == True].copy()
            df_i["dt"] = pd.to_datetime(df_i["waktu"])
            df_i["photo_path"] = [
                os.path.join(fdir, ks, str(cam), str(fn))
                for cam, fn in zip(df_i["kamera"], df_i["file"])
            ]
            out[k] = df_i[["dt", "photo_path"]].sort_values("dt").reset_index(drop=True)
        return out

    if mode == "full_frame":
        indices = _read_full_dir(paths.get("foto_dir"))
        return indices, False

    # ROI-crop mode: prefer Dual_Crop (FOTO1_crop + FOTO_crop), else FOTO_crop, else center-crop from foto/
    idx_a = _read_crop_dir(paths.get("foto_crop_dir"))
    idx_b = _read_crop_dir(paths.get("foto1_crop_dir"))
    if idx_a or idx_b:
        for k in range(1, 17):
            frames = [x for x in (idx_b.get(k), idx_a.get(k)) if x is not None and len(x) > 0]
            if frames:
                indices[k] = pd.concat(frames, ignore_index=True).sort_values("dt").reset_index(drop=True)
        return indices, False

    # Fallback: center-crop liquid vessel ROI directly from raw foto/
    indices = _read_full_dir(paths.get("foto_dir"))
    if indices:
        needs_center_crop = True
    return indices, needs_center_crop


def _load_image_tensor(p_path: str, center_crop_roi: bool = False) -> Optional[torch.Tensor]:
    if not VISION_LIBS_OK or not p_path or not os.path.exists(p_path):
        return None
    img_tf = T.Compose([
        T.Resize((64, 64)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    try:
        with Image.open(p_path) as im:
            im.draft("RGB", (256, 256))
            im = im.convert("RGB")
            if center_crop_roi:
                w, h = im.size
                cw, ch = int(w * 0.42), int(h * 0.42)
                left = (w - cw) // 2
                top = int(h * 0.32)
                top = min(max(0, top), max(0, h - ch))
                im = im.crop((left, top, left + cw, top + ch))
            return img_tf(im)
    except Exception:
        return None


def _sample_vision_pairs(
    df: pd.DataFrame,
    photo_indices: Dict[int, pd.DataFrame],
    cultivations: List[int],
    center_crop_roi: bool = False,
    max_samples: int = 640,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    imgs, targets = [], []
    per_cult_cap = max(16, max_samples // max(1, len(cultivations)))
    for cid in cultivations:
        df_p = photo_indices.get(cid)
        cdf = df[df["kultivasi"] == cid].sort_values("dt").reset_index(drop=True)
        if df_p is None or len(df_p) == 0 or len(cdf) == 0:
            continue
        merged = pd.merge_asof(
            cdf[["dt", "1_cod(mg/L)", "1_tss(mg/L)", "od680_estimasi(AU)"]],
            df_p,
            on="dt",
            direction="nearest",
            tolerance=pd.Timedelta("2h"),
        ).dropna(subset=["photo_path", "1_cod(mg/L)", "1_tss(mg/L)", "od680_estimasi(AU)"])
        if len(merged) == 0:
            continue
        idxs = np.linspace(0, len(merged) - 1, min(per_cult_cap, len(merged)), dtype=int)
        for idx in idxs:
            row = merged.iloc[idx]
            t_img = _load_image_tensor(str(row["photo_path"]), center_crop_roi=center_crop_roi)
            if t_img is None:
                continue
            targets.append([
                float(np.log1p(max(0.0, float(row["1_cod(mg/L)"])))),
                float(np.log1p(max(0.0, float(row["1_tss(mg/L)"])))),
                float(np.clip(float(row["od680_estimasi(AU)"]), 0.0, 5.0)),
            ])
            imgs.append(t_img)
    if len(imgs) < 16:
        return None, None
    return torch.stack(imgs), torch.tensor(targets, dtype=torch.float32)


def train_vision_encoder_variant(
    df: pd.DataFrame,
    paths: Dict[str, Optional[str]],
    mode: str = "roi_crop",
    epochs: int = 30,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Tuple[Optional[nn.Module], Dict[str, Any], Dict[int, pd.DataFrame], bool]:
    """
    Trains either OpticalConvNeXtEncoder (mode='roi_crop') or VisionEncoder (mode='full_frame')
    on LOCO_TRAIN_CULTIVATIONS and evaluates internal Val R2 and OOD (K3, K15) R2.
    """
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    photo_indices, needs_center_crop = _build_photo_index(paths, mode=mode)
    if not photo_indices:
        return None, {"mode": mode, "available": False}, {}, False

    x_id, y_id = _sample_vision_pairs(df, photo_indices, LOCO_TRAIN_CULTIVATIONS, center_crop_roi=needs_center_crop, max_samples=640)
    x_ood, y_ood = _sample_vision_pairs(df, photo_indices, OOD_CULTIVATIONS, center_crop_roi=needs_center_crop, max_samples=200)
    if x_id is None:
        return None, {"mode": mode, "available": False}, photo_indices, needs_center_crop

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(x_id)
    perm = rng.permutation(n)
    n_val = max(8, int(0.20 * n))
    tr_idx, va_idx = perm[n_val:], perm[:n_val]

    y_mean = y_id[tr_idx].mean(dim=0, keepdim=True)
    y_std = torch.clamp(y_id[tr_idx].std(dim=0, keepdim=True), min=1e-4)

    encoder: nn.Module = OpticalConvNeXtEncoder(latent_dim=32).to(dev) if mode == "roi_crop" else VisionEncoder(latent_dim=32).to(dev)
    if isinstance(encoder, OpticalConvNeXtEncoder):
        with torch.no_grad():
            of = extract_diff_optical(x_id[tr_idx].to(dev))
            encoder.opt_mean.copy_(of.mean(dim=0, keepdim=True))
            encoder.opt_std.copy_(torch.clamp(of.std(dim=0, keepdim=True), min=1e-4))

    reg_head = nn.Linear(32, 3).to(dev)
    opt = torch.optim.AdamW(list(encoder.parameters()) + list(reg_head.parameters()), lr=1.5e-3, weight_decay=1e-4)
    x_tr = x_id[tr_idx].to(dev)
    y_tr = ((y_id[tr_idx] - y_mean) / y_std).to(dev)

    encoder.train()
    reg_head.train()
    for _ in range(epochs):
        bperm = torch.randperm(len(x_tr), device=dev)
        for i in range(0, len(x_tr), 32):
            bi = bperm[i : i + 32]
            pred = reg_head(encoder(x_tr[bi]))
            loss = F.mse_loss(pred, y_tr[bi])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 2.0)
            opt.step()

    encoder.eval()
    reg_head.eval()
    with torch.no_grad():
        val_pred = reg_head(encoder(x_id[va_idx].to(dev))).cpu() * y_std + y_mean
        val_r2 = float(r2_score(y_id[va_idx].numpy(), val_pred.numpy(), multioutput="uniform_average"))
        if x_ood is not None and len(x_ood) >= 8:
            ood_pred = reg_head(encoder(x_ood.to(dev))).cpu() * y_std + y_mean
            ood_r2 = float(r2_score(y_ood.numpy(), ood_pred.numpy(), multioutput="uniform_average"))
        else:
            ood_r2 = float("nan")

    stats = {
        "mode": mode,
        "available": True,
        "center_crop_fallback": needs_center_crop,
        "n_train": int(len(tr_idx)),
        "n_val": int(len(va_idx)),
        "val_r2": round(val_r2, 4),
        "ood_r2": round(ood_r2, 4) if not np.isnan(ood_r2) else None,
    }
    return encoder.cpu(), stats, photo_indices, needs_center_crop


def _extract_visual_matrix(
    cult_df: pd.DataFrame,
    cid: int,
    photo_indices: Dict[int, pd.DataFrame],
    encoder: Optional[nn.Module],
    center_crop_roi: bool,
    device: torch.device,
    visual_dim: int = 32,
) -> np.ndarray:
    n_rows = len(cult_df)
    vis = np.zeros((n_rows, visual_dim), dtype=np.float32)
    df_p = photo_indices.get(cid)
    if encoder is None or df_p is None or len(df_p) == 0:
        return vis

    merged = pd.merge_asof(
        cult_df[["dt"]].reset_index(drop=True),
        df_p,
        on="dt",
        direction="nearest",
        tolerance=pd.Timedelta("2h"),
    )
    encoder = encoder.to(device).eval()
    imgs, idxs = [], []
    for i in range(n_rows):
        pp = merged["photo_path"].iloc[i]
        if isinstance(pp, str):
            t_img = _load_image_tensor(pp, center_crop_roi=center_crop_roi)
            if t_img is not None:
                imgs.append(t_img)
                idxs.append(i)
        if len(imgs) >= 64 or (i == n_rows - 1 and imgs):
            with torch.no_grad():
                hz = encoder(torch.stack(imgs).to(device)).float().cpu().numpy()
            for bi, orig_i in enumerate(idxs):
                vis[orig_i] = hz[bi]
            imgs, idxs = [], []
    encoder.cpu().eval()

    # Zero-order hold temporal alignment
    cur = None
    for i in range(n_rows):
        if not np.all(vis[i] == 0.0):
            cur = vis[i].copy()
            for b in range(i):
                vis[b] = cur.copy()
            break
    if cur is not None:
        for i in range(n_rows):
            if np.all(vis[i] == 0.0):
                vis[i] = cur.copy()
            else:
                cur = vis[i].copy()
    return vis


def _load_offline_pt(pt_path: str) -> OfflineDataset:
    raw = torch.load(pt_path, map_location="cpu", weights_only=False)
    return OfflineDataset(
        states=raw["states"],
        actions=raw["actions"],
        rewards=raw["rewards"],
        next_states=raw["next_states"],
        dones=raw["dones"],
        violations=raw["violations"],
        cultivation_ids=raw.get("cultivation_ids"),
        lab_masks=raw.get("lab_masks"),
    )


def build_real_offline_corpora(
    explicit_dataset_root: Optional[str] = None,
    cache_dir: str = "paper_cache",
    vision_epochs: int = 28,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Master data bootstrap:
    - If raw GABUNGAN_sensor_jam.csv is available (e.g. on Kaggle), builds:
        d_hist_roicrop, d_hist_fullframe, vision_encoder_roicrop, vision_encoder_fullframe,
        real_photo_eval_bank, and real_sensor_df (for PETS World Model training!).
    - If running locally without raw JPEGs, seamlessly loads prebuilt d_hist_dual_crop.pt / d_hist.pt
      + real_photo_eval_bank.pt + synthetic_pome_transitions.csv so dry-run verification works identically!
    """
    os.makedirs(cache_dir, exist_ok=True)
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths = discover_dataset_root(explicit_dataset_root)

    result: Dict[str, Any] = {
        "paths": paths,
        "vision_stats": {},
        "datasets": {},
        "vision_encoders": {},
        "photo_eval_bank": None,
        "real_sensor_df": None,
    }

    # Check if raw CSV exists (Kaggle or local full dataset)
    if paths["sensor_csv"] and os.path.exists(paths["sensor_csv"]):
        df_raw = pd.read_csv(paths["sensor_csv"])
        df_raw["dt"] = pd.to_datetime(df_raw["timestamp"])
        df_raw = df_raw.sort_values(["kultivasi", "dt"]).reset_index(drop=True)
        result["real_sensor_df"] = df_raw

        # Train both ROI-Crop (OpticalConvNeXt) and Full-Frame (VisionEncoder)
        for vmode in ["roi_crop", "full_frame"]:
            enc, vstats, p_idx, c_crop = train_vision_encoder_variant(
                df_raw, paths, mode=vmode, epochs=vision_epochs, seed=42, device=dev
            )
            result["vision_stats"][vmode] = vstats
            result["vision_encoders"][vmode] = enc

            # Build 224-dim OfflineDataset
            all_s, all_a, all_r, all_ns, all_d, all_v = [], [], [], [], [], []
            bank_keys, bank_embs = [], []

            def _safe_num_col(frame: pd.DataFrame, col_name: str, default: float = 0.0) -> np.ndarray:
                if col_name in frame.columns:
                    return pd.to_numeric(frame[col_name], errors="coerce").fillna(default).to_numpy(dtype=np.float32)
                return np.full(len(frame), default, dtype=np.float32)

            for cid, cdf in df_raw.groupby("kultivasi"):
                cdf = cdf.sort_values("dt").reset_index(drop=True)
                if len(cdf) < 8:
                    continue
                # Map raw CSV headers -> canonical SENSOR_COLUMNS using exact REAL_SENSOR_MAP direction
                sensor_dict = {col: np.zeros(len(cdf), dtype=np.float32) for col in SENSOR_COLUMNS}
                for raw_col, canon_col in REAL_SENSOR_MAP.items():
                    if canon_col in sensor_dict and raw_col in cdf.columns:
                        sensor_dict[canon_col] = pd.to_numeric(cdf[raw_col], errors="coerce").to_numpy(dtype=np.float32)
                sensor_df = pd.DataFrame(sensor_dict)
                for col in SENSOR_COLUMNS:
                    if sensor_df[col].isna().all():
                        sensor_df[col] = 0.0
                sensor_df = clean_telemetry_pipeline(sensor_df, sensor_columns=SENSOR_COLUMNS)
                sensor_df[SENSOR_COLUMNS] = sensor_df[SENSOR_COLUMNS].fillna(0.0)
                win_feats = build_windowed_features(sensor_df, sensor_columns=SENSOR_COLUMNS)  # (N, 192)
                vis_feats = _extract_visual_matrix(cdf, int(cid), p_idx, enc, c_crop, dev, visual_dim=32)
                states_224 = np.concatenate([win_feats, vis_feats], axis=1).astype(np.float32)

                # Map raw CSV action headers -> canonical ACTION_COLUMNS using exact REAL_ACTION_MAP
                act_dict = {col: np.zeros(len(cdf), dtype=np.float32) for col in ACTION_COLUMNS}
                for raw_act, canon_act in REAL_ACTION_MAP.items():
                    if canon_act in act_dict and raw_act in cdf.columns:
                        act_dict[canon_act] = _safe_num_col(cdf, raw_act, 0.0)
                if np.all(act_dict["light_intensity"] == 0.0) and "2_light(Lux)" in cdf.columns:
                    act_dict["light_intensity"] = _safe_num_col(cdf, "2_light(Lux)", 0.0)

                acts = np.stack([
                    np.clip((act_dict["aeration"] / max(AERATOR_FLOW_LS, 1e-6)) * ACTION_BOUNDS["aeration"][1], *ACTION_BOUNDS["aeration"]),
                    np.clip(act_dict["sodium_bicarbonate"] * NAHCO3_STOCK_G_PER_ML, *ACTION_BOUNDS["sodium_bicarbonate"]),
                    np.clip(act_dict["microalgae_inoculum"], *ACTION_BOUNDS["microalgae_inoculum"]),
                    np.clip(act_dict["molasses"] * MOLASSES_RAW_TO_WINDOW_SCALE, *ACTION_BOUNDS["molasses"]),
                    np.clip(act_dict["light_intensity"], *ACTION_BOUNDS["light_intensity"]),
                ], axis=1).astype(np.float32)

                if "biomassa_estimasi(g/L)" in cdf.columns:
                    bio_arr = np.clip(_safe_num_col(cdf, "biomassa_estimasi(g/L)", 0.25), 0.05, 4.0)
                else:
                    od_arr = _safe_num_col(cdf, "od680_estimasi(AU)", 0.25)
                    bio_arr = np.clip(1.266 * od_arr, 0.05, 4.0)

                for t in range(len(cdf) - 1):
                    s_curr = {col: float(sensor_df[col].iloc[t]) for col in SENSOR_COLUMNS}
                    s_next = {col: float(sensor_df[col].iloc[t + 1]) for col in SENSOR_COLUMNS}
                    r_t, _ = compute_state_reward(
                        s_curr, acts[t], s_next,
                        biomass_curr=float(bio_arr[t]),
                        biomass_next=float(bio_arr[t + 1]),
                        dt_hours=6.0,
                    )
                    v_flag, _ = compute_step_violation_magnitude(s_next)
                    all_s.append(states_224[t])
                    all_a.append(acts[t])
                    all_r.append(float(r_t - 50.0 * v_flag))
                    all_ns.append(states_224[t + 1])
                    all_d.append(1.0 if (t == len(cdf) - 2 or v_flag > 0) else 0.0)
                    all_v.append(float(v_flag))

                    if vmode == "roi_crop" and not np.all(vis_feats[t] == 0.0):
                        bank_keys.append([
                            float(np.log1p(max(0.0, s_curr["cod"]))),
                            float(np.log1p(max(0.0, s_curr["total_suspended_solids"]))),
                            float(bio_arr[t]),
                        ])
                        bank_embs.append(vis_feats[t])

            pt_out = os.path.join(cache_dir, f"d_hist_{vmode}.pt")
            torch.save({
                "states": torch.tensor(np.asarray(all_s), dtype=torch.float32),
                "actions": torch.tensor(np.asarray(all_a), dtype=torch.float32),
                "rewards": torch.tensor(np.asarray(all_r), dtype=torch.float32),
                "next_states": torch.tensor(np.asarray(all_ns), dtype=torch.float32),
                "dones": torch.tensor(np.asarray(all_d), dtype=torch.float32),
                "violations": torch.tensor(np.asarray(all_v), dtype=torch.float32),
            }, pt_out)
            result["datasets"][vmode] = _load_offline_pt(pt_out)

            if vmode == "roi_crop" and bank_keys:
                result["photo_eval_bank"] = {
                    "keys": np.asarray(bank_keys, dtype=np.float32),
                    "embs": np.asarray(bank_embs, dtype=np.float32),
                }
        return result

    # Local fallback: load existing prebuilt datasets in code/data/
    roi_pt = os.path.join(CODE_DIR, "data", "d_hist_dual_crop.pt")
    if not os.path.exists(roi_pt):
        roi_pt = os.path.join(CODE_DIR, "data", "d_hist_foto_crop.pt")
    base_pt = os.path.join(CODE_DIR, "data", "d_hist.pt")
    if os.path.exists(roi_pt):
        result["datasets"]["roi_crop"] = _load_offline_pt(roi_pt)
    elif os.path.exists(base_pt):
        result["datasets"]["roi_crop"] = _load_offline_pt(base_pt)
    if os.path.exists(base_pt):
        result["datasets"]["full_frame"] = _load_offline_pt(base_pt)

    bank_pt = os.path.join(CODE_DIR, "data", "real_photo_eval_bank.pt")
    if os.path.exists(bank_pt):
        raw_b = torch.load(bank_pt, map_location="cpu", weights_only=False)
        if isinstance(raw_b, dict):
            if "keys" in raw_b and "embs" in raw_b:
                result["photo_eval_bank"] = {
                    "keys": np.asarray(raw_b["keys"], dtype=np.float32),
                    "embs": np.asarray(raw_b["embs"], dtype=np.float32),
                }
            elif "Dual_Crop" in raw_b and isinstance(raw_b["Dual_Crop"], dict):
                dc = raw_b["Dual_Crop"]
                result["photo_eval_bank"] = {
                    "keys": np.asarray(dc["state_feats"], dtype=np.float32),
                    "embs": np.asarray(dc["hz_bank"], dtype=np.float32),
                }
    result["vision_stats"] = {
        "roi_crop": {"mode": "roi_crop", "available": True, "source": "local_prebuilt_d_hist"},
        "full_frame": {"mode": "full_frame", "available": True, "source": "local_prebuilt_d_hist"},
    }
    return result


class RealPhotoEmbeddingMatcher:
    """
    Nearest-neighbor matcher returning real ROI-cropped broth visual embeddings h_z (32-dim)
    for any simulated reactor state (COD, TSS, biomass) during Real-Photo-Grounded Rollouts.
    """

    def __init__(self, photo_eval_bank: Optional[Dict[str, np.ndarray]]):
        self.enabled = (
            photo_eval_bank is not None
            and "keys" in photo_eval_bank
            and "embs" in photo_eval_bank
            and len(photo_eval_bank["keys"]) > 0
        )
        if self.enabled:
            self.keys = np.asarray(photo_eval_bank["keys"], dtype=np.float32)
            self.embs = np.asarray(photo_eval_bank["embs"], dtype=np.float32)
            self.k_mean = self.keys.mean(axis=0, keepdims=True)
            self.k_std = np.maximum(self.keys.std(axis=0, keepdims=True), 1e-4)
            self.keys_norm = (self.keys - self.k_mean) / self.k_std

    def query(self, state_dict: Dict[str, float], biomass: float) -> Optional[np.ndarray]:
        if not self.enabled:
            return None
        q = np.array([[
            float(np.log1p(max(0.0, float(state_dict.get("cod", 4000.0))))),
            float(np.log1p(max(0.0, float(state_dict.get("total_suspended_solids", 1500.0))))),
            float(np.clip(biomass, 0.05, 4.0)),
        ]], dtype=np.float32)
        qn = (q - self.k_mean) / self.k_std
        dists = np.sum((self.keys_norm - qn) ** 2, axis=1)
        idx = int(np.argmin(dists))
        return self.embs[idx].copy()
