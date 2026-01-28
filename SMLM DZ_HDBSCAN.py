# -*- coding: utf-8 -*-
"""
SMLM JF635b-HTL per-nucleus clustering pipeline (ThunderSTORM CSV → nucleus assignment → track removal → HDBSCAN)

This script is designed for batch-processing multiple proteins and fields of view (FOVs).
It assigns localizations to nuclei using a provided nuclear mask, removes short temporal tracks
(likely repeated localizations from blinking), then performs per-nucleus spatial clustering using HDBSCAN.

Key features
------------
- Per-nucleus HDBSCAN clustering (noise labeled as -1)
- Track removal based on spatial proximity within a frame gap
- Cluster metrics focused on compaction via radius of gyration (Rg); no shape metrics
- Per-field overlay exports (with and without DAPI image)
- Optional "large vs small vs free" overlays using a per-protein size quantile threshold
- A single global SVG colorbar for Rg (for Illustrator)

Date: 2026-01-28

Author: Om Mattagajasingh (om.mattagajasingh@umontreal.ca)

"""


import os

# ------------------ Hardening: set BEFORE numpy/matplotlib import ------------------
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["LOKY_MAX_CPU_COUNT"] = "1"

# =========================================================
# USER CONFIG
# =========================================================
MASTER_FOLDER = r"C:\Users\ommma\zenklusenlab Dropbox\Om mattagajasingh\01 Imaging\01 JF635b Imaging\01 All Data"

PROTEINS = {
    "H3":       ["H3_Mov1", "H3_Mov2", "H3_Mov3", "H3_Mov4", "H3_Mov5", "H3_Mov6"],
    "2025-12-22 C":       ["2025-12-22 C_Mov1", "2025-12-22 C_Mov2", "2025-12-22 C_Mov3", "2025-12-22 C_Mov4", "2025-12-22 C_Mov5", "2025-12-22 C_Mov6"],
    "2025-12-22 C-DRB100":   ["2025-12-22 C-DRB100_Mov1", "2025-12-22 C-DRB100_Mov2", "2025-12-22 C-DRB100_Mov3", "2025-12-22 C-DRB100_Mov4", "2025-12-22 C-DRB100_Mov5", "2025-12-22 C-DRB100_Mov6"],
    
    
}


FILENAME_PATTERNS = {
    "ts":   "{base}_TS.csv",
    "mask": "{base}_Mask.tif",
    "DAPI":  "{base}_DAPI.tif",
}

PROTEIN_COLORS = {
    "2025-12-22 C": "#1f77b4",
    "2025-12-22 C-DRB100": "#8172B3",
    
    "H3": "#D2322D",
}

ALL_RESULTS_DIR = os.path.join(MASTER_FOLDER, "All_data_Results")
os.makedirs(ALL_RESULTS_DIR, exist_ok=True)

# =========================================================
# Output naming (simplified, GitHub-friendly)
# =========================================================
# The folder structure already encodes context:
#   All_data_Results/<protein>/<field>/
# Therefore filenames can be short while staying unambiguous.
#
# Top-level CSVs (saved in All_data_Results/):
OUT_NUCLEI_CSV        = "nuclei_summary.csv"
OUT_CLUSTERS_CSV      = "clusters_summary.csv"
OUT_LOCALIZATIONS_CSV = "localizations_labeled.csv"
OUT_COMPOSITION_CSV   = "nuclei_cluster_composition.csv"

# Per-field PNG naming (saved in All_data_Results/<protein>/<field>/):
#   <field>_raw_nm.png
#   <field>_clusters_random_nm.png
#   <field>_clusters_rg_nm.png
#   <field>_raw_DAPI.png
#   <field>_clusters_random_DAPI.png
#   <field>_clusters_rg_DAPI.png
#
# Additional size-class overlay (large/small/free):
#   <field>_clusters_size_nm.png
#   <field>_clusters_size_DAPI.png


# Matplotlib config folder (avoids Windows font cache/path weirdness)
MPLCFG = os.path.join(ALL_RESULTS_DIR, "_mplconfig")
os.makedirs(MPLCFG, exist_ok=True)
os.environ["MPLCONFIGDIR"] = MPLCFG

# =========================================================
# Imports (after env hardening)
# =========================================================
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from PIL import Image
from scipy.ndimage import label as ndi_label

try:
    import hdbscan
except ImportError as e:
    raise ImportError("hdbscan is required. Install with:\n\n    pip install hdbscan\n") from e

# =========================================================
# Imaging geometry
# =========================================================
TS_FOV_UM  = 40.63
DAPI_FOV_UM = 40.63


# =========================================================
# Overlay export geometry (USER REQUEST)
# =========================================================
OVERLAY_FOV_UM = TS_FOV_UM
OVERLAY_FOV_NM = OVERLAY_FOV_UM * 1000.0

OVERLAY_OUT_PX = 1280
OVERLAY_DPI    = 200
OVERLAY_FIG_IN = OVERLAY_OUT_PX / OVERLAY_DPI  # 6.4 inches

CROP_DAPI_TO_TS_FOV = True

# =========================================================
# Clustering / filtering params
# =========================================================
HDBSCAN_MIN_CLUSTER_SIZE = 10
HDBSCAN_MIN_SAMPLES      = 50

FRAME_GAP          = 2
LINK_RADIUS_FACTOR = 1.5
MAX_LINK_RADIUS_NM = 500.0

UNC_MAX     = None
SIGMA_MIN   = None
SIGMA_MAX   = None
INT_MIN     = None
CHI2_MAX    = None
BKGSTD_MAX  = None
OFFSET_MAX  = None

# =========================================================
# Visualization params
# =========================================================
RAW_DOT_SIZE     = 0.2
RAW_ALPHA        = 0.4
CLUSTER_DOT_SIZE = 0.3
CLUSTER_ALPHA    = 0.8
NOISE_ALPHA      = 0.2

# =========================================================
# Global Rg color scale for plotting (USER-EDITABLE)
# NOTE: This enforces a single, comparable color scale across fields.
# =========================================================
RG_GLOBAL_VMIN = 0.0   # nm (edit as needed)
RG_GLOBAL_VMAX = 100.0   # nm (edit as needed)
EXPORT_GLOBAL_RG_COLORBAR = True
# Optional: override output name. If left as None, a name is generated from vmin/vmax.
GLOBAL_RG_COLORBAR_SVG = None

CONTRAST_LOW_PCT  = 2
CONTRAST_HIGH_PCT = 99
BRIGHTNESS_FACTOR = 1.0

# =========================================================
# Additional analysis (USER REQUEST: keep at 0.80 for now)
# =========================================================
LARGE_CLUSTER_QUANTILE = 0.70  # per-protein quantile on cluster size (n_localizations) to define "large"

# =========================================================
# Column names
# =========================================================
COL_FRAME  = "frame"
COL_X_NM   = "x [nm]"
COL_Y_NM   = "y [nm]"
COL_SIGMA  = "sigma [nm]"
COL_INT    = "intensity [photon]"
COL_OFFSET = "offset [photon]"
COL_BKG    = "bkgstd [photon]"
COL_CHI2   = "chi2"
COL_UNC    = "uncertainty [nm]"

REQUIRED_COLS = [
    COL_FRAME, COL_X_NM, COL_Y_NM,
    COL_SIGMA, COL_INT, COL_OFFSET, COL_BKG, COL_CHI2, COL_UNC
]

# =========================================================
# Utilities
# =========================================================
def ensure_columns(df, cols):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

def basic_filter(df):
    """Apply optional quality filters to the ThunderSTORM localization table.

Any threshold set to None is ignored. Returns (filtered_df, boolean_mask)."""

    m = np.ones(len(df), dtype=bool)
    if UNC_MAX    is not None: m &= (df[COL_UNC]    < UNC_MAX)
    if SIGMA_MIN  is not None: m &= (df[COL_SIGMA]  > SIGMA_MIN)
    if SIGMA_MAX  is not None: m &= (df[COL_SIGMA]  < SIGMA_MAX)
    if INT_MIN    is not None: m &= (df[COL_INT]    > INT_MIN)
    if CHI2_MAX   is not None: m &= (df[COL_CHI2]   < CHI2_MAX)
    if BKGSTD_MAX is not None: m &= (df[COL_BKG]    < BKGSTD_MAX)
    if OFFSET_MAX is not None: m &= (df[COL_OFFSET] < OFFSET_MAX)
    return df[m].copy(), m

def load_DAPI_image(DAPI_path):
    arr = np.array(Image.open(DAPI_path))
    if arr.ndim == 3:
        arr = arr[..., 0]
    img = arr.astype(np.float32)
    vmin, vmax = np.percentile(img, [CONTRAST_LOW_PCT, CONTRAST_HIGH_PCT])
    if vmax <= vmin:
        img_norm = (img - img.min()) / (img.max() - img.min() + 1e-9)
    else:
        img_norm = (np.clip(img, vmin, vmax) - vmin) / (vmax - vmin + 1e-12)
    img_norm *= BRIGHTNESS_FACTOR
    return np.clip(img_norm, 0, 1)

def load_and_label_mask(mask_path, expected_shape):
    mask_img = np.array(Image.open(mask_path))
    if mask_img.ndim == 3:
        mask_img = mask_img[..., 0]
    if mask_img.shape != expected_shape:
        raise ValueError(f"Mask shape {mask_img.shape} != expected {expected_shape}")

    vals = np.unique(mask_img)
    nonzero_vals = vals[vals != 0]
    if nonzero_vals.size == 0:
        print("WARNING: Mask has no non-zero pixels; treating as no nuclei.")
        return np.zeros_like(mask_img, dtype=int), 0

    if nonzero_vals.size == 1:
        labeled, n = ndi_label(mask_img > 0)
        print(f"Mask appears binary; found {n} nuclei.")
        return labeled, int(n)

    labeled = mask_img.astype(int)
    n = len(np.unique(labeled)) - (1 if 0 in np.unique(labeled) else 0)
    print(f"Mask appears labeled; {n} nuclei.")
    return labeled, int(n)

def coords_nm_to_DAPI_px(x_nm, y_nm, DAPI_shape):
    H, W = DAPI_shape
    DAPI_px_per_um = W / DAPI_FOV_UM
    scale = DAPI_FOV_UM / TS_FOV_UM
    x_um = np.asarray(x_nm, dtype=float) / 1000.0
    y_um = np.asarray(y_nm, dtype=float) / 1000.0
    x_px = (x_um * scale) * DAPI_px_per_um
    y_px = (y_um * scale) * DAPI_px_per_um
    return x_px, y_px

def fig_save_fullframe(fig, out_path, dpi=OVERLAY_DPI):
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)

# =========================================================
# Clustering + metrics (NO shape metrics)
# =========================================================
def run_hdbscan_and_metrics(df, min_cluster_size, min_samples):
    """Run HDBSCAN on (x,y) in nanometers and compute per-cluster metrics.

Returns (labels, cluster_metrics_df). Noise points have label -1.
Metrics include centroid, median/max radius, and radius of gyration (Rg)."""

    x = df[COL_X_NM].to_numpy(float)
    y = df[COL_Y_NM].to_numpy(float)
    coords = np.column_stack([x, y])

    if coords.shape[0] < min_cluster_size:
        labels = np.full(coords.shape[0], -1, dtype=int)
        return labels, pd.DataFrame()

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        cluster_selection_method="leaf",
        core_dist_n_jobs=1
    )
    labels = clusterer.fit_predict(coords)

    rows = []
    for cid in np.unique(labels):
        if cid == -1:
            continue
        m = labels == cid
        xc = x[m]
        yc = y[m]
        if xc.size == 0:
            continue

        cx = float(np.mean(xc))
        cy = float(np.mean(yc))
        dx = xc - cx
        dy = yc - cy

        r = np.sqrt(dx*dx + dy*dy)
        median_r = float(np.median(r))
        max_r = float(np.max(r))
        rg = float(np.sqrt(np.mean(r*r)))

        density_proxy = float(xc.size / (np.pi * (rg*rg + 1e-12)))

        rows.append({
            "cluster_id": int(cid),
            "n_localizations": int(xc.size),
            "centroid_x_nm": cx,
            "centroid_y_nm": cy,
            "median_radius_nm": median_r,
            "max_radius_nm": max_r,
            "radius_gyration_nm": rg,
            "diameter_median_nm": 2.0 * median_r,
            "diameter_max_nm": 2.0 * max_r,
            "diameter_Rg_nm": 2.0 * rg,
            "density_proxy_per_nm2": density_proxy
        })

    return labels, pd.DataFrame(rows)

def temporal_link_nucleus(df_nuc, r_link_nm, frame_gap):
    """Greedy temporal linking used to identify short tracks (likely repeated detections).

Within a frame gap (FRAME_GAP) and radius r_link_nm, localizations are linked.
Any track with length >=2 is flagged for removal (returned as indices)."""

    if df_nuc.empty:
        return np.array([], dtype=int)

    sub = df_nuc.sort_values(by=COL_FRAME)
    frames = sub[COL_FRAME].to_numpy()
    xs = sub[COL_X_NM].to_numpy(float)
    ys = sub[COL_Y_NM].to_numpy(float)
    idxs = sub.index.to_numpy()

    r2 = float(r_link_nm) ** 2
    tracks = []

    for f, x, y, idx in zip(frames, xs, ys, idxs):
        tracks = [t for t in tracks if (f - t["last_frame"]) <= frame_gap]

        best = None
        best_d2 = None
        for t in tracks:
            dx = x - t["last_x"]
            dy = y - t["last_y"]
            d2 = dx*dx + dy*dy
            if d2 <= r2 and (best_d2 is None or d2 < best_d2):
                best_d2 = d2
                best = t

        if best is None:
            tracks.append({"indices":[idx], "last_frame":int(f), "last_x":float(x), "last_y":float(y)})
        else:
            best["indices"].append(idx)
            best["last_frame"] = int(f)
            best["last_x"] = float(x)
            best["last_y"] = float(y)

    to_remove = []
    for t in tracks:
        if len(t["indices"]) >= 2:
            to_remove.extend(t["indices"])
    return np.unique(np.array(to_remove, dtype=int))

# =========================================================
# Field PNGs (no tight_layout)
# =========================================================
def make_field_pngs(df_step2_field, cluster_stats_field, DAPI_img, out_dir, prefix):
    """Export per-field overlay PNGs with and without the DAPI background.

Modes:
- raw: all localizations (cyan)
- random: clusters colored by tab20, noise in light gray
- rg: clusters colored by cluster-level Rg using a fixed global colormap range

Note: per-field colorbars are intentionally omitted; a single SVG global colorbar is exported at the end."""

    if df_step2_field.empty:
        return

    x_nm = df_step2_field[COL_X_NM].to_numpy(float)
    y_nm = df_step2_field[COL_Y_NM].to_numpy(float)
    labels = df_step2_field["cluster_id_step2"].to_numpy(int)

    cluster_labels = [lab for lab in np.unique(labels) if lab != -1]
    n_clusters = max(len(cluster_labels), 1)
    cmap_rand = plt.colormaps["tab20"]

    # NOTE (2026-01-16): Per-user request, we do NOT draw a colorbar on the per-field PNGs.
    # A single, standalone *global* colorbar is exported once (SVG) at the end of the run.

    def draw(mode="raw", use_DAPI=False):
        fig = plt.figure(figsize=(OVERLAY_FIG_IN, OVERLAY_FIG_IN), dpi=OVERLAY_DPI)
        ax = fig.add_axes([0, 0, 1, 1])

        if use_DAPI and DAPI_img is not None:
            ax.imshow(DAPI_img, cmap="gray", origin="upper")
            xx, yy = coords_nm_to_DAPI_px(x_nm, y_nm, DAPI_img.shape)
        else:
            xx, yy = x_nm, y_nm

        if mode == "raw":
            ax.scatter(xx, yy, s=RAW_DOT_SIZE, c="cyan", alpha=RAW_ALPHA, edgecolors="none")

        elif mode == "random":
            noise = labels == -1
            if np.any(noise):
                ax.scatter(xx[noise], yy[noise], s=RAW_DOT_SIZE, c="lightgrey",
                           alpha=NOISE_ALPHA, edgecolors="none")
            for i, cid in enumerate(cluster_labels):
                m = labels == cid
                color = cmap_rand(i / max(n_clusters - 1, 1))
                ax.scatter(xx[m], yy[m], s=CLUSTER_DOT_SIZE, c=[color],
                           alpha=CLUSTER_ALPHA, edgecolors="none")

        elif mode == "rg":
            noise = labels == -1
            if np.any(noise):
                ax.scatter(xx[noise], yy[noise], s=RAW_DOT_SIZE, c="lightgrey",
                           alpha=NOISE_ALPHA, edgecolors="none")

            if cluster_stats_field is not None and not cluster_stats_field.empty:
                cid_to_rg = dict(zip(cluster_stats_field["cluster_id_local"],
                                     cluster_stats_field["radius_gyration_nm"]))
                rg_vals = np.array([v for v in cid_to_rg.values() if np.isfinite(v)], dtype=float)

                if rg_vals.size > 0:                    # Global, fixed normalization (USER CONFIG)
                    vmin = float(RG_GLOBAL_VMIN)
                    vmax = float(RG_GLOBAL_VMAX)
                    if vmax <= vmin:
                        raise ValueError(f'RG_GLOBAL_VMAX ({vmax}) must be > RG_GLOBAL_VMIN ({vmin}).')

                    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
                    cmap = plt.colormaps["plasma"]

                    # draw clusters colored by their cluster-level Rg
                    for cid in cluster_labels:
                        m = labels == cid
                        rg = cid_to_rg.get(cid, np.nan)
                        if np.isfinite(rg):
                            ax.scatter(xx[m], yy[m], s=CLUSTER_DOT_SIZE,
                                       c=[cmap(norm(rg))], alpha=CLUSTER_ALPHA, edgecolors="none")

                    # Per-field colorbar intentionally omitted (use the global SVG colorbar).

        if not use_DAPI:
            ax.set_aspect("equal", "box")
            ax.invert_yaxis()
        ax.axis("off")
        return fig

    # nm
    fig_save_fullframe(draw("raw", False),    os.path.join(out_dir, f"{prefix}_raw_nm.png"))
    fig_save_fullframe(draw("random", False), os.path.join(out_dir, f"{prefix}_clusters_random_nm.png"))
    fig_save_fullframe(draw("rg", False),     os.path.join(out_dir, f"{prefix}_clusters_Rg_nm.png"))

    # DAPI
    if DAPI_img is not None:
        fig_save_fullframe(draw("raw", True),    os.path.join(out_dir, f"{prefix}_raw_DAPI.png"))
        fig_save_fullframe(draw("random", True), os.path.join(out_dir, f"{prefix}_clusters_random_DAPI.png"))
        fig_save_fullframe(draw("rg", True),     os.path.join(out_dir, f"{prefix}_clusters_Rg_DAPI.png"))


# =========================================================
# Simple plot helpers
# =========================================================
def _ecdf(vals):
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return None, None
    x = np.sort(v)
    y = np.linspace(0, 1, x.size, endpoint=True)
    return x, y

def save_fig(fig, out_path, dpi=300):
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)

def plot_hist(protein, data, xlabel, title, out_path, bins=20):
    v = np.asarray(data, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(v, bins=bins, alpha=0.8, color=PROTEIN_COLORS.get(protein, "#1f77b4"))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    ax.set_title(title)
    save_fig(fig, out_path)

def plot_ecdf_multigroup(df, group_col, value_col, out_path, xlabel, title):
    fig, ax = plt.subplots(figsize=(8, 5))
    any_plotted = False
    for g, sub in df.groupby(group_col):
        x, y = _ecdf(sub[value_col].to_numpy(float))
        if x is None:
            continue
        ax.plot(x, y, linewidth=1.5, label=str(g), color=PROTEIN_COLORS.get(str(g), "#000000"))
        any_plotted = True
    if not any_plotted:
        plt.close(fig)
        return
    ax.set_xlabel(xlabel)
    ax.set_ylabel("ECDF")
    ax.set_title(title)
    ax.legend(fontsize=8)
    save_fig(fig, out_path)

def plot_scatter_multigroup(df, group_col, xcol, ycol, out_path, xlabel, ylabel, title):
    fig, ax = plt.subplots(figsize=(7, 5))
    any_plotted = False
    for g, sub in df.groupby(group_col):
        x = sub[xcol].to_numpy(float)
        y = sub[ycol].to_numpy(float)
        m = np.isfinite(x) & np.isfinite(y)
        if np.sum(m) == 0:
            continue
        ax.scatter(x[m], y[m], s=10, alpha=0.4, label=str(g),
                   c=PROTEIN_COLORS.get(str(g), "#000000"))
        any_plotted = True
    if not any_plotted:
        plt.close(fig)
        return
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8)
    save_fig(fig, out_path)

# ============================================================
# NEW (adds only): large vs small vs free overlays + per-nucleus composition CSV
# ============================================================
def compute_large_thresholds_by_protein(cluster_df):
    """Returns dict: protein -> size threshold (n_localizations) at LARGE_CLUSTER_QUANTILE."""
    thr = {}
    if cluster_df.empty:
        return thr
    for prot, sub in cluster_df.groupby("protein"):
        v = pd.to_numeric(sub["n_localizations"], errors="coerce").to_numpy(float)
        v = v[np.isfinite(v)]
        if v.size == 0:
            continue
        thr[str(prot)] = float(np.quantile(v, LARGE_CLUSTER_QUANTILE))
    return thr

def compute_nucleus_cluster_composition(step2_df_all, cluster_df, thr_by_protein):
    """Summarize, per (protein, field, nucleus), how localizations and clusters split into small vs large.

Large vs small is defined by a per-protein quantile threshold on cluster size (n_localizations)."""

    """
    Writes per (protein, field, nucleus_label) summary:
      - total localizations
      - total in all clusters / small / large
      - fractions in small/large (relative to total localizations)
      - #clusters total / small / large
      - fraction of clusters that are large
    Requires step2_df_all:
      protein, field, nucleus_label, cluster_id_global
    Requires cluster_df:
      protein, cluster_id_global, n_localizations
    """
    if step2_df_all.empty or cluster_df.empty:
        return pd.DataFrame()

    req_step2 = {"protein", "field", "nucleus_label", "cluster_id_global"}
    if not req_step2.issubset(set(step2_df_all.columns)):
        raise ValueError(f"step2_df_all missing columns: {sorted(req_step2 - set(step2_df_all.columns))}")

    req_cluster = {"protein", "cluster_id_global", "n_localizations"}
    if not req_cluster.issubset(set(cluster_df.columns)):
        raise ValueError(f"cluster_df missing columns: {sorted(req_cluster - set(cluster_df.columns))}")

    # protein -> (cluster_id_global -> size)
    size_lookup = {}
    tmp = cluster_df[["protein", "cluster_id_global", "n_localizations"]].dropna().copy()
    tmp["n_localizations"] = pd.to_numeric(tmp["n_localizations"], errors="coerce")
    tmp = tmp.dropna(subset=["n_localizations"]).copy()
    for prot, sub in tmp.groupby("protein"):
        size_lookup[str(prot)] = dict(
            zip(sub["cluster_id_global"].astype(int).to_numpy(),
                sub["n_localizations"].astype(float).to_numpy())
        )

    rows = []
    for (prot, field, nuc), sub in step2_df_all.groupby(["protein", "field", "nucleus_label"], sort=False):
        prot = str(prot)
        field = str(field)
        nuc = int(nuc)

        cids = sub["cluster_id_global"].astype(int).to_numpy()
        total_loc = int(cids.size)

        in_cluster = cids != -1
        loc_in_clusters = int(np.sum(in_cluster))

        thr = float(thr_by_protein.get(prot, np.inf))
        d = size_lookup.get(prot, {})

        sizes = np.array([d.get(int(cid), np.nan) if cid != -1 else np.nan for cid in cids], dtype=float)
        large_mask = in_cluster & np.isfinite(sizes) & (sizes >= thr)
        small_mask = in_cluster & np.isfinite(sizes) & (sizes < thr)

        loc_large = int(np.sum(large_mask))
        loc_small = int(np.sum(small_mask))

        frac_large = (loc_large / total_loc) if total_loc else np.nan
        frac_small = (loc_small / total_loc) if total_loc else np.nan

        uclus = np.unique(cids[in_cluster])
        n_clusters = int(uclus.size)

        if n_clusters > 0:
            u_sizes = np.array([d.get(int(cid), np.nan) for cid in uclus], dtype=float)
            large_c = int(np.sum(np.isfinite(u_sizes) & (u_sizes >= thr)))
            small_c = int(np.sum(np.isfinite(u_sizes) & (u_sizes < thr)))
        else:
            large_c = 0
            small_c = 0

        frac_large_clusters = (large_c / n_clusters) if n_clusters else np.nan

        rows.append({
            "protein": prot,
            "field": field,
            "nucleus": nuc,

            "total_number_of_localizations": total_loc,
            "total_number_in_all_clusters": loc_in_clusters,
            "total_number_in_small_clusters": loc_small,
            "total_number_in_large_clusters": loc_large,

            "fraction_in_small_cluster": frac_small,
            "fraction_in_large_clusters": frac_large,

            "total_number_of_clusters": n_clusters,
            "total_number_of_small_clusters": small_c,
            "total_number_of_large_clustres": large_c,
            "fraction_of_large_clusters": frac_large_clusters,
        })

    return pd.DataFrame(rows)

def save_large_small_free_overlays(step2_df_all, cluster_df, thr_by_protein):
    """Export NEW overlay PNGs showing:
- free/noise localizations (blue)
- small-cluster localizations (cyan)
- large-cluster localizations (magenta)

Large/small threshold is per-protein and based on LARGE_CLUSTER_QUANTILE."""

    """
    Adds two NEW overlays per field into All_data_Results/<protein>/<base>/ :
      <base>_Overlay_large_small_free_nm.png
      <base>_Overlay_large_small_free_DAPI.png (if DAPI exists)

    Large clusters = magenta; small clusters = cyan; free/noise = blue.
    Large/small threshold = per-protein quantile on cluster n_localizations.
    """
    if step2_df_all.empty or cluster_df.empty:
        return

    LARGE_COLOR = "#ff00ff"
    SMALL_COLOR = "#00ffff"
    FREE_COLOR  = "#0000ff"

    # protein -> (cluster_id_global -> size)
    size_lookup = {}
    tmp = cluster_df[["protein", "cluster_id_global", "n_localizations"]].dropna().copy()
    tmp["n_localizations"] = pd.to_numeric(tmp["n_localizations"], errors="coerce")
    tmp = tmp.dropna(subset=["n_localizations"]).copy()
    for prot, sub in tmp.groupby("protein"):
        size_lookup[str(prot)] = dict(
            zip(sub["cluster_id_global"].astype(int).to_numpy(),
                sub["n_localizations"].astype(float).to_numpy())
        )

    for prot, base_list in PROTEINS.items():
        prot_dir_raw = os.path.join(MASTER_FOLDER, prot)
        prot_out_dir = os.path.join(ALL_RESULTS_DIR, prot)
        os.makedirs(prot_out_dir, exist_ok=True)

        thr = float(thr_by_protein.get(str(prot), np.inf))
        d = size_lookup.get(str(prot), {})

        for base in base_list:
            sub = step2_df_all[(step2_df_all["protein"] == prot) & (step2_df_all["field"] == base)].copy()
            if sub.empty:
                continue

            # Output folder matches existing per-field pngs
            field_out = os.path.join(prot_out_dir, base)
            os.makedirs(field_out, exist_ok=True)

            x = sub[COL_X_NM].to_numpy(float)
            y = sub[COL_Y_NM].to_numpy(float)
            cid = sub["cluster_id_global"].astype(int).to_numpy()

            free = cid == -1
            sizes = np.array([d.get(int(c), np.nan) if c != -1 else np.nan for c in cid], dtype=float)
            large = (~free) & np.isfinite(sizes) & (sizes >= thr)
            small = (~free) & np.isfinite(sizes) & (sizes < thr)

            # ---- nm overlay ----
            out_nm = os.path.join(field_out, f"{base}_clusters_size_nm.png")
            fig, ax = plt.subplots(figsize=(6.0, 6.0))
            ax.scatter(x[free],  y[free],  s=2, c=FREE_COLOR,  alpha=0.55, linewidths=0, label="Free (noise)")
            ax.scatter(x[small], y[small], s=2, c=SMALL_COLOR, alpha=0.65, linewidths=0, label="Small clusters")
            ax.scatter(x[large], y[large], s=2, c=LARGE_COLOR, alpha=0.85, linewidths=0, label="Large clusters")
            ax.set_aspect("equal", adjustable="box")
            ax.invert_yaxis()
            ax.set_xlabel("x (nm)")
            ax.set_ylabel("y (nm)")
            ax.set_title(
                f"{prot} | {base}\n"
                f"Large = n_localizations ≥ Q{LARGE_CLUSTER_QUANTILE:.2f} threshold ({thr:.0f})"
            )
            ax.legend(loc="upper right", fontsize=8, frameon=True)
            fig.savefig(out_nm, dpi=250)
            plt.close(fig)

            # ---- DAPI overlay (if DAPI exists) ----
            DAPI_path = os.path.join(prot_dir_raw, FILENAME_PATTERNS["DAPI"].format(base=base))
            if os.path.isfile(DAPI_path):
                try:
                    DAPI = load_DAPI_image(DAPI_path)
                    xx, yy = coords_nm_to_DAPI_px(x, y, DAPI.shape)

                    out_DAPI = os.path.join(field_out, f"{base}_clusters_size_DAPI.png")
                    fig, ax = plt.subplots(figsize=(6.0, 6.0))
                    ax.imshow(DAPI, cmap="gray", origin="upper")
                    ax.scatter(xx[free],  yy[free],  s=2, c=FREE_COLOR,  alpha=0.50, linewidths=0, label="Free (noise)")
                    ax.scatter(xx[small], yy[small], s=2, c=SMALL_COLOR, alpha=0.60, linewidths=0, label="Small clusters")
                    ax.scatter(xx[large], yy[large], s=2, c=LARGE_COLOR, alpha=0.80, linewidths=0, label="Large clusters")
                    ax.set_aspect("equal", adjustable="box")
                    ax.set_xlim(0, DAPI.shape[1])
                    ax.set_ylim(DAPI.shape[0], 0)
                    ax.set_xlabel("x (px)")
                    ax.set_ylabel("y (px)")
                    ax.set_title(
                        f"{prot} | {base} (DAPI)\n"
                        f"Large = n_localizations ≥ Q{LARGE_CLUSTER_QUANTILE:.2f} threshold ({thr:.0f})"
                    )
                    ax.legend(loc="upper right", fontsize=8, frameon=True)
                    fig.savefig(out_DAPI, dpi=250)
                    plt.close(fig)
                except Exception:
                    # never hard-fail the pipeline due to DAPI overlay
                    pass


# =========================================================
# Global Rg colorbar export (vector)
# =========================================================
def export_rg_colorbar_svg(out_path, vmin, vmax, cmap_name="plasma", label="Rg (nm)"):
    """Export a standalone vertical colorbar as SVG (vector) for Illustrator.

    Uses the same colormap and normalization as the field Rg plots.
    """
    import matplotlib as mpl
    fig, ax = plt.subplots(figsize=(1.2, 4.0))
    norm = mpl.colors.Normalize(vmin=float(vmin), vmax=float(vmax))
    cmap = plt.colormaps[cmap_name]
    mpl.colorbar.ColorbarBase(ax, cmap=cmap, norm=norm, orientation="vertical")
    ax.set_ylabel(label)
    # Tight bounding box so it drops into Illustrator cleanly
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)

# =========================================================
# MAIN
# =========================================================
def main():
    os.makedirs(ALL_RESULTS_DIR, exist_ok=True)
    combined_dir = os.path.join(ALL_RESULTS_DIR, "combined")
    os.makedirs(combined_dir, exist_ok=True)

    all_nucleus_stats = []
    all_cluster_stats = []
    step2_rows_all = []

    nucleus_global_counter = {p: 0 for p in PROTEINS.keys()}

    # ------------------ Step1: per-protein median diameter (2*Rg) ------------------
    median_diameter_step1 = {}

    for protein, base_list in PROTEINS.items():
        print("\n====================================")
        print("Protein:", protein)
        print("====================================")

        protein_dir = os.path.join(MASTER_FOLDER, protein)
        diam_samples = []

        for base in base_list:
            print(f"\n[Step1] Protein {protein}, field {base}")
            ts_path = os.path.join(protein_dir, FILENAME_PATTERNS["ts"].format(base=base))
            mask_path = os.path.join(protein_dir, FILENAME_PATTERNS["mask"].format(base=base))
            DAPI_path = os.path.join(protein_dir, FILENAME_PATTERNS["DAPI"].format(base=base))

            if not os.path.isfile(ts_path):
                print("  TS CSV not found, skipping:", ts_path)
                continue
            if not os.path.isfile(mask_path):
                print("  Mask not found, skipping:", mask_path)
                continue

            df = pd.read_csv(ts_path)
            ensure_columns(df, REQUIRED_COLS)

            if os.path.isfile(DAPI_path):
                DAPI_img = load_DAPI_image(DAPI_path)
                DAPI_shape = DAPI_img.shape
            else:
                mask_img = np.array(Image.open(mask_path))
                if mask_img.ndim == 3:
                    mask_img = mask_img[..., 0]
                DAPI_shape = mask_img.shape

            labeled_mask, n_nuclei = load_and_label_mask(mask_path, DAPI_shape)
            print(f"  Nuclei in mask: {n_nuclei}")

            x_px, y_px = coords_nm_to_DAPI_px(df[COL_X_NM].to_numpy(float), df[COL_Y_NM].to_numpy(float), DAPI_shape)
            rr = np.clip(np.round(y_px).astype(int), 0, DAPI_shape[0]-1)
            cc = np.clip(np.round(x_px).astype(int), 0, DAPI_shape[1]-1)
            df["nucleus_label"] = labeled_mask[rr, cc]

            for nl in np.unique(df["nucleus_label"].to_numpy()):
                if nl <= 0:
                    continue
                df_nuc = df[df["nucleus_label"] == nl].copy()
                df_nuc, _ = basic_filter(df_nuc)
                if df_nuc.empty:
                    continue

                labels, cdf = run_hdbscan_and_metrics(df_nuc, HDBSCAN_MIN_CLUSTER_SIZE, HDBSCAN_MIN_SAMPLES)
                if cdf.empty:
                    continue
                diam = cdf["diameter_Rg_nm"].to_numpy(float)
                diam = diam[np.isfinite(diam)]
                if diam.size:
                    diam_samples.extend(diam.tolist())

        if len(diam_samples) == 0:
            print(f"WARNING: Step1 found no clusters for {protein}. Using fallback 50 nm.")
            median_diameter_step1[protein] = 50.0
        else:
            median_diameter_step1[protein] = float(np.median(np.asarray(diam_samples, dtype=float)))
            print(f"Protein {protein}: median cluster diameter (Step1) = {median_diameter_step1[protein]:.2f} nm")

    # ------------------ Step2 ------------------
    for protein, base_list in PROTEINS.items():
        print("\n====================================")
        print("Step2 for protein:", protein)
        print("====================================")

        protein_dir = os.path.join(MASTER_FOLDER, protein)
        protein_out = os.path.join(ALL_RESULTS_DIR, protein)
        os.makedirs(protein_out, exist_ok=True)

        link_radius_nm = min(LINK_RADIUS_FACTOR * median_diameter_step1[protein], MAX_LINK_RADIUS_NM)
        print(f"Linking radius: {link_radius_nm:.2f} nm | frame gap={FRAME_GAP} | removing tracks>=2")

        cluster_id_global_counter = 0
        protein_step2_rows = []

        for base in base_list:
            print(f"\n[Step2] Protein {protein}, field {base}")

            ts_path = os.path.join(protein_dir, FILENAME_PATTERNS["ts"].format(base=base))
            mask_path = os.path.join(protein_dir, FILENAME_PATTERNS["mask"].format(base=base))
            DAPI_path = os.path.join(protein_dir, FILENAME_PATTERNS["DAPI"].format(base=base))

            if not os.path.isfile(ts_path):
                print("  TS CSV not found, skipping:", ts_path)
                continue
            if not os.path.isfile(mask_path):
                print("  Mask not found, skipping:", mask_path)
                continue

            field_out = os.path.join(protein_out, base)
            os.makedirs(field_out, exist_ok=True)

            df = pd.read_csv(ts_path)
            ensure_columns(df, REQUIRED_COLS)

            DAPI_img = None
            if os.path.isfile(DAPI_path):
                DAPI_img = load_DAPI_image(DAPI_path)
                DAPI_shape = DAPI_img.shape
                print("  Loaded DAPI:", DAPI_path)
            else:
                mask_img = np.array(Image.open(mask_path))
                if mask_img.ndim == 3:
                    mask_img = mask_img[..., 0]
                DAPI_shape = mask_img.shape
                print("  No DAPI image; using mask shape.")

            labeled_mask, n_nuclei = load_and_label_mask(mask_path, DAPI_shape)
            print(f"  Nuclei in mask: {n_nuclei}")

            x_px, y_px = coords_nm_to_DAPI_px(df[COL_X_NM].to_numpy(float), df[COL_Y_NM].to_numpy(float), DAPI_shape)
            rr = np.clip(np.round(y_px).astype(int), 0, DAPI_shape[0]-1)
            cc = np.clip(np.round(x_px).astype(int), 0, DAPI_shape[1]-1)

            df["nucleus_label"] = labeled_mask[rr, cc]
            df["protein"] = protein
            df["field"] = base

            field_step2 = []
            field_clusters = []

            for nl in np.unique(df["nucleus_label"].to_numpy()):
                if nl <= 0:
                    continue

                df_nuc_raw = df[df["nucleus_label"] == nl].copy()
                if df_nuc_raw.empty:
                    continue

                N_raw_in_mask = int(len(df_nuc_raw))
                df_step1_basic, _ = basic_filter(df_nuc_raw)
                N_step1_basic = int(len(df_step1_basic))

                idx_remove = temporal_link_nucleus(df_nuc_raw, link_radius_nm, FRAME_GAP)
                df_nuc_clean = df_nuc_raw.drop(index=idx_remove)
                N_after_track = int(len(df_nuc_clean))

                df_step2_basic, _ = basic_filter(df_nuc_clean)
                N_step2_basic = int(len(df_step2_basic))

                nucleus_global_counter[protein] += 1
                nuc_global_idx = int(nucleus_global_counter[protein])

                if df_step2_basic.empty:
                    all_nucleus_stats.append({
                        "protein": protein, "field": base,
                        "nucleus_label": int(nl),
                        "nucleus_global_index": nuc_global_idx,
                        "N_raw_in_mask": N_raw_in_mask,
                        "N_step1_basic": N_step1_basic,
                        "N_after_track_removal": N_after_track,
                        "N_step2_basic": 0,
                        "N_in_clusters_step2": 0,
                        "N_free_step2": 0,
                        "N_clusters_step2": 0,
                        "Median_cluster_size": np.nan,
                        "Mean_cluster_size": np.nan,
                        "Max_cluster_size": np.nan,
                        "Frac_in_large_clusters": np.nan,
                        "Mean_cluster_NN_dist_nm": np.nan
                    })
                    continue

                labels2, cdf2 = run_hdbscan_and_metrics(df_step2_basic, HDBSCAN_MIN_CLUSTER_SIZE, HDBSCAN_MIN_SAMPLES)

                df_step2_basic = df_step2_basic.copy()
                df_step2_basic["cluster_id_step2"] = labels2

                N_in_clusters = int(np.sum(labels2 != -1))
                N_free = int(np.sum(labels2 == -1))
                u = np.unique(labels2)
                N_clusters = int(np.sum(u != -1))

                mean_nn = np.nan
                med_sz = mean_sz = max_sz = np.nan

                if not cdf2.empty:
                    # nearest neighbor centroid distance within nucleus
                    centroids = cdf2[["centroid_x_nm", "centroid_y_nm"]].to_numpy(float)
                    if centroids.shape[0] >= 2:
                        nn = []
                        for i in range(centroids.shape[0]):
                            dx = centroids[:, 0] - centroids[i, 0]
                            dy = centroids[:, 1] - centroids[i, 1]
                            d = np.sqrt(dx*dx + dy*dy)
                            d = d[d > 0]
                            if d.size:
                                nn.append(float(np.min(d)))
                        mean_nn = float(np.mean(nn)) if nn else np.nan

                    sizes = cdf2["n_localizations"].to_numpy(float)
                    sizes = sizes[np.isfinite(sizes)]
                    if sizes.size:
                        med_sz = float(np.median(sizes))
                        mean_sz = float(np.mean(sizes))
                        max_sz = float(np.max(sizes))

                    # assign global cluster IDs
                    local_to_global = {}
                    for _, rowc in cdf2.iterrows():
                        cid_local = int(rowc["cluster_id"])
                        cid_global = int(cluster_id_global_counter)
                        cluster_id_global_counter += 1
                        local_to_global[cid_local] = cid_global

                        out = {
                            "protein": protein, "field": base,
                            "nucleus_label": int(nl),
                            "nucleus_global_index": nuc_global_idx,
                            "cluster_id_local": cid_local,
                            "cluster_id_global": cid_global,
                        }
                        for k in rowc.index:
                            if k != "cluster_id":
                                out[k] = rowc[k]
                        field_clusters.append(out)
                        all_cluster_stats.append(out)

                    df_step2_basic["cluster_id_global"] = [
                        local_to_global.get(int(c), -1) if int(c) != -1 else -1
                        for c in labels2
                    ]
                else:
                    df_step2_basic["cluster_id_global"] = -1

                all_nucleus_stats.append({
                    "protein": protein, "field": base,
                    "nucleus_label": int(nl),
                    "nucleus_global_index": nuc_global_idx,
                    "N_raw_in_mask": N_raw_in_mask,
                    "N_step1_basic": N_step1_basic,
                    "N_after_track_removal": N_after_track,
                    "N_step2_basic": N_step2_basic,
                    "N_in_clusters_step2": N_in_clusters,
                    "N_free_step2": N_free,
                    "N_clusters_step2": N_clusters,
                    "Median_cluster_size": med_sz,
                    "Mean_cluster_size": mean_sz,
                    "Max_cluster_size": max_sz,
                    "Frac_in_large_clusters": np.nan,  # fill later
                    "Mean_cluster_NN_dist_nm": mean_nn
                })

                field_step2.append(df_step2_basic)
                protein_step2_rows.append(df_step2_basic)

            # field PNGs (existing outputs)
            if field_step2:
                df_field = pd.concat(field_step2, ignore_index=True)
                df_field_clusters = pd.DataFrame(field_clusters)
                make_field_pngs(df_field, df_field_clusters, DAPI_img, field_out, prefix=f"{base}")

        if protein_step2_rows:
            step2_rows_all.append(pd.concat(protein_step2_rows, ignore_index=True))

    # ------------------ Final tables ------------------
    nucleus_df = pd.DataFrame(all_nucleus_stats) if all_nucleus_stats else pd.DataFrame()
    cluster_df = pd.DataFrame(all_cluster_stats) if all_cluster_stats else pd.DataFrame()
    step2_df_all = pd.concat(step2_rows_all, ignore_index=True) if step2_rows_all else pd.DataFrame()

    # large cluster fraction per nucleus (existing output column; keep)
    if (not nucleus_df.empty) and (not cluster_df.empty) and (not step2_df_all.empty):
        cluster_df["n_localizations"] = pd.to_numeric(cluster_df["n_localizations"], errors="coerce")

        thr = {}
        for p, sub in cluster_df.groupby("protein"):
            v = sub["n_localizations"].to_numpy(float)
            v = v[np.isfinite(v)]
            thr[p] = float(np.quantile(v, LARGE_CLUSTER_QUANTILE)) if v.size else np.nan

        cid_to_size = dict(zip(cluster_df["cluster_id_global"], cluster_df["n_localizations"]))

        frac_large = []
        for _, r in nucleus_df.iterrows():
            p = r["protein"]
            t = thr.get(p, np.nan)
            denom = float(r.get("N_step2_basic", 0))
            if (not np.isfinite(t)) or denom <= 0:
                frac_large.append(np.nan)
                continue

            sub = step2_df_all[
                (step2_df_all["protein"] == p) &
                (step2_df_all["field"] == r["field"]) &
                (step2_df_all["nucleus_label"] == r["nucleus_label"])
            ]
            if sub.empty:
                frac_large.append(np.nan)
                continue

            clustered = sub["cluster_id_step2"].to_numpy(int) != -1
            cids = sub["cluster_id_global"].to_numpy()
            is_large = np.zeros_like(clustered, dtype=bool)
            for i, (cg, cl) in enumerate(zip(cids, clustered)):
                if not cl:
                    continue
                sz = cid_to_size.get(cg, np.nan)
                if np.isfinite(sz) and sz >= t:
                    is_large[i] = True
            frac_large.append(float(np.sum(is_large) / denom))

        nucleus_df["Frac_in_large_clusters"] = frac_large

    # ------------------ Save CSVs (existing outputs; keep) ------------------
    nucleus_csv = os.path.join(ALL_RESULTS_DIR, "nuclei_summary.csv")
    cluster_csv = os.path.join(ALL_RESULTS_DIR, "clusters_summary.csv")
    step2_csv   = os.path.join(ALL_RESULTS_DIR, "localizations_labeled.csv")

    if not nucleus_df.empty:
        nucleus_df.to_csv(nucleus_csv, index=False)
        print("\nSaved nucleus stats:", nucleus_csv)
    if not cluster_df.empty:
        cluster_df.to_csv(cluster_csv, index=False)
        print("Saved cluster stats:", cluster_csv)
    if not step2_df_all.empty:
        step2_df_all.to_csv(step2_csv, index=False)
        print("Saved Step2 localizations:", step2_csv)

    # =========================================================
    # NEW OUTPUTS (adds only): composition CSV + large/small/free overlays
    # =========================================================
    if (not step2_df_all.empty) and (not cluster_df.empty):
        thr_by_protein = compute_large_thresholds_by_protein(cluster_df)

        # 1) composition CSV
        try:
            comp_df = compute_nucleus_cluster_composition(step2_df_all, cluster_df, thr_by_protein)
            comp_csv = os.path.join(ALL_RESULTS_DIR, "nuclei_cluster_composition.csv")
            comp_df.to_csv(comp_csv, index=False)
            print("Saved nucleus cluster composition:", comp_csv)
        except Exception as e:
            print("WARNING: could not write nucleus cluster composition CSV:", str(e))

        # 2) per-field overlays
        try:
            save_large_small_free_overlays(step2_df_all, cluster_df, thr_by_protein)
            print("Saved large/small/free overlays into All_data_Results/<protein>/<field>/")
        except Exception as e:
            print("WARNING: could not generate large/small/free overlays:", str(e))

    # ------------------ Minimal plots (existing outputs; keep) ------------------
    for p in PROTEINS.keys():
        pdir = os.path.join(ALL_RESULTS_DIR, p)
        os.makedirs(pdir, exist_ok=True)

        if not nucleus_df.empty:
            sub = nucleus_df[nucleus_df["protein"] == p]
            if not sub.empty:
                plot_hist(p, sub["N_clusters_step2"], "Clusters per nucleus (step2)",
                          f"{p}: clusters per nucleus",
                          os.path.join(pdir, f"{p}_Plot_clusters_per_nucleus.png"))
                plot_hist(p, sub["Frac_in_large_clusters"],
                          f"Fraction in large clusters (q>={LARGE_CLUSTER_QUANTILE:.2f})",
                          f"{p}: mass in large clusters",
                          os.path.join(pdir, f"{p}_Plot_fraction_in_large_clusters.png"))

        if not cluster_df.empty:
            subc = cluster_df[cluster_df["protein"] == p]
            if not subc.empty:
                x, y = _ecdf(subc["n_localizations"].to_numpy(float))
                if x is not None:
                    fig, ax = plt.subplots(figsize=(6, 4))
                    ax.plot(x, y, linewidth=1.5, color=PROTEIN_COLORS.get(p, "#1f77b4"))
                    ax.set_xlabel("Cluster size (n_localizations)")
                    ax.set_ylabel("ECDF")
                    ax.set_title(f"{p}: cluster size ECDF")
                    save_fig(fig, os.path.join(pdir, f"{p}_Plot_cluster_size_ECDF.png"))

                xrg = subc["radius_gyration_nm"].to_numpy(float)
                ysz = subc["n_localizations"].to_numpy(float)
                m = np.isfinite(xrg) & np.isfinite(ysz)
                if np.sum(m):
                    fig, ax = plt.subplots(figsize=(6, 4))
                    ax.scatter(xrg[m], ysz[m], s=12, alpha=0.6, c=PROTEIN_COLORS.get(p, "#1f77b4"))
                    ax.set_xlabel("Rg (nm)")
                    ax.set_ylabel("n_localizations")
                    ax.set_title(f"{p}: compaction (size vs Rg)")
                    save_fig(fig, os.path.join(pdir, f"{p}_Plot_cluster_size_vs_Rg.png"))

    # Combined plots (existing outputs; keep)
    if not nucleus_df.empty:
        plot_ecdf_multigroup(nucleus_df, "protein", "N_clusters_step2",
                             os.path.join(combined_dir, "combined_clusters_per_nucleus_ECDF.png"),
                             "Clusters per nucleus (step2)", "All proteins: clusters per nucleus ECDF")
        plot_ecdf_multigroup(nucleus_df, "protein", "Frac_in_large_clusters",
                             os.path.join(combined_dir, "combined_fraction_in_large_clusters_ECDF.png"),
                             f"Fraction in large clusters (q>={LARGE_CLUSTER_QUANTILE:.2f})",
                             "All proteins: mass in large clusters ECDF")

    if not cluster_df.empty:
        plot_ecdf_multigroup(cluster_df, "protein", "n_localizations",
                             os.path.join(combined_dir, "combined_cluster_size_ECDF.png"),
                             "Cluster size (n_localizations)", "All proteins: cluster size ECDF")
        plot_scatter_multigroup(cluster_df, "protein", "radius_gyration_nm", "n_localizations",
                                os.path.join(combined_dir, "combined_cluster_size_vs_Rg.png"),
                                "Rg (nm)", "n_localizations", "All proteins: compaction scatter")

    # =========================================================
    # Global Rg colorbar (vector) for Illustrator
    # Per-user request:
    #  - Do NOT draw a colorbar on per-field PNGs.
    #  - Export one standalone SVG colorbar with a fixed global scale.
    # =========================================================
    if EXPORT_GLOBAL_RG_COLORBAR:
        vmin = float(RG_GLOBAL_VMIN)
        vmax = float(RG_GLOBAL_VMAX)
        if vmax <= vmin:
            raise ValueError(f"RG_GLOBAL_VMAX ({vmax}) must be > RG_GLOBAL_VMIN ({vmin}).")

        def _fmt_num_for_fname(x: float) -> str:
            s = f"{x:g}"
            s = s.replace("-", "m").replace(".", "p")
            return s

        if GLOBAL_RG_COLORBAR_SVG is None:
            svg_name = f"Rg_colorbar_global_{_fmt_num_for_fname(vmin)}-{_fmt_num_for_fname(vmax)}nm.svg"
        else:
            svg_name = str(GLOBAL_RG_COLORBAR_SVG)

        svg_path = os.path.join(ALL_RESULTS_DIR, svg_name)
        export_rg_colorbar_svg(svg_path, vmin, vmax, cmap_name="plasma", label="Rg (nm)")
        print("Saved global Rg colorbar:", svg_path)

    print("\nAll done.")
    print("Results in:", ALL_RESULTS_DIR)


if __name__ == "__main__":
    main()
