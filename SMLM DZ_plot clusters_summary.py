# -*- coding: utf-8 -*-
"""
SMLM Rg multi-panel figure generator (from cluster summary CSV)

This script reads the per-cluster summary table produced by the SMLM DZ_HDBSCAN.py' pipeline
(e.g., `All_data_Results/clusters_summary.csv`) and exports an A4 multi-panel figure
(PDF + SVG) comparing cluster radius of gyration (Rg) across protein/condition groups.

Panels include:
- Density-jitter scatter with medians + Mann–Whitney U (MWU) significance
- Hybrid-binned Rg panel with per-bin MWU
- Delta mass-fraction curves vs Rg (mass weighted by n_localizations)
- ECDF (full + cropped) with KS / AD / Wasserstein stats inset (if SciPy available)
- Quantile shift plot (distribution shift vs percentile)

Date: 2026-01-28

Author: Om Mattagajasingh (om.mattagajasingh@umontreal.ca)

"""


import os
import numpy as np
import pandas as pd

import matplotlib as mpl
mpl.rcParams["svg.fonttype"] = "none"
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["path.simplify"] = True
mpl.rcParams["path.simplify_threshold"] = 0.8

# Global typography (Illustrator-friendly)
mpl.rcParams["font.family"] = "Arial"
mpl.rcParams["font.size"] = 12
mpl.rcParams["axes.titlesize"] = 12
mpl.rcParams["axes.labelsize"] = 12
mpl.rcParams["xtick.labelsize"] = 12
mpl.rcParams["ytick.labelsize"] = 12
mpl.rcParams["legend.fontsize"] = 11


import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

try:
    from scipy import stats
    _HAVE_SCIPY = True

    # Optional: silence very common AD warning (doesn't affect outputs)
    import warnings
    warnings.filterwarnings(
        "ignore",
        message="p-value floored: true value smaller than 0.001.*",
        category=UserWarning
    )

except Exception:
    _HAVE_SCIPY = False


# ========================= USER CONFIG =========================

MASTER_FOLDER = r"C:\Users\ommma\zenklusenlab Dropbox\Om mattagajasingh\01 Imaging\01 JF635b Imaging\01 All Data"
ALL_RESULTS_DIR = os.path.join(MASTER_FOLDER, "All_data_Results")
CLUSTER_CSV = os.path.join(ALL_RESULTS_DIR, "clusters_summary.csv")  # from clustering pipeline

# NOTE:
#   If you renamed outputs in the clustering pipeline, update this filename accordingly.
#   Expected columns in the CSV: protein, radius_gyration_nm, n_localizations
#   (If your pipeline outputs different column names, map them in load_cluster_table().)


OUTPUT_DIR = ALL_RESULTS_DIR
OUT_BASENAME = "SMLM_rg_multiplot"

PROTEINS = [
    "H3",
    "2025-12-22 C",
    "2025-12-22 C-DRB100",
]

PRIMARY_PROTEIN = "2025-12-22 C"

DISPLAY_NAMES = {
    "H3": "H3",
    "2025-12-22 C": "C",
    "2025-12-22 C-DRB100": "(C-DRB)",
}

MIN_RG_NM = 0.0
MIN_NLOCAL = 1

DELTA_BIN_WIDTH_NM = 1.0
DELTA_XMAX_NM = 100.0
DELTA_SMOOTH_WINDOW = 7

HYBRID_EDGES_NM = [0.0, 20, 50.0, np.inf]

ADJACENT_ONLY = True
MIN_PER_GROUP_FOR_BIN_TEST = 5

PROTEIN_COLORS = {
    PROTEINS[0]: "#333333",
    PROTEINS[1]: "#777777",
    PROTEINS[2]: "#BBBBBB",
}

DELTA_CURVE_COLORS = {
    "C-H3": "#111111",
    "C-DRB": "#555555",
}

POINT_SIZE = 10
POINT_ALPHA = 0.55

# RESTORED: vertical jitter for Plot 2b (bin-index rows)
JITTER_Y_ROW = 0.12

# Density-jitter controls
DENSITY_BIN_NM = 0.75
DENSITY_SMOOTH_BINS = 5
DENSITY_MAX_SPREAD = 0.42

# Plot 2b "true" density-jitter within each Rg bin (uses actual Rg values inside each bin)
DENSITY2B_BIN_NM = 0.75       # bin size (nm) for density estimate within each hybrid Rg bin
DENSITY2B_SMOOTH_BINS = 5     # smoothing window across density bins
SIG_LINE_PAD = 0.22          # edge-to-edge significance line padding from category centers
SHOW_BIN_MEDIAN_TEXT = True  # show per-protein median Rg in each bin as text
PLOT2B_TRUE_Y_SCALE = True   # Plot2b y-axis in nm (True) vs bin index rows (False)
PLOT2B_YMAX_NM = 160.0        # display cap for open-ended top bin (>= last edge); keeps panel square
PLOT2B_YMIN_NM = 0.0         # y-axis min for Plot2b
PLOT2B_BIN_LINES = True      # draw horizontal lines at bin edges
MASS_TEXT_ON_POINTS = False  # remove mass% annotation from Plot 2b

MEDIAN_TEXT_FMT = "{v:.1f}"  # median text label (value only)
MASS_TEXT_COLOR = "white"
MASS_TEXT_BOX_ALPHA = 0.55

ECDF_CROP_XMIN = 20
ECDF_CROP_XMAX = 70

QUANTILES = np.arange(0.05, 0.96, 0.05)

FIGSIZE = (8.27, 11.69)  # A4 portrait in inches  # A4 landscape in inches
RASTER_DPI = 300
SAVE_TIGHT = True

# ===============================================================


def _ensure_outdir(p):
    os.makedirs(p, exist_ok=True)
    return p


def _fmt_p(p):
    if p is None or (isinstance(p, float) and (np.isnan(p) or np.isinf(p))):
        return "p=NA"
    if p < 1e-4:
        return "p<1e-4"
    if p < 1e-3:
        return f"p={p:.1e}"
    return f"p={p:.3f}"


def _p_to_stars(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "n/a"
    if p < 1e-4:
        return "****"
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 5e-2:
        return "*"
    return "ns"


def _mwu_two_sided(a, b):
    if not _HAVE_SCIPY:
        return (np.nan, np.nan)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return (np.nan, np.nan)
    try:
        res = stats.mannwhitneyu(a, b, alternative="two-sided", method="asymptotic")
    except TypeError:
        res = stats.mannwhitneyu(a, b, alternative="two-sided")
    return float(res.statistic), float(res.pvalue)


def _welch_t_two_sided(a, b):
    """Welch's t-test (unequal variance), two-sided."""
    if not _HAVE_SCIPY:
        return (np.nan, np.nan)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return (np.nan, np.nan)
    res = stats.ttest_ind(a, b, equal_var=False, nan_policy="omit")
    # statistic can be np.nan if all values identical; keep consistent handling
    return float(res.statistic) if np.isfinite(res.statistic) else np.nan, float(res.pvalue) if np.isfinite(res.pvalue) else np.nan


def _ecdf(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.array([]), np.array([])
    xs = np.sort(x)
    ys = np.arange(1, xs.size + 1) / xs.size
    return xs, ys


def _quantile_shift(primary, other, qgrid):
    p = np.asarray(primary, dtype=float)
    o = np.asarray(other, dtype=float)
    p = p[np.isfinite(p)]
    o = o[np.isfinite(o)]
    if p.size == 0 or o.size == 0:
        return np.full_like(qgrid, np.nan, dtype=float)
    return np.quantile(o, qgrid) - np.quantile(p, qgrid)


def _add_sig_line(ax, x1, x2, y, text, lw=1.1, text_pad=0.06, fontsize=8):
    ax.plot([x1, x2], [y, y], lw=lw, color="black", clip_on=False)
    ax.text((x1 + x2) / 2, y + text_pad, text, ha="center", va="bottom", fontsize=fontsize)


def load_cluster_table():
    if not os.path.exists(CLUSTER_CSV):
        raise FileNotFoundError(f"Missing cluster CSV: {CLUSTER_CSV}")

    df = pd.read_csv(CLUSTER_CSV)
    required = {"protein", "radius_gyration_nm", "n_localizations"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Cluster CSV missing columns: {sorted(missing)}")

    df = df[df["protein"].isin(PROTEINS)].copy()
    df["radius_gyration_nm"] = df["radius_gyration_nm"].astype(float)
    df["n_localizations"] = df["n_localizations"].astype(float)

    df = df[df["radius_gyration_nm"] >= float(MIN_RG_NM)].copy()
    df = df[df["n_localizations"] >= float(MIN_NLOCAL)].copy()
    return df


def stats_inset_text(rg_by, proteins, pairs):
    if not _HAVE_SCIPY:
        return "SciPy not available\n(no KS/AD/W)"

    lines = ["Pairwise tests (full ECDF):"]
    for (i, j) in pairs:
        A = np.asarray(rg_by[proteins[i]], dtype=float)
        B = np.asarray(rg_by[proteins[j]], dtype=float)
        A = A[np.isfinite(A)]
        B = B[np.isfinite(B)]
        if len(A) < 2 or len(B) < 2:
            lines.append(f"{proteins[i]} vs {proteins[j]}: n too small")
            continue

        ks = stats.ks_2samp(A, B, alternative="two-sided", mode="asymp")
        ad = stats.anderson_ksamp([A, B])
        ad_p_approx = float(ad.significance_level) / 100.0
        w = stats.wasserstein_distance(A, B)

        lines.append(f"{DISPLAY_NAMES.get(proteins[i], proteins[i])} vs {DISPLAY_NAMES.get(proteins[j], proteins[j])}")
        lines.append(f"  KS D={ks.statistic:.3f} ({_fmt_p(ks.pvalue)})")
        lines.append(f"  AD A2={ad.statistic:.2f} ({_fmt_p(ad_p_approx)} approx)")
        lines.append(f"  W={w:.2f} nm")

    return "\n".join(lines)


def labels_hybrid(edges):
    edges = list(edges)
    labels = []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        if np.isinf(hi):
            labels.append(f">={lo:g}")
        else:
            labels.append(f"{lo:g}-{hi:g}")
    return labels


def _smooth_counts(counts, w):
    w = int(w)
    if w <= 1:
        return counts.astype(float)
    if w % 2 == 0:
        w += 1
    ker = np.ones(w, dtype=float) / w
    return np.convolve(counts.astype(float), ker, mode="same")


def density_jitter_x(y, x_center, rng, *,
                     y_min=None, y_max=None,
                     bin_nm=1.0,
                     smooth_bins=5,
                     max_spread=0.42):
    y = np.asarray(y, dtype=float)
    finite = np.isfinite(y)
    y0 = y[finite]
    x = np.full_like(y, x_center, dtype=float)
    if y0.size == 0:
        return x

    if y_min is None:
        y_min = float(np.nanmin(y0))
    if y_max is None:
        y_max = float(np.nanmax(y0))
    if not np.isfinite(y_min) or not np.isfinite(y_max) or y_max <= y_min:
        return x

    bw = float(bin_nm)
    edges = np.arange(y_min, y_max + bw, bw)
    if edges.size < 3:
        edges = np.array([y_min, y_max, y_max + bw], dtype=float)

    idx = np.searchsorted(edges, y0, side="right") - 1
    idx = np.clip(idx, 0, edges.size - 2)

    counts = np.bincount(idx, minlength=edges.size - 1)
    counts_s = _smooth_counts(counts, smooth_bins)

    m = float(np.max(counts_s)) if counts_s.size else 0.0
    if m <= 0:
        widths = np.zeros_like(counts_s, dtype=float)
    else:
        widths = (counts_s / m) * float(max_spread)

    w_per_point = widths[idx]
    xj = x_center + rng.uniform(-w_per_point, +w_per_point, size=y0.size)

    x[finite] = xj
    return x


def compute_bin_mass_fractions(df, edges):
    edges = np.asarray(edges, dtype=float)
    tmp = df[["protein", "radius_gyration_nm", "n_localizations"]].copy()
    tmp["bin_idx"] = np.searchsorted(edges, tmp["radius_gyration_nm"].values, side="right") - 1
    valid = (tmp["bin_idx"] >= 0) & (tmp["bin_idx"] < len(edges) - 1)
    tmp = tmp.loc[valid].copy()

    g = (
        tmp.groupby(["protein", "bin_idx"], observed=True)["n_localizations"]
        .sum()
        .reset_index()
        .rename(columns={"n_localizations": "mass_sum"})
    )
    totals = (
        g.groupby("protein", observed=True)["mass_sum"]
        .sum()
        .reset_index()
        .rename(columns={"mass_sum": "mass_total"})
    )
    out = g.merge(totals, on="protein", how="left")
    out["mass_frac"] = out["mass_sum"] / out["mass_total"].replace(0, np.nan)
    return out[["protein", "bin_idx", "mass_sum", "mass_frac"]]


def delta_mass_curves(df, proteins, edges, smooth_window=1):
    mass = compute_bin_mass_fractions(df, edges)
    n_bins = len(edges) - 1

    frac = np.zeros((len(proteins), n_bins), dtype=float)
    prot_to_row = {p: i for i, p in enumerate(proteins)}
    for _, r in mass.iterrows():
        i = prot_to_row[r["protein"]]
        b = int(r["bin_idx"])
        f = float(r["mass_frac"]) if np.isfinite(r["mass_frac"]) else 0.0
        frac[i, b] = f

    w = int(smooth_window)
    if w > 1:
        if w % 2 == 0:
            w += 1
        kernel = np.ones(w, dtype=float) / w
        frac_s = np.zeros_like(frac)
        for i in range(frac.shape[0]):
            frac_s[i, :] = np.convolve(frac[i, :], kernel, mode="same")
        frac = frac_s

    return frac


def _density_widths_within_bin(values, lo, hi, *, bin_nm, smooth_bins, max_spread):
    """
    For a set of Rg values inside ONE hybrid bin, compute an x half-width per point
    proportional to local 1D density along Rg (KDE-like, but via histogram + smoothing).

    Returns widths array (same length as values), in data-x units (category units).
    """
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.array([], dtype=float)

    lo = float(lo)
    if np.isinf(hi):
        hi_eff = float(np.nanmax(v)) + float(bin_nm)
    else:
        hi_eff = float(hi)

    if not np.isfinite(hi_eff) or hi_eff <= lo:
        return np.full(v.shape, float(max_spread) * 0.15, dtype=float)

    bw = float(bin_nm)
    edges = np.arange(lo, hi_eff + bw, bw)
    if edges.size < 3:
        edges = np.array([lo, hi_eff, hi_eff + bw], dtype=float)

    idx = np.searchsorted(edges, v, side="right") - 1
    idx = np.clip(idx, 0, edges.size - 2)

    counts = np.bincount(idx, minlength=edges.size - 1)
    counts_s = _smooth_counts(counts, smooth_bins)

    m = float(np.max(counts_s)) if counts_s.size else 0.0
    if m <= 0:
        widths = np.full_like(v, float(max_spread) * 0.15, dtype=float)
    else:
        w_bins = (counts_s / m) * float(max_spread)
        widths = w_bins[idx]

    # Avoid exactly-zero widths (prevents vertical "strings" when bin very sparse)
    widths = np.maximum(widths, float(max_spread) * 0.06)
    return widths


def binned_strip_panel_density(ax, rg_by, edges, ylabels, title, proteins, colors,
                               rng, xs, pairs, min_per_group, df_for_mass):
    """
    Plot 2b (updated per your request):

    If PLOT2B_TRUE_Y_SCALE:
      - y is TRUE Rg (nm), continuous scale
      - hybrid bins are shown as horizontal boundary lines at edges
      - x jitter is "true density-jitter" computed from the Rg density within each bin
      - mass% is OVERLAID on the dot cloud (centered in the bin band), black text with white outline
      - significance labels are ON the connecting line (centered), edge-to-edge
      - per-bin medians are drawn as short horizontal segments at the median Rg

    """
    ax.set_box_aspect(1)
    edges = np.asarray(edges, dtype=float)
    n_bins = len(edges) - 1
    mass = compute_bin_mass_fractions(df_for_mass, edges)

    if PLOT2B_TRUE_Y_SCALE:
        y_min = float(PLOT2B_YMIN_NM)
        y_max = float(PLOT2B_YMAX_NM)

        # Scatter points
        for i, p in enumerate(proteins):
            vals = np.asarray(rg_by[p], dtype=float)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue

            bidx = np.searchsorted(edges, vals, side="right") - 1
            valid = (bidx >= 0) & (bidx < n_bins)
            vals = vals[valid]
            bidx = bidx[valid].astype(int)

            for b in range(n_bins):
                mask = (bidx == b)
                if not np.any(mask):
                    continue

                v_bin = vals[mask]
                lo, hi = edges[b], edges[b + 1]

                # Display cap (keeps square aspect stable)
                y_plot = v_bin[(v_bin >= y_min) & (v_bin <= y_max) & np.isfinite(v_bin)]
                if y_plot.size == 0:
                    continue

                widths = _density_widths_within_bin(
                    y_plot, lo, hi,
                    bin_nm=DENSITY2B_BIN_NM,
                    smooth_bins=DENSITY2B_SMOOTH_BINS,
                    max_spread=DENSITY_MAX_SPREAD
                )
                xj = xs[i] + rng.uniform(-widths, +widths, size=y_plot.size)

                ax.scatter(
                    xj, y_plot,
                    s=max(4, int(POINT_SIZE * 0.75)),
                    alpha=min(0.45, POINT_ALPHA * 0.75),
                    color=colors.get(p, "black"),
                    edgecolors="none",
                    rasterized=True
                )

                # Median as short segment
                if SHOW_BIN_MEDIAN_TEXT:
                    med = float(np.nanmedian(y_plot)) if y_plot.size else np.nan
                    if np.isfinite(med):
                        ax.plot([xs[i] - 0.14, xs[i] + 0.14], [med, med],
                                lw=2.0, color="black", zorder=6)

                        ax.text(xs[i], med + 1.5, MEDIAN_TEXT_FMT.format(v=med),
                                ha="center", va="bottom", fontsize=7.5, zorder=7)
        # Bin boundary lines
        if PLOT2B_BIN_LINES:
            for e in edges:
                if np.isfinite(e) and (y_min <= e <= y_max):
                    ax.axhline(e, lw=1.0, color="black", alpha=0.35)

        # Axis formatting
        ax.set_xlim(-0.6, len(proteins) - 0.4)
        ax.set_xticks(xs)
        ax.set_xticklabels([DISPLAY_NAMES.get(p, p) for p in proteins], fontsize=9)
        ax.set_ylim(y_min, y_max)
        # ax.set_title(title)  # titles removed per request
        ax.set_xlabel("Protein")
        ax.set_ylabel("Cluster Rg (nm)")

        # Bin labels on right (optional)
        for b in range(n_bins):
            lo, hi = edges[b], edges[b + 1]
            if np.isinf(hi):
                y_mid = min(max(lo + 5.0, y_min), y_max - 2.0)
                lab = f">={lo:g}"
            else:
                y_mid = (lo + hi) / 2.0
                lab = f"{lo:g}-{hi:g}"
            if y_min <= y_mid <= y_max:
                ax.text(len(proteins) - 0.25, y_mid, lab, ha="left", va="center", fontsize=8)

        # Mass% overlaid inside bin band (center)
        if MASS_TEXT_ON_POINTS:
            for b in range(n_bins):
                lo, hi = edges[b], edges[b + 1]
                if np.isinf(hi):
                    y_center = min(max(lo + 5.0, y_min + 2.0), y_max - 2.0)
                else:
                    y_center = (lo + hi) / 2.0
                for i, p in enumerate(proteins):
                    row = mass[(mass["protein"] == p) & (mass["bin_idx"] == b)]
                    frac = float(row["mass_frac"].iloc[0]) if len(row) else 0.0
                    t = ax.text(xs[i], y_center, f"{100*frac:.1f}%",
                                ha="center", va="center",
                                fontsize=8, color="black", zorder=7)
                    t.set_path_effects([pe.withStroke(linewidth=2.2, foreground="white")])

        # Significance on connector line (edge-to-edge)
        for b in range(n_bins):
            lo, hi = edges[b], edges[b + 1]
            # Put sig line above bin center so it doesn't sit on top of mass% label
            if np.isinf(hi):
                y_sig = min(max(lo + 9.0, y_min + 4.0), y_max - 4.0)
            else:
                y_sig = min((lo + hi) / 2.0 + 0.35 * (hi - lo), y_max - 2.0)

            for (i, j) in pairs:
                a = np.asarray(rg_by[proteins[i]], dtype=float)
                c = np.asarray(rg_by[proteins[j]], dtype=float)

                if np.isinf(hi):
                    a_bin = a[(a >= lo) & np.isfinite(a)]
                    c_bin = c[(c >= lo) & np.isfinite(c)]
                else:
                    a_bin = a[(a >= lo) & (a < hi) & np.isfinite(a)]
                    c_bin = c[(c >= lo) & (c < hi) & np.isfinite(c)]

                if (len(a_bin) >= min_per_group) and (len(c_bin) >= min_per_group):
                    _, pval = _mwu_two_sided(a_bin, c_bin)
                    label = f"{_p_to_stars(pval)}"
                else:
                    label = f"n<{min_per_group}"

                x1 = xs[i] + SIG_LINE_PAD
                x2 = xs[j] - SIG_LINE_PAD
                ax.plot([x1, x2], [y_sig, y_sig], lw=1.1, color="black", clip_on=False, zorder=7)
                ax.text((x1 + x2) / 2.0, y_sig, label, ha="center", va="center", fontsize=8, zorder=8)
        return

    raise RuntimeError("PLOT2B_TRUE_Y_SCALE is False; enable it or restore legacy Plot2b.")


def make_multiplot(df):
    rng = np.random.default_rng(123)
    rg_by = {p: df.loc[df["protein"] == p, "radius_gyration_nm"].to_numpy() for p in PROTEINS}
    xs = np.arange(len(PROTEINS), dtype=float)
    pairs = [(0, 1), (1, 2)] if ADJACENT_ONLY else [(0, 1), (0, 2), (1, 2)]

    fig = plt.figure(figsize=FIGSIZE, constrained_layout=False)
# Layout (A4): Row1: Plot1 | Plot2b ; Row2: Plot2a | Plot3 | Plot4 | Plot5
    gs = fig.add_gridspec(nrows=2, ncols=3, wspace=0.65, hspace=0.65)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_box_aspect(1)

    y_min = float(np.nanmin(df["radius_gyration_nm"].values)) if df.shape[0] else 0.0
    y_max = float(np.nanmax(df["radius_gyration_nm"].values)) if df.shape[0] else 1.0

    all_vals = []
    for i, p in enumerate(PROTEINS):
        y = np.asarray(rg_by[p], dtype=float)
        all_vals.append(y[np.isfinite(y)])

        xj = density_jitter_x(
            y=y,
            x_center=xs[i],
            rng=rng,
            y_min=y_min, y_max=y_max,
            bin_nm=DENSITY_BIN_NM,
            smooth_bins=DENSITY_SMOOTH_BINS,
            max_spread=DENSITY_MAX_SPREAD
        )

        ax1.scatter(xj, y, s=POINT_SIZE, alpha=POINT_ALPHA,
                    color=PROTEIN_COLORS.get(p, "black"),
                    edgecolors="none", rasterized=True)

        if np.isfinite(y).any():
            med = np.nanmedian(y)
            ax1.plot([xs[i] - 0.22, xs[i] + 0.22], [med, med], lw=2, color="black")

            ax1.text(xs[i], med + 1.8, MEDIAN_TEXT_FMT.format(v=med),
                     ha="center", va="bottom", fontsize=8)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([DISPLAY_NAMES.get(p, p) for p in PROTEINS], fontsize=9)
    ax1.set_ylabel("Cluster Rg (nm)")

    concat = np.concatenate([a for a in all_vals if a.size > 0], axis=0) if any(a.size > 0 for a in all_vals) else np.array([1.0])
    ymax = float(np.nanmax(concat)) if concat.size else 1.0
    y0 = ymax * 1.06 if ymax > 0 else 1.0
    step = ymax * 0.08 if ymax > 0 else 1.0
    for k, (i, j) in enumerate(pairs):
        _, pval = _mwu_two_sided(rg_by[PROTEINS[i]], rg_by[PROTEINS[j]])
        label = f"{_p_to_stars(pval)}"
        _add_sig_line(ax1, xs[i], xs[j], y0 + k * step, label, lw=1.1, text_pad=step * 0.08, fontsize=9)
    ax1.set_ylim(bottom=0, top=(y0 + (len(pairs) + 1) * step))

    ax2b = fig.add_subplot(gs[0, 1])

    # -----------------------
    # Plot 3 (row2 col2)
    # -----------------------
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.set_box_aspect(1)
    for p in PROTEINS:
        x_ecdf, y_ecdf = _ecdf(rg_by[p])
        ax3.plot(x_ecdf, y_ecdf, lw=2, color=PROTEIN_COLORS.get(p, "black"), label=DISPLAY_NAMES.get(p, p))
    ax3.set_xlabel("Cluster Rg (nm)")
    ax3.set_ylabel("ECDF")
    ax3.legend(frameon=False, loc="lower right", fontsize=8)
    ax3.text(
        0.02, 0.98, stats_inset_text(rg_by, PROTEINS, pairs),
        transform=ax3.transAxes, ha="left", va="top",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="black", linewidth=0.8)
    )

    ax2a = fig.add_subplot(gs[0, 2])
    ax2a.set_box_aspect(1)

    rg_max = float(np.nanmax(df["radius_gyration_nm"].values)) if df.shape[0] else 0.0
    xmax = rg_max if (DELTA_XMAX_NM is None) else float(DELTA_XMAX_NM)
    bw = float(DELTA_BIN_WIDTH_NM)
    edges = np.arange(0.0, xmax + bw, bw)
    if edges.size < 3:
        edges = np.array([0.0, xmax, xmax + bw], dtype=float)
    x_centers = (edges[:-1] + edges[1:]) / 2.0

    frac = delta_mass_curves(df, PROTEINS, edges, smooth_window=DELTA_SMOOTH_WINDOW)
    d01 = frac[1, :] - frac[0, :]
    d12 = frac[1, :] - frac[2, :]
    ax2a.axhline(0, lw=1, color="black", alpha=0.7)
    ax2a.plot(x_centers, d01, lw=2, color=DELTA_CURVE_COLORS["C-H3"], label="C − H3")
    ax2a.plot(x_centers, d12, lw=2, color=DELTA_CURVE_COLORS["C-DRB"], label="C − C-DRB")
    ax2a.fill_between(x_centers, 0, d01, color=DELTA_CURVE_COLORS["C-H3"], alpha=0.15)
    ax2a.fill_between(x_centers, 0, d12, color=DELTA_CURVE_COLORS["C-DRB"], alpha=0.15)
    ax2a.set_xlim(left=0, right=xmax)
    ax2a.set_xlabel("Cluster Rg (nm)")
    ax2a.set_ylabel("Δ within-protein mass fraction\n(sum n_localizations / protein total)")
    # title removed per request
    ax2a.legend(frameon=False, loc="upper right", fontsize=8)

    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_box_aspect(1)
    for p in PROTEINS:
        x_ecdf, y_ecdf = _ecdf(rg_by[p])
        ax4.plot(x_ecdf, y_ecdf, lw=2, color=PROTEIN_COLORS.get(p, "black"), label=DISPLAY_NAMES.get(p, p))
    ax4.set_xlim(ECDF_CROP_XMIN, ECDF_CROP_XMAX)
    ax4.set_xlabel("Cluster Rg (nm)")
    ax4.set_ylabel("ECDF")

    # Plot 2b axis created above (row1 col2-3)
    edges_h = np.asarray(HYBRID_EDGES_NM, dtype=float)
    labels_h = labels_hybrid(edges_h)

    binned_strip_panel_density(
        ax=ax2b,
        rg_by=rg_by,
        edges=edges_h,
        ylabels=labels_h,
        title="Plot 2b: Hybrid nm bins + MWU per bin; % = within-protein mass fraction",
        proteins=PROTEINS,
        colors=PROTEIN_COLORS,
        rng=rng,
        xs=xs,
        pairs=pairs,
        min_per_group=MIN_PER_GROUP_FOR_BIN_TEST,
        df_for_mass=df
    )

    ax5 = fig.add_subplot(gs[1, 2])
    ax5.set_box_aspect(1)
    qgrid = np.asarray(QUANTILES, dtype=float)
    base = rg_by[PRIMARY_PROTEIN]
    for p in PROTEINS:
        if p == PRIMARY_PROTEIN:
            continue
        shift = _quantile_shift(base, rg_by[p], qgrid)
        ax5.plot(qgrid, shift, lw=2, color=PROTEIN_COLORS.get(p, "black"),
                 label=f"{DISPLAY_NAMES.get(p,p)} - {DISPLAY_NAMES.get(PRIMARY_PROTEIN,PRIMARY_PROTEIN)}")
    ax5.axhline(0, lw=1, color="black", alpha=0.7)
    ax5.set_xlabel("Rg size rank (percentile)")
    ax5.set_ylabel("Rg shift (nm)")
    ax5.legend(frameon=False, loc="best", fontsize=8)

    fig.tight_layout()
    return fig


def main():
    _ensure_outdir(OUTPUT_DIR)
    df = load_cluster_table()
    if df.empty:
        raise RuntimeError(
            "No rows after filtering. Check PROTEINS and filters.\n"
            "Tip: print(pd.read_csv(CLUSTER_CSV)['protein'].unique()) to copy exact labels."
        )

    fig = make_multiplot(df)

    out_pdf = os.path.join(OUTPUT_DIR, f"{OUT_BASENAME}.pdf")
    out_svg = os.path.join(OUTPUT_DIR, f"{OUT_BASENAME}.svg")

    save_kwargs = {}
    if SAVE_TIGHT:
        save_kwargs["bbox_inches"] = "tight"

    fig.savefig(out_pdf, dpi=RASTER_DPI, **save_kwargs)
    fig.savefig(out_svg, dpi=RASTER_DPI, format="svg", **save_kwargs)
    plt.close(fig)

    print("Saved:", out_pdf)
    print("Saved:", out_svg)


if __name__ == "__main__":
    main()
