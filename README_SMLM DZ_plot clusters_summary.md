# SMLM Rg multi-panel plotting script

This script generates an A4 multi-panel figure (PDF + SVG) from the **per-cluster summary CSV**
created by the SMLM clustering pipeline.

It was designed to compare **cluster radius of gyration (Rg, nm)** across multiple protein/condition groups
and to reproduce the figure panels used in internal drafts.

---

## 1) Requirements

- Python 3.9+ recommended

Install dependencies:

```bash
pip install numpy pandas matplotlib scipy
```

Optional:
- If `scipy` is missing, the script still runs, but it will skip KS/AD/Wasserstein inset statistics.

---

## 2) Expected input

By default the script loads:

```
MASTER_FOLDER/All_data_Results/clusters_summary.csv
```

Set these in the **USER CONFIG** section:

- `MASTER_FOLDER`
- `CLUSTER_CSV` (if your filename differs)
- `PROTEINS` (the groups to plot)

### Required columns in the CSV

The file must contain:

- `protein` (group label)
- `radius_gyration_nm` (Rg in nm)
- `n_localizations` (cluster size, used for mass-weighted curves)

If your pipeline outputs different names, map them inside `load_cluster_table()`.

---

## 3) Outputs

Saved into:

```
MASTER_FOLDER/All_data_Results/
```

- `SMLM_rg_multiplot.pdf`
- `SMLM_rg_multiplot.svg`

SVG export is Illustrator-friendly:
- text remains text (`mpl.rcParams["svg.fonttype"] = "none"`)
- font defaults to Arial 12

---

## 4) What the figure shows (panels)

- **Plot 1:** density-jitter scatter of all clusters per group + median labels + MWU stars  
- **Plot 2b:** hybrid Rg bins (e.g., 0–20, 20–50, ≥50 nm) with MWU per bin  
- **Plot 2a:** Δ mass-fraction curves vs Rg (mass = Σ n_localizations in bin / protein total)  
- **Plot 3:** ECDF full range + KS/AD/Wasserstein inset (if SciPy available)  
- **Plot 4:** ECDF cropped range  
- **Plot 5:** quantile shift relative to `PRIMARY_PROTEIN`

---

## 5) Running

```bash
python SMLM DZ_plot clusters_summary.py
```

If you get “No rows after filtering”:
- confirm `PROTEINS` matches exact labels in the CSV
- relax `MIN_RG_NM` / `MIN_NLOCAL`

---

## 6) Common edits

- Change the default input filename:
  - edit `CLUSTER_CSV`
- Change group labels / display names:
  - edit `PROTEINS` and `DISPLAY_NAMES`
- Adjust hybrid bins:
  - edit `HYBRID_EDGES_NM`
- Adjust MWU test pairing:
  - set `ADJACENT_ONLY = False` to test all pairs

