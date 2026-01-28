# SMLM per-nucleus HDBSCAN pipeline

This repository provides a **batch-processing** pipeline for ThunderSTORM SMLM localizations:
**ThunderSTORM CSV → nucleus assignment → temporal track removal → HDBSCAN clustering → cluster/nucleus summaries + overlays**.

It is optimized for workflows where you have:
- one ThunderSTORM CSV per field of view (FOV),
- one nuclear mask per FOV (binary or labeled),
- optional DAPI image per FOV (for overlay visualization).

---

## 1) Requirements

### Python
- Python 3.9+ recommended

### Python packages
Install with pip:

```bash
pip install numpy pandas matplotlib pillow scipy hdbscan
```

Notes:
- `hdbscan` is required for clustering.
- The script uses `matplotlib` in non-interactive mode (`Agg`) for headless export.

---

## 2) Input folder structure

Set `MASTER_FOLDER` in the script to your dataset root.

Expected structure:

```
MASTER_FOLDER/
  <protein_1>/
    <field>_TS.csv           (ThunderSTORM exported csv after drift correction and duplicates removed)
    <field>_Mask.tif     (binary Mask, e.g., nuclear mask)
    <field>_DAPI.tif          (optional, e.g., mark nucleus)
  <protein_2>/
    ...
```

Where:
- `<protein_1>` corresponds to keys in the `PROTEINS` dict
- `<field>` corresponds to entries in `PROTEINS[protein]`

### File naming patterns (editable in script)

```python
FILENAME_PATTERNS = {
    "ts":   "{base}_TS.csv",
    "mask": "{base}_Mask.tif",
    "DAPI":  "{base}_DAPI.tif",
}
```

---

## 3) ThunderSTORM CSV required columns

The pipeline expects these **exact** column names (ThunderSTORM defaults):

- `frame`
- `x [nm]`
- `y [nm]`
- `sigma [nm]`
- `intensity [photon]`
- `offset [photon]`
- `bkgstd [photon]`
- `chi2`
- `uncertainty [nm]`

If your CSV uses different names, rename columns or adapt `COL_*` variables.

---

## 4) Mask format

The mask TIFF can be either:

1) **Binary** (0 background, >0 nucleus pixels)
- The script will label connected components automatically.

2) **Labeled** (0 background, 1..N nucleus labels)
- The script uses labels directly.

The mask must match the DAPI image shape (if DAPI exists), otherwise it errors.

---

## 5) What the pipeline does (conceptual)

### Step 1 (per protein)
- Run per-nucleus HDBSCAN on all FOVs
- Estimate a characteristic cluster diameter = median(2×Rg)
- This diameter defines a temporal linking radius for track removal in Step 2.

### Step 2 (final outputs)
For each nucleus:
1. Assign localizations to nuclei by mask lookup
2. Remove short temporal tracks (length ≥2) using:
   - `FRAME_GAP`
   - `LINK_RADIUS_FACTOR × median_cluster_diameter`, capped by `MAX_LINK_RADIUS_NM`
3. Run HDBSCAN on remaining points
4. Compute cluster metrics including radius of gyration (Rg)

---

## 6) Outputs

All outputs go to:

```
MASTER_FOLDER/All_data_Results/
```

### Top-level CSVs
- `nuclei_summary.csv`  
  Per nucleus summary: counts at each filtering step, #clusters, NN centroid distance, fraction in large clusters, etc.

- `clusters_summary.csv`  
  Per cluster metrics: size, centroid, Rg, radii, derived diameters, density proxy, etc.

- `localizations_labeled.csv`  
  Every localization with nucleus label and cluster IDs (local and global).

- `nuclei_cluster_composition.csv`  
  NEW: per nucleus, the fraction and counts of localizations and clusters in **small vs large** clusters.

### Per-field overlays (per protein/field)
Saved in:

```
All_data_Results/<protein>/<field>/
```

- `<field>_raw_nm.png`, `<field>_clusters_random_nm.png`, `<field>_clusters_rg_nm.png`
- `<field>_raw_DAPI.png`, `<field>_clusters_random_DAPI.png`, `<field>_clusters_rg_DAPI.png` (if DAPI exists)
- `<field>_clusters_size_nm.png`, `<field>_clusters_size_DAPI.png` (NEW large/small/free overlay)

Color conventions for size overlay:
- **magenta** = large clusters  
- **cyan** = small clusters  
- **blue** = free / noise points  

### Global Rg colorbar (SVG)
- One standalone SVG colorbar is exported into `All_data_Results/` for Illustrator.
- Per-field PNGs intentionally omit individual colorbars.

---

## 7) Key parameters to edit

In the **USER CONFIG** section:

- `MASTER_FOLDER`
- `PROTEINS`
- `HDBSCAN_MIN_CLUSTER_SIZE`, `HDBSCAN_MIN_SAMPLES`
- `FRAME_GAP`, `LINK_RADIUS_FACTOR`, `MAX_LINK_RADIUS_NM`
- `RG_GLOBAL_VMIN`, `RG_GLOBAL_VMAX` (controls Rg colormap scaling)
- `LARGE_CLUSTER_QUANTILE` (defines large vs small clusters per protein)

---

## 8) Running

From a terminal:

```bash
python SMLM DZ_HDBSCAN.py
```

Or run from Spyder / IDE.

---

## 9) Common pitfalls

- **Mask and DAPI shape mismatch** → pipeline will raise an error.
- **Different ThunderSTORM column names** → update `COL_*` variables.
- If you see empty outputs, check:
  - quality filters (`UNC_MAX`, etc.)
  - clustering thresholds (`HDBSCAN_MIN_CLUSTER_SIZE`, `HDBSCAN_MIN_SAMPLES`)
  - whether most points are removed by track removal.

---

## 10) Citation / attribution

If you publish results using this code, include a brief methods note describing:
- HDBSCAN parameters
- track removal rule (radius + frame gap)
- definition of Rg
- large/small threshold (quantile of n_localizations)

