"""
Step 3: NDVI Calculation using Digital Image Processing
Project: Precision & Smart Agriculture
Input  : data/prakasam_kharif_10m.tif + data/prakasam_dry_10m.tif
Output : NDVI images + updated CSVs + master_pixels.csv
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import rasterio
import os

# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────
SEASONS    = ["kharif", "dry"]
OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────
# STEP A: Load satellite image bands
# ─────────────────────────────────────────
def load_bands(image_file):
    print(f"Loading {image_file}...")

    with rasterio.open(image_file) as src:
        B4        = src.read(3).astype(np.float32)
        B8        = src.read(4).astype(np.float32)
        profile   = src.profile
        transform = src.transform

    print(f"   Size : {B4.shape[1]} x {B4.shape[0]} pixels")
    print(f"   B4   : {B4[B4>0].min():.4f} → {B4.max():.4f}")
    print(f"   B8   : {B8[B8>0].min():.4f} → {B8.max():.4f}\n")

    return B4, B8, profile, transform

# ─────────────────────────────────────────
# STEP B: Compute NDVI
# ─────────────────────────────────────────
def compute_ndvi(B4, B8):
    print("Computing NDVI on entire image matrix...")
    print("   Formula: (B8 - B4) / (B8 + B4)\n")

    denominator = B8 + B4
    denominator[denominator == 0] = 1e-10

    ndvi = (B8 - B4) / denominator

    ndvi[B4 <= 0] = np.nan
    ndvi[B8 <= 0] = np.nan
    ndvi = np.clip(ndvi, -1.0, 1.0)

    valid = ndvi[~np.isnan(ndvi)]
    print(f"   NDVI range  : {valid.min():.4f} → {valid.max():.4f}")
    print(f"   NDVI mean   : {valid.mean():.4f}")
    print(f"   NDVI median : {np.median(valid):.4f}")
    print(f"   Valid pixels: {len(valid):,}\n")

    return ndvi

# ─────────────────────────────────────────
# STEP C: Classify NDVI zones
# ─────────────────────────────────────────
def classify_ndvi(ndvi, season):
    print(f"Classifying NDVI zones — {season.upper()}...")

    valid = ndvi[~np.isnan(ndvi)]
    total = len(valid)

    zones = {
        "Water / non-veg" : (ndvi <  0.0),
        "Bare soil"       : (ndvi >= 0.0) & (ndvi < 0.2),
        "Stressed crops"  : (ndvi >= 0.2) & (ndvi < 0.4),
        "Moderate health" : (ndvi >= 0.4) & (ndvi < 0.6),
        "Healthy crops"   : (ndvi >= 0.6),
    }

    print(f"\n{'Zone':<20} {'Pixels':>8} {'Coverage':>10}")
    print("-" * 42)
    for name, mask in zones.items():
        count = np.sum(mask & ~np.isnan(ndvi))
        pct   = count / total * 100
        bar   = "█" * int(pct / 2)
        print(f"{name:<20} {count:>8,} {pct:>8.1f}%  {bar}")

    print()
    return zones

# ─────────────────────────────────────────
# STEP D: Save NDVI as GeoTIFF
# ─────────────────────────────────────────
def save_ndvi_tif(ndvi, profile, ndvi_tif):
    print(f"Saving NDVI GeoTIFF → {ndvi_tif}...")

    ndvi_profile = profile.copy()
    ndvi_profile.update({
        "count"  : 1,
        "dtype"  : "float32",
        "nodata" : np.nan
    })

    with rasterio.open(ndvi_tif, "w", **ndvi_profile) as dst:
        dst.write(ndvi.astype(np.float32), 1)

    print(f"   Saved \n")

# ─────────────────────────────────────────
# STEP E: Update CSV with NDVI column
# ─────────────────────────────────────────
def update_csv(ndvi, transform, csv_input, csv_output):
    print(f"Adding NDVI to {csv_input}...")

    df            = pd.read_csv(csv_input)
    height, width = ndvi.shape
    ndvi_values   = []

    for _, row in df.iterrows():
        col_idx = int((row["lon"] - transform.c) / transform.a)
        row_idx = int((row["lat"] - transform.f) / transform.e)

        if 0 <= row_idx < height and 0 <= col_idx < width:
            val = ndvi[row_idx, col_idx]
            ndvi_values.append(
                round(float(val), 6) if not np.isnan(val) else None
            )
        else:
            ndvi_values.append(None)

    df["NDVI"] = ndvi_values
    df         = df.dropna(subset=["NDVI"])
    df.to_csv(csv_output, index=False)

    print(f"   Rows: {len(df):,} → saved \n")
    print(df[["lon", "lat", "B4", "B8", "NDVI"]].head(5).to_string(index=False))
    print()

    return df

# ─────────────────────────────────────────
# STEP F: Visualize NDVI heatmap
# ─────────────────────────────────────────
def visualize_ndvi(ndvi, B4, B8, image_file, season):
    print(f" Generating NDVI visualization — {season.upper()}...")

    colors_list = [
        (0.0,  "#d73027"),
        (0.25, "#f46d43"),
        (0.4,  "#fee08b"),
        (0.55, "#a6d96a"),
        (0.75, "#1a9641"),
        (1.0,  "#006837"),
    ]
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "ndvi_cmap", [(v, c) for v, c in colors_list]
    )

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(
        f"NDVI Analysis — Ongole Zone, Prakasam District\n"
        f"Season: {season.upper()} | 10m resolution",
        fontsize=13, fontweight="bold"
    )

    # ── NDVI Heatmap ──
    im = axes[0].imshow(ndvi, cmap=cmap, vmin=-0.1, vmax=0.8)
    axes[0].set_title("NDVI Heatmap\nRed=stressed → Green=healthy",
                      fontweight="bold")
    axes[0].axis("off")
    cbar = plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)
    cbar.set_label("NDVI value")
    cbar.set_ticks([-0.1, 0.0, 0.2, 0.4, 0.6, 0.8])
    cbar.set_ticklabels(["<0", "0.0 Bare", "0.2 Stress",
                          "0.4 Mod",  "0.6 Good", "0.8 Best"])

    # ── NDVI Histogram ──
    valid_ndvi       = ndvi[~np.isnan(ndvi)].flatten()
    n, bins, patches = axes[1].hist(
        valid_ndvi, bins=80, edgecolor="none", alpha=0.85
    )
    for patch, left in zip(patches, bins[:-1]):
        if   left < 0.0: patch.set_facecolor("#d73027")
        elif left < 0.2: patch.set_facecolor("#f46d43")
        elif left < 0.4: patch.set_facecolor("#fee08b")
        elif left < 0.6: patch.set_facecolor("#a6d96a")
        else:            patch.set_facecolor("#1a9641")

    axes[1].axvline(np.nanmean(ndvi), color="black", linewidth=1.5,
                    label=f"Mean: {np.nanmean(ndvi):.3f}")
    axes[1].axvline(0.2, color="gray", linestyle="--",
                    linewidth=1, label="Stress (0.2)")
    axes[1].axvline(0.4, color="blue", linestyle="--",
                    linewidth=1, label="Healthy (0.4)")
    axes[1].set_title(f"NDVI Distribution\n{season.upper()} season",
                      fontweight="bold")
    axes[1].set_xlabel("NDVI value")
    axes[1].set_ylabel("Pixel count")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].spines[["top", "right"]].set_visible(False)

    # ── RGB Reference ──
    with rasterio.open(image_file) as src:
        B2 = src.read(1).astype(np.float32)
        B3 = src.read(2).astype(np.float32)

    rgb = np.dstack([B4, B3, B2])
    rgb = np.clip(
        (rgb - np.nanpercentile(rgb, 2)) /
        (np.nanpercentile(rgb, 98) - np.nanpercentile(rgb, 2) + 1e-10),
        0, 1
    )
    axes[2].imshow(np.clip(rgb * 3.5, 0, 1))
    axes[2].set_title("True Color RGB\n(reference)", fontweight="bold")
    axes[2].axis("off")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, f"ndvi_heatmap_{season}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f" Saved → {path}\n")

# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 52)
    print("  STEP 3: NDVI Computation — Two Seasons")
    print("=" * 52)

    all_dfs = []

    for season in SEASONS:
        print(f"\n{'─' * 52}")
        print(f"  Season : {season.upper()}")
        print(f"{'─' * 52}\n")

        image_file = f"data/prakasam_{season}_10m.tif"
        ndvi_tif   = f"data/prakasam_{season}_ndvi.tif"
        csv_input  = f"data/prakasam_{season}_pixels.csv"
        csv_output = f"data/prakasam_{season}_pixels.csv"

        B4, B8, profile, transform = load_bands(image_file)
        ndvi                       = compute_ndvi(B4, B8)
        _                          = classify_ndvi(ndvi, season)
        save_ndvi_tif(ndvi, profile, ndvi_tif)
        df                         = update_csv(ndvi, transform,
                                                csv_input, csv_output)
        visualize_ndvi(ndvi, B4, B8, image_file, season)

        df["season"] = season
        all_dfs.append(df)

        print(f"{season.upper()} complete!\n")

    # ── Combine both seasons → master CSV ──
    master_df = pd.concat(all_dfs, ignore_index=True)
    master_df.to_csv("data/master_pixels.csv", index=False)

    print("=" * 52)
    print("Step 3 Complete!")
    print("   data/prakasam_kharif_ndvi.tif")
    print("   data/prakasam_dry_ndvi.tif")
    print("   data/prakasam_kharif_pixels.csv  ← NDVI added")
    print("   data/prakasam_dry_pixels.csv     ← NDVI added")
    print("   data/master_pixels.csv           ← both combined")
    print(f"   Total pixels : {len(master_df):,}")
    print(f"   Columns      : {list(master_df.columns)}")
    print("\n   Step 4 → EVI calculation ")
    print("=" * 52)