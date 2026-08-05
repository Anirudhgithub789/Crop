"""
Step 4: EVI Calculation using Digital Image Processing
Project: Precision & Smart Agriculture
Input  : data/prakasam_{season}_10m.tif + pixels.csv (with NDVI)
Output : EVI images + updated CSVs + updated master_pixels.csv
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
# STEP A: Load all 3 bands needed for EVI
# ─────────────────────────────────────────
def load_bands(image_file):
    print(f"📂 Loading {image_file}...")

    with rasterio.open(image_file) as src:
        B2        = src.read(1).astype(np.float32)   # Blue
        B4        = src.read(3).astype(np.float32)   # Red
        B8        = src.read(4).astype(np.float32)   # NIR
        profile   = src.profile
        transform = src.transform

    print(f"   Size : {B4.shape[1]} x {B4.shape[0]} pixels")
    print(f"   B2   : {B2[B2>0].min():.4f} → {B2.max():.4f}")
    print(f"   B4   : {B4[B4>0].min():.4f} → {B4.max():.4f}")
    print(f"   B8   : {B8[B8>0].min():.4f} → {B8.max():.4f}\n")

    return B2, B4, B8, profile, transform

# ─────────────────────────────────────────
# STEP B: Compute EVI — core DIP operation
# ─────────────────────────────────────────
def compute_evi(B2, B4, B8):
    print("🧮 Computing EVI on entire image matrix...")
    print("   Formula: 2.5 × (B8-B4) / (B8 + 6×B4 - 7.5×B2 + 1)\n")

    # EVI formula — runs on entire matrix simultaneously
    numerator   = B8 - B4
    denominator = B8 + (6.0 * B4) - (7.5 * B2) + 1.0

    # Avoid division by zero
    denominator[denominator == 0] = 1e-10

    evi = 2.5 * (numerator / denominator)

    # Mask invalid pixels
    evi[B4 <= 0] = np.nan
    evi[B8 <= 0] = np.nan
    evi[B2 <= 0] = np.nan

    # Clip to valid range
    evi = np.clip(evi, -1.0, 1.0)

    valid = evi[~np.isnan(evi)]
    print(f"   EVI range   : {valid.min():.4f} → {valid.max():.4f}")
    print(f"   EVI mean    : {valid.mean():.4f}")
    print(f"   EVI median  : {np.median(valid):.4f}")
    print(f"   Valid pixels: {len(valid):,}\n")

    return evi

# ─────────────────────────────────────────
# STEP C: Classify EVI zones
# ─────────────────────────────────────────
def classify_evi(evi, season):
    print(f"🏷️  Classifying EVI zones — {season.upper()}...")

    valid = evi[~np.isnan(evi)]
    total = len(valid)

    zones = {
        "Water / non-veg"  : (evi <  0.0),
        "Bare soil"        : (evi >= 0.0) & (evi < 0.1),
        "Severely stressed": (evi >= 0.1) & (evi < 0.2),
        "Stressed crops"   : (evi >= 0.2) & (evi < 0.4),
        "Moderate health"  : (evi >= 0.4) & (evi < 0.6),
        "Healthy crops"    : (evi >= 0.6),
    }

    print(f"\n{'Zone':<22} {'Pixels':>8} {'Coverage':>10}")
    print("-" * 44)
    for name, mask in zones.items():
        count = np.sum(mask & ~np.isnan(evi))
        pct   = count / total * 100
        bar   = "█" * int(pct / 2)
        print(f"{name:<22} {count:>8,} {pct:>8.1f}%  {bar}")

    print()
    return zones

# ─────────────────────────────────────────
# STEP D: Save EVI as GeoTIFF
# ─────────────────────────────────────────
def save_evi_tif(evi, profile, evi_tif):
    print(f"💾 Saving EVI GeoTIFF → {evi_tif}...")

    evi_profile = profile.copy()
    evi_profile.update({
        "count"  : 1,
        "dtype"  : "float32",
        "nodata" : np.nan
    })

    with rasterio.open(evi_tif, "w", **evi_profile) as dst:
        dst.write(evi.astype(np.float32), 1)

    print(f"   Saved ✅\n")

# ─────────────────────────────────────────
# STEP E: Update CSV with EVI column
# ─────────────────────────────────────────
def update_csv(evi, transform, csv_input, csv_output):
    print(f"📋 Adding EVI to {csv_input}...")

    df            = pd.read_csv(csv_input)
    height, width = evi.shape
    evi_values    = []

    for _, row in df.iterrows():
        col_idx = int((row["lon"] - transform.c) / transform.a)
        row_idx = int((row["lat"] - transform.f) / transform.e)

        if 0 <= row_idx < height and 0 <= col_idx < width:
            val = evi[row_idx, col_idx]
            evi_values.append(
                round(float(val), 6) if not np.isnan(val) else None
            )
        else:
            evi_values.append(None)

    df["EVI"] = evi_values
    df        = df.dropna(subset=["EVI"])
    df.to_csv(csv_output, index=False)

    print(f"   Rows: {len(df):,} → saved ✅\n")
    print(df[["lon", "lat", "B4", "B8", "NDVI", "EVI"]].head(5).to_string(index=False))
    print()

    return df

# ─────────────────────────────────────────
# STEP F: Visualize EVI + NDVI comparison
# ─────────────────────────────────────────
def visualize_evi(evi, image_file, season, csv_file):
    print(f"🖼️  Generating EVI visualization — {season.upper()}...")

    # Load NDVI from CSV for comparison
    df   = pd.read_csv(csv_file)
    ndvi_tif = image_file.replace("_10m.tif", "_ndvi.tif")

    with rasterio.open(ndvi_tif) as src:
        ndvi = src.read(1).astype(np.float32)
        ndvi[ndvi == src.nodata] = np.nan

    colors_list = [
        (0.0,  "#d73027"),
        (0.2,  "#f46d43"),
        (0.4,  "#fee08b"),
        (0.6,  "#a6d96a"),
        (0.8,  "#1a9641"),
        (1.0,  "#006837"),
    ]
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "evi_cmap", [(v, c) for v, c in colors_list]
    )

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(
        f"EVI Analysis — Ongole Zone, Prakasam District\n"
        f"Season: {season.upper()} | 10m resolution",
        fontsize=14, fontweight="bold"
    )

    # ── EVI Heatmap ──
    im1 = axes[0, 0].imshow(evi, cmap=cmap, vmin=-0.1, vmax=0.8)
    axes[0, 0].set_title("EVI Heatmap", fontweight="bold")
    axes[0, 0].axis("off")
    cbar1 = plt.colorbar(im1, ax=axes[0, 0], fraction=0.046, pad=0.04)
    cbar1.set_label("EVI value")
    cbar1.set_ticks([-0.1, 0.0, 0.1, 0.2, 0.4, 0.6, 0.8])
    cbar1.set_ticklabels(["<0", "Bare", "Severe",
                           "Stress", "Mod", "Good", "Best"])

    # ── NDVI Heatmap (for comparison) ──
    im2 = axes[0, 1].imshow(ndvi, cmap=cmap, vmin=-0.1, vmax=0.8)
    axes[0, 1].set_title("NDVI Heatmap\n(for comparison)",
                          fontweight="bold")
    axes[0, 1].axis("off")
    cbar2 = plt.colorbar(im2, ax=axes[0, 1], fraction=0.046, pad=0.04)
    cbar2.set_label("NDVI value")

    # ── EVI Histogram ──
    valid_evi        = evi[~np.isnan(evi)].flatten()
    n, bins, patches = axes[1, 0].hist(
        valid_evi, bins=80, edgecolor="none", alpha=0.85
    )
    for patch, left in zip(patches, bins[:-1]):
        if   left < 0.0: patch.set_facecolor("#d73027")
        elif left < 0.1: patch.set_facecolor("#f46d43")
        elif left < 0.2: patch.set_facecolor("#fdae61")
        elif left < 0.4: patch.set_facecolor("#fee08b")
        elif left < 0.6: patch.set_facecolor("#a6d96a")
        else:            patch.set_facecolor("#1a9641")

    axes[1, 0].axvline(np.nanmean(evi), color="black", linewidth=1.5,
                       label=f"Mean EVI: {np.nanmean(evi):.3f}")
    axes[1, 0].axvline(0.2, color="gray",  linestyle="--",
                       linewidth=1, label="Stress (0.2)")
    axes[1, 0].axvline(0.4, color="blue",  linestyle="--",
                       linewidth=1, label="Healthy (0.4)")
    axes[1, 0].set_title(f"EVI Distribution — {season.upper()}",
                          fontweight="bold")
    axes[1, 0].set_xlabel("EVI value")
    axes[1, 0].set_ylabel("Pixel count")
    axes[1, 0].legend(fontsize=9)
    axes[1, 0].grid(axis="y", alpha=0.3)
    axes[1, 0].spines[["top", "right"]].set_visible(False)

    # ── NDVI vs EVI Scatter ──
    sample = df.sample(min(5000, len(df)), random_state=42)
    scatter = axes[1, 1].scatter(
        sample["NDVI"], sample["EVI"],
        c=sample["EVI"], cmap=cmap,
        alpha=0.4, s=3, vmin=-0.1, vmax=0.8
    )
    axes[1, 1].plot([-0.5, 1.0], [-0.5, 1.0],
                    "k--", linewidth=1, alpha=0.5, label="1:1 line")
    axes[1, 1].set_xlabel("NDVI value", fontsize=11)
    axes[1, 1].set_ylabel("EVI value",  fontsize=11)
    axes[1, 1].set_title("NDVI vs EVI per pixel\n(divergence = soil/atmosphere effect)",
                          fontweight="bold")
    axes[1, 1].legend(fontsize=9)
    axes[1, 1].grid(alpha=0.3)
    axes[1, 1].spines[["top", "right"]].set_visible(False)
    plt.colorbar(scatter, ax=axes[1, 1], fraction=0.046, pad=0.04)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, f"evi_analysis_{season}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"✅ Saved → {path}\n")

# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 52)
    print("  STEP 4: EVI Computation — Two Seasons")
    print("=" * 52)

    all_dfs = []

    for season in SEASONS:
        print(f"\n{'─' * 52}")
        print(f"  Season : {season.upper()}")
        print(f"{'─' * 52}\n")

        image_file = f"data/prakasam_{season}_10m.tif"
        evi_tif    = f"data/prakasam_{season}_evi.tif"
        csv_input  = f"data/prakasam_{season}_pixels.csv"
        csv_output = f"data/prakasam_{season}_pixels.csv"

        B2, B4, B8, profile, transform = load_bands(image_file)
        evi                            = compute_evi(B2, B4, B8)
        _                              = classify_evi(evi, season)
        save_evi_tif(evi, profile, evi_tif)
        df                             = update_csv(evi, transform,
                                                    csv_input, csv_output)
        visualize_evi(evi, image_file, season, csv_output)

        df["season"] = season
        all_dfs.append(df)

        print(f"✅ {season.upper()} EVI complete!\n")

    # ── Update master CSV with EVI ──
    master_df = pd.concat(all_dfs, ignore_index=True)
    master_df.to_csv("data/master_pixels.csv", index=False)

    print("=" * 52)
    print("🎉 Step 4 Complete!")
    print("   data/prakasam_kharif_evi.tif")
    print("   data/prakasam_dry_evi.tif")
    print("   data/prakasam_kharif_pixels.csv  ← EVI added")
    print("   data/prakasam_dry_pixels.csv     ← EVI added")
    print("   data/master_pixels.csv           ← both updated")
    print(f"   Total pixels : {len(master_df):,}")
    print(f"   Columns      : {list(master_df.columns)}")
    print("\n   Step 5 → Crop health classification ✅")
    print("=" * 52)