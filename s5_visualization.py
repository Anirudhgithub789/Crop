"""
Visualization: Generate all charts and maps from existing data
Project: Precision & Smart Agriculture
Input  : data/master_pixels.csv + GeoTIFF files
Output : All PNG images saved to outputs/
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                    
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import rasterio
import os

# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────
SEASONS    = ["kharif", "dry"]
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Class definitions — moderate health = light green ──
CLASSES = {
    0: ("Water / Non-crop",   "#2166ac"),   # blue
    1: ("Bare soil",          "#d9b99b"),   # brown
    2: ("Severely stressed",  "#d73027"),   # deep red
    3: ("Stressed",           "#f46d43"),   # orange
    4: ("Moderate health",    "#a8d08d"),   # light green ✅
    5: ("Healthy crops",      "#1a9641"),   # dark green
}

# ─────────────────────────────────────────
# VIZ 1: NDVI Heatmap per season
# ─────────────────────────────────────────
def plot_ndvi_heatmap(season):
    print(f"📊 Generating NDVI heatmap — {season.upper()}...")

    ndvi_tif   = f"data/prakasam_{season}_ndvi.tif"
    image_file = f"data/prakasam_{season}_10m.tif"

    with rasterio.open(ndvi_tif) as src:
        ndvi = src.read(1).astype(np.float32)
        ndvi[ndvi == src.nodata] = np.nan

    with rasterio.open(image_file) as src:
        B2 = src.read(1).astype(np.float32)
        B3 = src.read(2).astype(np.float32)
        B4 = src.read(3).astype(np.float32)

    colors_list = [
        (0.00, "#d73027"),
        (0.25, "#f46d43"),
        (0.40, "#fee08b"),
        (0.55, "#a8d08d"),   # light green for moderate
        (0.75, "#1a9641"),
        (1.00, "#006837"),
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

    # NDVI heatmap
    im = axes[0].imshow(ndvi, cmap=cmap, vmin=-0.1, vmax=0.8)
    axes[0].set_title("NDVI Heatmap\nRed=stressed → Green=healthy",
                      fontweight="bold")
    axes[0].axis("off")
    cbar = plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)
    cbar.set_label("NDVI value")
    cbar.set_ticks([-0.1, 0.0, 0.2, 0.4, 0.6, 0.8])
    cbar.set_ticklabels(["<0", "Bare", "Stress",
                          "Mod", "Good", "Best"])

    # NDVI histogram
    valid_ndvi       = ndvi[~np.isnan(ndvi)].flatten()
    n, bins, patches = axes[1].hist(
        valid_ndvi, bins=80, edgecolor="none", alpha=0.85
    )
    for patch, left in zip(patches, bins[:-1]):
        if   left < 0.0: patch.set_facecolor("#d73027")
        elif left < 0.2: patch.set_facecolor("#f46d43")
        elif left < 0.4: patch.set_facecolor("#fee08b")
        elif left < 0.6: patch.set_facecolor("#a8d08d")
        else:            patch.set_facecolor("#1a9641")

    axes[1].axvline(np.nanmean(ndvi), color="black", linewidth=1.5,
                    label=f"Mean: {np.nanmean(ndvi):.3f}")
    axes[1].axvline(0.2, color="gray",  linestyle="--",
                    linewidth=1, label="Stress (0.2)")
    axes[1].axvline(0.4, color="blue",  linestyle="--",
                    linewidth=1, label="Healthy (0.4)")
    axes[1].set_title(f"NDVI Distribution\n{season.upper()} season",
                      fontweight="bold")
    axes[1].set_xlabel("NDVI value")
    axes[1].set_ylabel("Pixel count")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].spines[["top", "right"]].set_visible(False)

    # RGB reference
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
    plt.close()
    print(f"   ✅ Saved → {path}")

# ─────────────────────────────────────────
# VIZ 2: EVI Analysis per season
# ─────────────────────────────────────────
def plot_evi_analysis(season):
    print(f"📊 Generating EVI analysis — {season.upper()}...")

    evi_tif    = f"data/prakasam_{season}_evi.tif"
    ndvi_tif   = f"data/prakasam_{season}_ndvi.tif"
    csv_file   = f"data/prakasam_{season}_pixels.csv"

    with rasterio.open(evi_tif) as src:
        evi = src.read(1).astype(np.float32)
        evi[evi == src.nodata] = np.nan

    with rasterio.open(ndvi_tif) as src:
        ndvi = src.read(1).astype(np.float32)
        ndvi[ndvi == src.nodata] = np.nan

    df = pd.read_csv(csv_file)

    colors_list = [
        (0.0,  "#d73027"),
        (0.2,  "#f46d43"),
        (0.4,  "#fee08b"),
        (0.6,  "#a8d08d"),   # light green for moderate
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

    # EVI heatmap
    im1 = axes[0, 0].imshow(evi, cmap=cmap, vmin=-0.1, vmax=0.8)
    axes[0, 0].set_title("EVI Heatmap", fontweight="bold")
    axes[0, 0].axis("off")
    cbar1 = plt.colorbar(im1, ax=axes[0, 0], fraction=0.046, pad=0.04)
    cbar1.set_label("EVI value")
    cbar1.set_ticks([-0.1, 0.0, 0.1, 0.2, 0.4, 0.6, 0.8])
    cbar1.set_ticklabels(["<0", "Bare", "Severe",
                           "Stress", "Mod", "Good", "Best"])

    # NDVI for comparison
    im2 = axes[0, 1].imshow(ndvi, cmap=cmap, vmin=-0.1, vmax=0.8)
    axes[0, 1].set_title("NDVI Heatmap\n(for comparison)",
                          fontweight="bold")
    axes[0, 1].axis("off")
    plt.colorbar(im2, ax=axes[0, 1], fraction=0.046, pad=0.04)

    # EVI histogram
    valid_evi        = evi[~np.isnan(evi)].flatten()
    n, bins, patches = axes[1, 0].hist(
        valid_evi, bins=80, edgecolor="none", alpha=0.85
    )
    for patch, left in zip(patches, bins[:-1]):
        if   left < 0.0: patch.set_facecolor("#d73027")
        elif left < 0.1: patch.set_facecolor("#f46d43")
        elif left < 0.2: patch.set_facecolor("#fdae61")
        elif left < 0.4: patch.set_facecolor("#fee08b")
        elif left < 0.6: patch.set_facecolor("#a8d08d")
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

    # NDVI vs EVI scatter
    sample  = df.sample(min(5000, len(df)), random_state=42)
    scatter = axes[1, 1].scatter(
        sample["NDVI"], sample["EVI"],
        c=sample["EVI"], cmap=cmap,
        alpha=0.4, s=3, vmin=-0.1, vmax=0.8
    )
    axes[1, 1].plot([-0.5, 1.0], [-0.5, 1.0],
                    "k--", linewidth=1, alpha=0.5, label="1:1 line")
    axes[1, 1].set_xlabel("NDVI value", fontsize=11)
    axes[1, 1].set_ylabel("EVI value",  fontsize=11)
    axes[1, 1].set_title("NDVI vs EVI per pixel\n"
                          "(divergence = soil/atmosphere effect)",
                          fontweight="bold")
    axes[1, 1].legend(fontsize=9)
    axes[1, 1].grid(alpha=0.3)
    axes[1, 1].spines[["top", "right"]].set_visible(False)
    plt.colorbar(scatter, ax=axes[1, 1], fraction=0.046, pad=0.04)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, f"evi_analysis_{season}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   ✅ Saved → {path}")

# ─────────────────────────────────────────
# VIZ 3: Crop health map per season
# ─────────────────────────────────────────
def plot_health_map(season):
    print(f"📊 Generating health map — {season.upper()}...")

    health_tif = f"data/prakasam_{season}_health.tif"
    image_file = f"data/prakasam_{season}_10m.tif"

    with rasterio.open(health_tif) as src:
        health_img = src.read(1).astype(np.float32)
        health_img[health_img == src.nodata] = np.nan

    masked = np.ma.masked_invalid(health_img)

    class_colors = [CLASSES[i][1] for i in range(6)]
    cmap   = mcolors.ListedColormap(class_colors)
    bounds = [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
    norm   = mcolors.BoundaryNorm(bounds, cmap.N)

    with rasterio.open(image_file) as src:
        B2 = src.read(1).astype(np.float32)
        B3 = src.read(2).astype(np.float32)
        B4 = src.read(3).astype(np.float32)

    rgb = np.dstack([B4, B3, B2])
    rgb = np.clip(
        (rgb - np.nanpercentile(rgb, 2)) /
        (np.nanpercentile(rgb, 98) - np.nanpercentile(rgb, 2) + 1e-10),
        0, 1
    )

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(
        f"Crop Health Classification — Ongole Zone, Prakasam District\n"
        f"Season: {season.upper()} | NDVI + EVI combined | 10m resolution",
        fontsize=13, fontweight="bold"
    )

    im = axes[0].imshow(masked, cmap=cmap, norm=norm,
                        interpolation="nearest")
    axes[0].set_title("Crop Health Zone Map", fontweight="bold")
    axes[0].axis("off")
    patches = [
        mpatches.Patch(color=CLASSES[i][1],
                       label=f"Class {i}: {CLASSES[i][0]}")
        for i in range(6)
    ]
    axes[0].legend(handles=patches, loc="lower left",
                   fontsize=8, framealpha=0.9)

    axes[1].imshow(np.clip(rgb * 3.5, 0, 1))
    axes[1].set_title("True Color RGB\n(reference)", fontweight="bold")
    axes[1].axis("off")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, f"health_map_{season}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   ✅ Saved → {path}")

# ─────────────────────────────────────────
# VIZ 4: Season comparison charts
# ─────────────────────────────────────────
def plot_season_comparison():
    print("📊 Generating season comparison charts...")

    master_df   = pd.read_csv("data/master_pixels.csv")
    kharif_df   = master_df[master_df["season"] == "kharif"]
    dry_df      = master_df[master_df["season"] == "dry"]

    class_names = [CLASSES[i][0] for i in range(6)]
    colors      = [CLASSES[i][1] for i in range(6)]

    kharif_pcts, dry_pcts = [], []
    for cls in range(6):
        kharif_pcts.append(
            (kharif_df["health_class"] == cls).sum() / len(kharif_df) * 100
        )
        dry_pcts.append(
            (dry_df["health_class"] == cls).sum() / len(dry_df) * 100
        )

    x     = np.arange(6)
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(
        "Crop Health — Kharif vs Dry Season Comparison\n"
        "Ongole Zone, Prakasam District",
        fontsize=13, fontweight="bold"
    )

    # Grouped bar chart
    bars1 = axes[0].bar(x - width/2, kharif_pcts, width,
                         label="Kharif (Jul–Oct)",
                         color=colors, alpha=0.9, edgecolor="white")
    bars2 = axes[0].bar(x + width/2, dry_pcts, width,
                         label="Dry (Jan–Apr)",
                         color=colors, alpha=0.5,
                         edgecolor="white", hatch="//")
    axes[0].set_xlabel("Health class", fontsize=11)
    axes[0].set_ylabel("Coverage (%)", fontsize=11)
    axes[0].set_title("Class distribution per season",
                       fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"C{i}" for i in range(6)])
    axes[0].legend(fontsize=10)
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].spines[["top", "right"]].set_visible(False)

    for bar in bars1:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2,
                     h + 0.3, f"{h:.1f}%",
                     ha="center", va="bottom", fontsize=7)
    for bar in bars2:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2,
                     h + 0.3, f"{h:.1f}%",
                     ha="center", va="bottom", fontsize=7)

    # Pie chart — Kharif
    axes[1].pie(
        kharif_pcts,
        labels     = [f"C{i}" for i in range(6)],
        colors     = colors,
        autopct    = "%1.1f%%",
        startangle = 90,
        pctdistance= 0.8
    )
    axes[1].set_title("Kharif season breakdown",
                       fontweight="bold")

    patches = [
        mpatches.Patch(color=CLASSES[i][1],
                       label=f"C{i}: {CLASSES[i][0]}")
        for i in range(6)
    ]
    fig.legend(handles=patches, loc="lower center",
               ncol=3, fontsize=9,
               bbox_to_anchor=(0.5, -0.05))

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "class_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   ✅ Saved → {path}")

# ─────────────────────────────────────────
# VIZ 5: NDVI vs EVI combined comparison
# ─────────────────────────────────────────
def plot_ndvi_evi_combined():
    print("📊 Generating NDVI vs EVI combined comparison...")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        "NDVI vs EVI — Kharif vs Dry Season\n"
        "Ongole Zone, Prakasam District",
        fontsize=13, fontweight="bold"
    )

    colors_season = {"kharif": "#1a9641", "dry": "#d73027"}

    for i, season in enumerate(SEASONS):
        csv_file = f"data/prakasam_{season}_pixels.csv"
        df       = pd.read_csv(csv_file)
        sample   = df.sample(min(3000, len(df)), random_state=42)

        axes[i].scatter(
            sample["NDVI"], sample["EVI"],
            color=colors_season[season],
            alpha=0.3, s=4,
            label=f"{season.upper()} pixels"
        )
        axes[i].plot([-0.5, 1.0], [-0.5, 1.0],
                     "k--", linewidth=1,
                     alpha=0.5, label="1:1 line")
        axes[i].set_xlabel("NDVI", fontsize=11)
        axes[i].set_ylabel("EVI",  fontsize=11)
        axes[i].set_title(f"{season.upper()} season",
                           fontweight="bold")
        axes[i].legend(fontsize=9)
        axes[i].grid(alpha=0.3)
        axes[i].spines[["top", "right"]].set_visible(False)

        # Add mean lines
        axes[i].axvline(df["NDVI"].mean(), color="blue",
                        linestyle=":", linewidth=1.2,
                        label=f"Mean NDVI: {df['NDVI'].mean():.3f}")
        axes[i].axhline(df["EVI"].mean(),  color="orange",
                        linestyle=":", linewidth=1.2,
                        label=f"Mean EVI: {df['EVI'].mean():.3f}")
        axes[i].legend(fontsize=8)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "ndvi_evi_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   ✅ Saved → {path}")

# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 52)
    print("  Visualization — Saving all PNG outputs")
    print("=" * 52 + "\n")

    for season in SEASONS:
        print(f"\n{'─' * 52}")
        print(f"  Season: {season.upper()}")
        print(f"{'─' * 52}")
        plot_ndvi_heatmap(season)
        plot_evi_analysis(season)
        plot_health_map(season)

    plot_season_comparison()
    plot_ndvi_evi_combined()

    print("\n" + "=" * 52)
    print("🎉 All visualizations saved!")
    print("=" * 52)
    print("\noutputs/")
    print("   ndvi_heatmap_kharif.png")
    print("   ndvi_heatmap_dry.png")
    print("   evi_analysis_kharif.png")
    print("   evi_analysis_dry.png")
    print("   health_map_kharif.png")
    print("   health_map_dry.png")
    print("   class_distribution.png")
    print("   ndvi_evi_comparison.png")
    print("\n   Step 6 → Dataset preparation for ML ✅")