"""
Step 5: Crop Health Classification using NDVI + EVI
Project: Precision & Smart Agriculture
Input  : data/prakasam_{season}_pixels.csv (with NDVI + EVI)
Output : health_class column added + visualizations
"""

import numpy as np
import pandas as pd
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

# ── Class definitions ──
CLASSES = {
    0: ("Water / Non-crop",   "#2166ac"),
    1: ("Bare soil",          "#d9b99b"),
    2: ("Severely stressed",  "#d73027"),
    3: ("Stressed",           "#f46d43"),
    4: ("Moderate health",    "#fee08b"),
    5: ("Healthy crops",      "#1a9641"),
}

# ─────────────────────────────────────────
# STEP A: Classify pixels using NDVI + EVI
# ─────────────────────────────────────────
def classify_health(df, season):
    print(f"🏷️  Classifying crop health — {season.upper()}...")
    print(f"   Input rows : {len(df):,}")

    labels = []

    for _, row in df.iterrows():
        ndvi = row["NDVI"]
        evi  = row["EVI"]

        if   ndvi <  0.0 and evi <  0.00: label = 0  # Water
        elif ndvi <  0.2 and evi <  0.10: label = 1  # Bare soil
        elif ndvi <  0.3 and evi <  0.20: label = 2  # Severely stressed
        elif ndvi <  0.4 and evi <  0.35: label = 3  # Stressed
        elif ndvi <  0.6 and evi <  0.55: label = 4  # Moderate
        else:                             label = 5  # Healthy

        labels.append(label)

    df["health_class"] = labels

    # Print distribution
    print(f"\n{'Class':<5} {'Name':<22} {'Count':>8} {'Coverage':>10}")
    print("-" * 50)
    total = len(df)
    for cls, (name, color) in CLASSES.items():
        count = (df["health_class"] == cls).sum()
        pct   = count / total * 100
        bar   = "█" * int(pct / 2)
        print(f"  {cls}   {name:<22} {count:>8,} {pct:>8.1f}%  {bar}")
    print()

    return df

# ─────────────────────────────────────────
# STEP B: Build health class image matrix
# ─────────────────────────────────────────
def build_health_image(df, image_file, season):
    print(f"🗺️  Building health map image — {season.upper()}...")

    with rasterio.open(image_file) as src:
        height    = src.height
        width     = src.width
        transform = src.transform
        profile   = src.profile

    # Create empty image filled with -1 (no data)
    health_img = np.full((height, width), -1, dtype=np.int8)

    for _, row in df.iterrows():
        col_idx = int((row["lon"] - transform.c) / transform.a)
        row_idx = int((row["lat"] - transform.f) / transform.e)

        if 0 <= row_idx < height and 0 <= col_idx < width:
            health_img[row_idx, col_idx] = int(row["health_class"])

    # Save as GeoTIFF
    out_tif = f"data/prakasam_{season}_health.tif"
    health_profile = profile.copy()
    health_profile.update({
        "count"  : 1,
        "dtype"  : "int8",
        "nodata" : -1
    })
    with rasterio.open(out_tif, "w", **health_profile) as dst:
        dst.write(health_img, 1)

    print(f"   Saved → {out_tif} ✅\n")
    return health_img, transform

# ─────────────────────────────────────────
# STEP C: Visualize health map
# ─────────────────────────────────────────
def visualize_health(health_img, image_file, season):
    print(f"🖼️  Generating health map — {season.upper()}...")

    # Build colormap from class colors
    class_colors = [CLASSES[i][1] for i in range(6)]
    cmap = mcolors.ListedColormap(class_colors)
    bounds = [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
    norm   = mcolors.BoundaryNorm(bounds, cmap.N)

    # Mask no-data pixels
    masked = np.ma.masked_where(health_img == -1, health_img)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(
        f"Crop Health Classification — Ongole Zone, Prakasam District\n"
        f"Season: {season.upper()} | NDVI + EVI combined | 10m resolution",
        fontsize=13, fontweight="bold"
    )

    # ── Health class map ──
    im = axes[0].imshow(masked, cmap=cmap, norm=norm,
                        interpolation="nearest")
    axes[0].set_title("Crop Health Zone Map", fontweight="bold")
    axes[0].axis("off")

    # Legend
    patches = [
        mpatches.Patch(color=CLASSES[i][1], label=f"Class {i}: {CLASSES[i][0]}")
        for i in range(6)
    ]
    axes[0].legend(handles=patches, loc="lower left",
                   fontsize=8, framealpha=0.9)

    # ── RGB reference ──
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
    axes[1].imshow(np.clip(rgb * 3.5, 0, 1))
    axes[1].set_title("True Color RGB\n(reference)", fontweight="bold")
    axes[1].axis("off")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, f"health_map_{season}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"✅ Saved → {path}\n")

# ─────────────────────────────────────────
# STEP D: Compare both seasons side by side
# ─────────────────────────────────────────
def compare_seasons(dfs):
    print("📊 Generating season comparison chart...")

    class_names = [CLASSES[i][0] for i in range(6)]
    colors      = [CLASSES[i][1] for i in range(6)]

    kharif_pcts = []
    dry_pcts    = []

    for cls in range(6):
        k_total = len(dfs["kharif"])
        d_total = len(dfs["dry"])
        kharif_pcts.append(
            (dfs["kharif"]["health_class"] == cls).sum() / k_total * 100
        )
        dry_pcts.append(
            (dfs["dry"]["health_class"] == cls).sum() / d_total * 100
        )

    x     = np.arange(len(class_names))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(
        "Crop Health — Kharif vs Dry Season Comparison\n"
        "Ongole Zone, Prakasam District",
        fontsize=13, fontweight="bold"
    )

    # ── Grouped bar chart ──
    bars1 = axes[0].bar(x - width/2, kharif_pcts, width,
                         label="Kharif", color=colors, alpha=0.9,
                         edgecolor="white")
    bars2 = axes[0].bar(x + width/2, dry_pcts, width,
                         label="Dry", color=colors, alpha=0.5,
                         edgecolor="white", hatch="//")

    axes[0].set_xlabel("Health class", fontsize=11)
    axes[0].set_ylabel("Coverage (%)", fontsize=11)
    axes[0].set_title("Class distribution per season",
                       fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(
        [f"C{i}" for i in range(6)], fontsize=10
    )
    axes[0].legend(fontsize=10)
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].spines[["top", "right"]].set_visible(False)

    # Add value labels on bars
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

    # ── Pie chart — Kharif ──
    axes[1].pie(
        kharif_pcts,
        labels    = [f"C{i}" for i in range(6)],
        colors    = colors,
        autopct   = "%1.1f%%",
        startangle= 90,
        pctdistance=0.8
    )
    axes[1].set_title("Kharif season breakdown",
                       fontweight="bold")

    # Class legend below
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
    plt.show()
    print(f"✅ Saved → {path}\n")

# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 52)
    print("  STEP 5: Crop Health Classification")
    print("=" * 52)

    all_dfs = {}

    for season in SEASONS:
        print(f"\n{'─' * 52}")
        print(f"  Season : {season.upper()}")
        print(f"{'─' * 52}\n")

        csv_file   = f"data/prakasam_{season}_pixels.csv"
        image_file = f"data/prakasam_{season}_10m.tif"

        df                    = pd.read_csv(csv_file)
        df                    = classify_health(df, season)
        health_img, transform = build_health_image(df, image_file, season)
        visualize_health(health_img, image_file, season)

        df["season"]  = season
        df.to_csv(csv_file, index=False)
        all_dfs[season] = df

        print(f"✅ {season.upper()} classification complete!\n")

    # ── Compare both seasons ──
    compare_seasons(all_dfs)

    # ── Update master CSV ──
    master_df = pd.concat(all_dfs.values(), ignore_index=True)
    master_df.to_csv("data/master_pixels.csv", index=False)

    print("=" * 52)
    print("🎉 Step 5 Complete!")
    print("   data/prakasam_kharif_health.tif")
    print("   data/prakasam_dry_health.tif")
    print("   data/prakasam_kharif_pixels.csv  ← health_class added")
    print("   data/prakasam_dry_pixels.csv     ← health_class added")
    print("   data/master_pixels.csv           ← ML-ready dataset")
    print(f"   Total pixels : {len(master_df):,}")
    print(f"   Columns      : {list(master_df.columns)}")
    print("\n   Step 6 → Dataset preparation for ML ✅")
    print("=" * 52)