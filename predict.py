"""
Step 9: User Image → Process → Output
Project: Precision & Smart Agriculture
Usage  : python step09_predict.py --image your_image.tif
         python step09_predict.py --lat 15.45 --lon 80.03 --season kharif
Input  : User gives GeoTIFF OR lat/lon location
Output : NDVI map + EVI map + health map + yield prediction report
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import rasterio
import joblib
import argparse
import os
import ee
import geemap

# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────
PROJECT_ID = "dip-project-01"
MODEL_DIR  = "models"
OUTPUT_DIR = "outputs/prediction"
BANDS      = ["B2", "B3", "B4", "B8"]
SCALE      = 10

os.makedirs(OUTPUT_DIR, exist_ok=True)

CLASSES = {
    0: ("Water / Non-crop",   "#2166ac"),
    1: ("Bare soil",          "#d9b99b"),
    2: ("Severely stressed",  "#d73027"),
    3: ("Stressed",           "#f46d43"),
    4: ("Moderate health",    "#a8d08d"),
    5: ("Healthy crops",      "#1a9641"),
}

# ─────────────────────────────────────────
# STEP A: Get input from user
# ─────────────────────────────────────────
def get_user_input():
    parser = argparse.ArgumentParser(
        description="Crop health prediction from satellite imagery"
    )
    parser.add_argument("--image",  type=str,
                        help="Path to GeoTIFF image file")
    parser.add_argument("--lat",    type=float,
                        help="Latitude of farm location")
    parser.add_argument("--lon",    type=float,
                        help="Longitude of farm location")
    parser.add_argument("--season", type=str,
                        choices=["kharif", "dry"],
                        default="kharif",
                        help="Season: kharif or dry")
    parser.add_argument("--start",  type=str,
                        default="2024-07-01")
    parser.add_argument("--end",    type=str,
                        default="2024-10-01")
    args = parser.parse_args()

    print("=" * 52)
    print("  STEP 9: Crop Health Prediction System")
    print("=" * 52 + "\n")

    if args.image:
        print(f"📁 Mode     : User provided GeoTIFF")
        print(f"   File    : {args.image}")
        print(f"   Season  : {args.season}\n")
    elif args.lat and args.lon:
        print(f"🌍 Mode     : Fetch from GEE by location")
        print(f"   Lat/Lon : {args.lat}, {args.lon}")
        print(f"   Season  : {args.season}")
        print(f"   Period  : {args.start} → {args.end}\n")
    else:
        print("⚠️  No input provided. Using default location.")
        print("   Default: Ongole, Prakasam District\n")
        args.lat    = 15.45
        args.lon    = 80.03
        args.season = "kharif"
        args.start  = "2024-07-01"
        args.end    = "2024-10-01"

    return args

# ─────────────────────────────────────────
# STEP B: Fetch image from GEE (if no file)
# ─────────────────────────────────────────
def fetch_image_from_gee(lat, lon, start, end, season):
    print("📡 Fetching satellite image from GEE...")

    ee.Initialize(project=PROJECT_ID)

    # 2km x 2km area around given point
    delta  = 0.004
    region = ee.Geometry.Polygon([[
        [lon - delta, lat - delta],
        [lon + delta, lat - delta],
        [lon + delta, lat + delta],
        [lon - delta, lat + delta],
        [lon - delta, lat - delta],
    ]])

    def mask_clouds(image):
        qa          = image.select("QA60")
        cloud_mask  = qa.bitwiseAnd(1 << 10).eq(0)
        shadow_mask = qa.bitwiseAnd(1 << 11).eq(0)
        return (image
                .updateMask(cloud_mask)
                .updateMask(shadow_mask)
                .divide(10000)
                .copyProperties(image, ["system:time_start"]))

    landcover = ee.Image("ESA/WorldCover/v200/2021")
    crop_mask = landcover.eq(40)

    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(region)
        .filterDate(start, end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
        .map(mask_clouds)
        .select(BANDS)
    )

    count = collection.size().getInfo()
    print(f"   Found {count} clean scenes")

    image = (collection
             .median()
             .updateMask(crop_mask)
             .clip(region))

    img_file = f"{OUTPUT_DIR}/user_input_{season}.tif"
    geemap.ee_export_image(
        image,
        filename      = img_file,
        scale         = SCALE,
        region        = region,
        file_per_band = False,
        timeout       = 300
    )

    print(f"   ✅ Image saved → {img_file}\n")
    return img_file

# ─────────────────────────────────────────
# STEP C: Process image — DIP pipeline
# ─────────────────────────────────────────
def process_image(img_file):
    print("🔬 Processing image — DIP pipeline...")

    with rasterio.open(img_file) as src:
        B2        = src.read(1).astype(np.float32)
        B3        = src.read(2).astype(np.float32)
        B4        = src.read(3).astype(np.float32)
        B8        = src.read(4).astype(np.float32)
        transform = src.transform
        profile   = src.profile

    print(f"   Image size : {B4.shape[1]} x {B4.shape[0]} pixels")

    # ── Compute NDVI ──
    denom_ndvi              = B8 + B4
    denom_ndvi[denom_ndvi == 0] = 1e-10
    ndvi                    = (B8 - B4) / denom_ndvi
    ndvi[B4 <= 0]           = np.nan
    ndvi[B8 <= 0]           = np.nan
    ndvi                    = np.clip(ndvi, -1, 1)
    print(f"   NDVI range : {np.nanmin(ndvi):.3f} → "
          f"{np.nanmax(ndvi):.3f}  "
          f"mean={np.nanmean(ndvi):.3f}")

    # ── Compute EVI ──
    denom_evi               = B8 + 6*B4 - 7.5*B2 + 1
    denom_evi[denom_evi == 0] = 1e-10
    evi                     = 2.5 * (B8 - B4) / denom_evi
    evi[B4 <= 0]            = np.nan
    evi[B8 <= 0]            = np.nan
    evi                     = np.clip(evi, -1, 1)
    print(f"   EVI range  : {np.nanmin(evi):.3f} → "
          f"{np.nanmax(evi):.3f}  "
          f"mean={np.nanmean(evi):.3f}\n")

    return B2, B3, B4, B8, ndvi, evi, transform, profile

# ─────────────────────────────────────────
# STEP D: Build feature matrix from image
# ─────────────────────────────────────────
def build_features(B2, B3, B4, B8, ndvi, evi, season):
    print("⚙️  Building feature matrix from image pixels...")

    rows_list = []
    height, width = B4.shape

    for row in range(height):
        for col in range(width):
            b4 = B4[row, col]
            b8 = B8[row, col]
            b2 = B2[row, col]
            b3 = B3[row, col]
            nv = ndvi[row, col]
            ev = evi[row, col]

            if b4 <= 0 or b8 <= 0 or np.isnan(nv) or np.isnan(ev):
                continue

            rows_list.append({
                "row"             : row,
                "col"             : col,
                "B2"              : float(b2),
                "B3"              : float(b3),
                "B4"              : float(b4),
                "B8"              : float(b8),
                "NDVI"            : float(nv),
                "EVI"             : float(ev),
                "NIR_Red_ratio"   : float(b8 / (b4 + 1e-10)),
                "Green_Red_ratio" : float(b3 / (b4 + 1e-10)),
                "veg_score"       : float((nv + ev) / 2),
                "SAVI"            : float(1.5*(b8-b4)/(b8+b4+0.5)),
                "season_encoded"  : 1 if season == "kharif" else 0,
            })

    df = pd.DataFrame(rows_list)
    print(f"   Valid pixels : {len(df):,}\n")
    return df

# ─────────────────────────────────────────
# STEP E: Run ML predictions
# ─────────────────────────────────────────
def run_predictions(df):
    print("🤖 Running ML model predictions...")

    lr_model  = joblib.load(f"{MODEL_DIR}/linear_regression.pkl")
    rf_model  = joblib.load(f"{MODEL_DIR}/random_forest.pkl")
    svm_model = joblib.load(f"{MODEL_DIR}/svm_classifier.pkl")

    feature_cols = [
        "B2", "B3", "B4", "B8",
        "NDVI", "EVI",
        "NIR_Red_ratio", "Green_Red_ratio",
        "veg_score", "SAVI",
        "season_encoded"
    ]
    X = df[feature_cols]

    # Yield predictions
    df["yield_lr"]  = lr_model.predict(X).clip(min=500)
    df["yield_rf"]  = rf_model.predict(X).clip(min=500)

    # Health class prediction (SVM on sample)
    sample_size     = min(10000, len(df))
    idx             = np.random.RandomState(42).choice(
        len(df), sample_size, replace=False
    )
    df["health_pred"] = -1
    df.iloc[idx, df.columns.get_loc("health_pred")] = (
        svm_model.predict(X.iloc[idx])
    )

    # Rule-based for remaining pixels
    mask = df["health_pred"] == -1
    df.loc[mask & (df["NDVI"] < 0.0),  "health_pred"] = 0
    df.loc[mask & (df["NDVI"] < 0.2),  "health_pred"] = 1
    df.loc[mask & (df["NDVI"] < 0.3),  "health_pred"] = 2
    df.loc[mask & (df["NDVI"] < 0.4),  "health_pred"] = 3
    df.loc[mask & (df["NDVI"] < 0.6),  "health_pred"] = 4
    df.loc[mask & (df["NDVI"] >= 0.6), "health_pred"] = 5

    print(f"   ✅ Yield (LR)  : mean {df['yield_lr'].mean():.0f} kg/ha")
    print(f"   ✅ Yield (RF)  : mean {df['yield_rf'].mean():.0f} kg/ha")
    print(f"   ✅ Health class: predicted for all pixels\n")

    return df

# ─────────────────────────────────────────
# STEP F: Generate output report + maps
# ─────────────────────────────────────────
def generate_output(df, B2, B3, B4, B8, ndvi, evi, season):
    print("📊 Generating output report and maps...")

    colors_vi = [
        (0.00, "#d73027"), (0.25, "#f46d43"),
        (0.40, "#fee08b"), (0.55, "#a8d08d"),
        (0.75, "#1a9641"), (1.00, "#006837"),
    ]
    cmap_vi = mcolors.LinearSegmentedColormap.from_list(
        "vi", [(v, c) for v, c in colors_vi]
    )

    class_colors = [CLASSES[i][1] for i in range(6)]
    cmap_health  = mcolors.ListedColormap(class_colors)
    bounds       = [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
    norm_health  = mcolors.BoundaryNorm(bounds, cmap_health.N)

    # Rebuild health image matrix
    height, width = B4.shape
    health_img    = np.full((height, width), -1, dtype=np.float32)
    yield_img_rf  = np.full((height, width), np.nan, dtype=np.float32)

    for _, row in df.iterrows():
        r, c = int(row["row"]), int(row["col"])
        if 0 <= r < height and 0 <= c < width:
            health_img[r, c]   = row["health_pred"]
            yield_img_rf[r, c] = row["yield_rf"]

    health_masked = np.ma.masked_where(health_img == -1, health_img)
    yield_masked  = np.ma.masked_invalid(yield_img_rf)

    fig, axes = plt.subplots(2, 3, figsize=(20, 13))
    fig.suptitle(
        f"Crop Health Prediction Report\n"
        f"Season: {season.upper()} | 10m resolution | "
        f"Ongole Zone, Prakasam District",
        fontsize=14, fontweight="bold"
    )

    # ── True Color RGB ──
    rgb = np.dstack([B4, B3, B2])
    rgb = np.clip(
        (rgb - np.nanpercentile(rgb, 2)) /
        (np.nanpercentile(rgb, 98) - np.nanpercentile(rgb, 2) + 1e-10),
        0, 1
    )
    axes[0, 0].imshow(np.clip(rgb * 3.5, 0, 1))
    axes[0, 0].set_title("Input Satellite Image\n(True Color RGB)",
                          fontweight="bold")
    axes[0, 0].axis("off")

    # ── NDVI map ──
    im1 = axes[0, 1].imshow(ndvi, cmap=cmap_vi,
                              vmin=-0.1, vmax=0.8)
    axes[0, 1].set_title("NDVI Map\n(Red=stressed → Green=healthy)",
                          fontweight="bold")
    axes[0, 1].axis("off")
    plt.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)

    # ── EVI map ──
    im2 = axes[0, 2].imshow(evi, cmap=cmap_vi,
                              vmin=-0.1, vmax=0.8)
    axes[0, 2].set_title("EVI Map\n(Enhanced vegetation index)",
                          fontweight="bold")
    axes[0, 2].axis("off")
    plt.colorbar(im2, ax=axes[0, 2], fraction=0.046, pad=0.04)

    # ── Health class map ──
    axes[1, 0].imshow(health_masked, cmap=cmap_health,
                       norm=norm_health, interpolation="nearest")
    axes[1, 0].set_title("Crop Health Classification\n(ML predicted)",
                          fontweight="bold")
    axes[1, 0].axis("off")
    patches = [
        mpatches.Patch(color=CLASSES[i][1],
                       label=f"{CLASSES[i][0]}")
        for i in range(6)
    ]
    axes[1, 0].legend(handles=patches, loc="lower left",
                       fontsize=7, framealpha=0.9)

    # ── Yield prediction map ──
    im4 = axes[1, 1].imshow(yield_masked, cmap="YlGn",
                              vmin=500, vmax=5000)
    axes[1, 1].set_title("Predicted Yield Map\n(Random Forest kg/ha)",
                          fontweight="bold")
    axes[1, 1].axis("off")
    plt.colorbar(im4, ax=axes[1, 1], fraction=0.046, pad=0.04,
                 label="kg/hectare")

    # ── Summary stats ──
    axes[1, 2].axis("off")
    summary = (
        f"PREDICTION SUMMARY\n"
        f"{'─'*30}\n\n"
        f"📍 Location  : Ongole Zone\n"
        f"🌱 Season    : {season.upper()}\n"
        f"📐 Pixels    : {len(df):,}\n\n"
        f"{'─'*30}\n"
        f"VEGETATION INDICES\n"
        f"{'─'*30}\n"
        f"NDVI mean   : {df['NDVI'].mean():.3f}\n"
        f"EVI  mean   : {df['EVI'].mean():.3f}\n\n"
        f"{'─'*30}\n"
        f"YIELD PREDICTION\n"
        f"{'─'*30}\n"
        f"Linear Reg  : {df['yield_lr'].mean():.0f} kg/ha\n"
        f"Random Forest: {df['yield_rf'].mean():.0f} kg/ha\n"
        f"Min yield   : {df['yield_rf'].min():.0f} kg/ha\n"
        f"Max yield   : {df['yield_rf'].max():.0f} kg/ha\n\n"
        f"{'─'*30}\n"
        f"HEALTH ZONES\n"
        f"{'─'*30}\n"
    )
    total = len(df)
    for cls in range(6):
        count = (df["health_pred"] == cls).sum()
        pct   = count / total * 100
        summary += f"{CLASSES[cls][0]:<20}: {pct:.1f}%\n"

    # Overall verdict
    healthy_pct = (df["health_pred"] >= 4).sum() / total * 100
    if   healthy_pct > 50: verdict = "🟢 OVERALL: GOOD"
    elif healthy_pct > 25: verdict = "🟡 OVERALL: MODERATE"
    else:                  verdict = "🔴 OVERALL: STRESSED"

    summary += f"\n{'─'*30}\n{verdict}\n"

    axes[1, 2].text(0.05, 0.95, summary,
                    transform=axes[1, 2].transAxes,
                    fontsize=9, verticalalignment="top",
                    fontfamily="monospace",
                    bbox=dict(boxstyle="round", facecolor="lightyellow",
                              alpha=0.8))

    plt.tight_layout()
    report_path = f"{OUTPUT_DIR}/prediction_report_{season}.png"
    plt.savefig(report_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   ✅ Report saved → {report_path}\n")

    return report_path

# ─────────────────────────────────────────
# STEP G: Print final summary to terminal
# ─────────────────────────────────────────
def print_final_summary(df, season, report_path):
    total       = len(df)
    healthy_pct = (df["health_pred"] >= 4).sum() / total * 100

    print("=" * 52)
    print("  🌾 FINAL PREDICTION REPORT")
    print("=" * 52)
    print(f"  Season       : {season.upper()}")
    print(f"  Total pixels : {total:,}")
    print(f"\n  YIELD ESTIMATES:")
    print(f"  Linear Reg   : {df['yield_lr'].mean():.0f} kg/ha")
    print(f"  Random Forest: {df['yield_rf'].mean():.0f} kg/ha")
    print(f"\n  VEGETATION:")
    print(f"  NDVI mean    : {df['NDVI'].mean():.3f}")
    print(f"  EVI  mean    : {df['EVI'].mean():.3f}")
    print(f"\n  HEALTH ZONES:")
    for cls in range(6):
        count = (df["health_pred"] == cls).sum()
        pct   = count / total * 100
        bar   = "█" * int(pct / 3)
        print(f"  {CLASSES[cls][0]:<20}: {pct:5.1f}%  {bar}")

    if   healthy_pct > 50: verdict = "🟢 CROPS ARE HEALTHY"
    elif healthy_pct > 25: verdict = "🟡 MODERATE STRESS DETECTED"
    else:                  verdict = "🔴 HIGH STRESS — ACTION NEEDED"

    print(f"\n  {verdict}")
    print(f"\n  📄 Full report saved:")
    print(f"  {report_path}")
    print("=" * 52)

# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
if __name__ == "__main__":
    args = get_user_input()

    # Get image file
    if args.image and os.path.exists(args.image):
        img_file = args.image
    else:
        img_file = fetch_image_from_gee(
            args.lat, args.lon,
            args.start, args.end,
            args.season
        )

    # Full DIP + ML pipeline
    B2, B3, B4, B8, ndvi, evi, transform, profile = process_image(img_file)
    df = build_features(B2, B3, B4, B8, ndvi, evi, args.season)
    df = run_predictions(df)
    report_path = generate_output(
        df, B2, B3, B4, B8, ndvi, evi, args.season
    )
    print_final_summary(df, args.season, report_path)