"""
backend.py — All processing logic for Smart Agriculture App
Handles: GEE init, model loading, image fetching,
         DIP pipeline, feature engineering, predictions
"""

import numpy as np
import pandas as pd
import rasterio
import joblib
import ee
import geemap
import os
import tempfile
import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches

# ─────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────
PROJECT_ID = "dip-project-01"
MODEL_DIR  = "models"
BANDS      = ["B2", "B3", "B4", "B8"]
SCALE      = 10

CLASSES = {
    0: ("Water / Non-crop",   "#2166ac"),
    1: ("Bare soil",          "#d9b99b"),
    2: ("Severely stressed",  "#d73027"),
    3: ("Stressed",           "#f46d43"),
    4: ("Moderate health",    "#a8d08d"),
    5: ("Healthy crops",      "#1a9641"),
}

FEATURE_COLS = [
    "B2", "B3", "B4", "B8",
    "NDVI", "EVI",
    "NIR_Red_ratio", "Green_Red_ratio",
    "veg_score", "SAVI", "season_encoded"
]


# ─────────────────────────────────────────
# GEE INIT
# ─────────────────────────────────────────
def init_gee():
    """Initialize Google Earth Engine."""
    ee.Initialize(project=PROJECT_ID)
    return True


# ─────────────────────────────────────────
# LOAD MODELS
# ─────────────────────────────────────────
def load_models():
    """Load pre-trained ML models from disk."""
    lr  = joblib.load(f"{MODEL_DIR}/linear_regression.pkl")
    rf  = joblib.load(f"{MODEL_DIR}/random_forest.pkl")
    svm = joblib.load(f"{MODEL_DIR}/svm_classifier.pkl")
    return lr, rf, svm


# ─────────────────────────────────────────
# FETCH IMAGE FROM GEE
# ─────────────────────────────────────────
def fetch_image(coords, start_date, end_date, season):
    """
    Fetch Sentinel-2 median composite from GEE for given polygon.
    Returns (tif_filepath, scene_count).
    """
    region = ee.Geometry.Polygon([coords])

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
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
        .map(mask_clouds)
        .select(BANDS)
    )

    count = collection.size().getInfo()
    if count == 0:
        return None, 0

    image = (collection
             .median()
             .updateMask(crop_mask)
             .clip(region))

    tmp = tempfile.NamedTemporaryFile(suffix=".tif", delete=False)
    geemap.ee_export_image(
        image,
        filename      = tmp.name,
        scale         = SCALE,
        region        = region,
        file_per_band = False,
        timeout       = 300
    )
    return tmp.name, count


# ─────────────────────────────────────────
# PROCESS UPLOADED TIF / BAND IMAGES
# ─────────────────────────────────────────
def process_tif_upload(tif_path):
    """
    Process a user-uploaded multi-band GeoTIFF.
    Expects bands in order: B2, B3, B4, B8.
    Returns (B2, B3, B4, B8, ndvi, evi, transform).
    """
    return process_image(tif_path)


def process_band_uploads(b2_path, b3_path, b4_path, b8_path):
    """
    Process four individual single-band images (any rasterio-readable format).
    Returns (B2, B3, B4, B8, ndvi, evi, transform).
    """
    def read_band(path):
        with rasterio.open(path) as src:
            return src.read(1).astype(np.float32), src.transform

    B2, transform = read_band(b2_path)
    B3, _         = read_band(b3_path)
    B4, _         = read_band(b4_path)
    B8, _         = read_band(b8_path)

    # Normalise if values look like DN (>2 typically means raw DN not 0-1)
    for arr in [B2, B3, B4, B8]:
        if arr.max() > 2:
            arr /= 10000.0

    ndvi, evi = compute_indices(B2, B3, B4, B8)
    return B2, B3, B4, B8, ndvi, evi, transform


# ─────────────────────────────────────────
# DIP PIPELINE
# ─────────────────────────────────────────
def process_image(img_file):
    """Read a 4-band GeoTIFF and compute NDVI + EVI."""
    with rasterio.open(img_file) as src:
        B2        = src.read(1).astype(np.float32)
        B3        = src.read(2).astype(np.float32)
        B4        = src.read(3).astype(np.float32)
        B8        = src.read(4).astype(np.float32)
        transform = src.transform

    ndvi, evi = compute_indices(B2, B3, B4, B8)
    return B2, B3, B4, B8, ndvi, evi, transform


def compute_indices(B2, B3, B4, B8):
    """Compute NDVI and EVI from band arrays."""
    # NDVI
    denom_ndvi              = B8 + B4
    denom_ndvi[denom_ndvi == 0] = 1e-10
    ndvi                    = (B8 - B4) / denom_ndvi
    ndvi[B4 <= 0]           = np.nan
    ndvi[B8 <= 0]           = np.nan
    ndvi                    = np.clip(ndvi, -1, 1)

    # EVI
    denom_evi               = B8 + 6 * B4 - 7.5 * B2 + 1
    denom_evi[denom_evi == 0] = 1e-10
    evi                     = 2.5 * (B8 - B4) / denom_evi
    evi[B4 <= 0]            = np.nan
    evi[B8 <= 0]            = np.nan
    evi                     = np.clip(evi, -1, 1)

    return ndvi, evi


# ─────────────────────────────────────────
# FEATURE ENGINEERING
# ─────────────────────────────────────────
def build_features(B2, B3, B4, B8, ndvi, evi, season):
    """Convert pixel arrays to a flat feature DataFrame."""
    rows_list = []
    height, width = B4.shape

    season_encoded = 1 if season == "kharif" else 0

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
                "SAVI"            : float(1.5 * (b8 - b4) / (b8 + b4 + 0.5)),
                "season_encoded"  : season_encoded,
            })

    return pd.DataFrame(rows_list)


# ─────────────────────────────────────────
# ML PREDICTIONS
# ─────────────────────────────────────────
def run_predictions(df, lr, rf, svm):
    """Run yield regression and health classification."""
    X = df[FEATURE_COLS]

    df["yield_lr"] = lr.predict(X).clip(min=500)
    df["yield_rf"] = rf.predict(X).clip(min=500)

    sample_size = min(10000, len(df))
    idx = np.random.RandomState(42).choice(len(df), sample_size, replace=False)
    df["health_pred"] = -1
    df.iloc[idx, df.columns.get_loc("health_pred")] = svm.predict(X.iloc[idx])

    # Rule-based fill for remaining pixels
    mask = df["health_pred"] == -1
    df.loc[mask & (df["NDVI"] <  0.0), "health_pred"] = 0
    df.loc[mask & (df["NDVI"] <  0.2), "health_pred"] = 1
    df.loc[mask & (df["NDVI"] <  0.3), "health_pred"] = 2
    df.loc[mask & (df["NDVI"] <  0.4), "health_pred"] = 3
    df.loc[mask & (df["NDVI"] <  0.6), "health_pred"] = 4
    df.loc[mask & (df["NDVI"] >= 0.6), "health_pred"] = 5

    return df


# ─────────────────────────────────────────
# BUILD SPATIAL IMAGES FROM DF
# ─────────────────────────────────────────
def build_spatial_images(df, shape):
    """Reconstruct 2-D health and yield images from flat DataFrame."""
    height, width = shape
    health_img = np.full((height, width), -1, dtype=np.float32)
    yield_img  = np.full((height, width), np.nan, dtype=np.float32)

    for _, row in df.iterrows():
        r, c = int(row["row"]), int(row["col"])
        if 0 <= r < height and 0 <= c < width:
            health_img[r, c] = row["health_pred"]
            yield_img[r, c]  = row["yield_rf"]

    return health_img, yield_img


# ─────────────────────────────────────────
# SUMMARY STATISTICS
# ─────────────────────────────────────────
def compute_summary(df):
    """Return a dict of summary statistics for the UI."""
    total        = len(df)
    healthy_pct  = (df["health_pred"] >= 4).sum() / total * 100
    stressed_pct = (df["health_pred"] <= 2).sum() / total * 100
    ndvi_mean    = df["NDVI"].mean()

    if   healthy_pct > 50: status = "GOOD"
    elif healthy_pct > 25: status = "MODERATE"
    else:                  status = "STRESSED"

    class_breakdown = []
    for cls in range(6):
        count = (df["health_pred"] == cls).sum()
        pct   = count / total * 100
        class_breakdown.append({
            "id"      : cls,
            "label"   : CLASSES[cls][0],
            "color"   : CLASSES[cls][1],
            "pixels"  : int(count),
            "pct"     : round(pct, 1),
        })

    return {
        "status"         : status,
        "ndvi_mean"      : round(float(ndvi_mean), 3),
        "evi_mean"       : round(float(df["EVI"].mean()), 3),
        "yield_lr"       : round(float(df["yield_lr"].mean()), 0),
        "yield_rf"       : round(float(df["yield_rf"].mean()), 0),
        "yield_min"      : round(float(df["yield_rf"].min()), 0),
        "yield_max"      : round(float(df["yield_rf"].max()), 0),
        "valid_pixels"   : total,
        "healthy_pct"    : round(healthy_pct, 1),
        "stressed_pct"   : round(stressed_pct, 1),
        "class_breakdown": class_breakdown,
    }


# ─────────────────────────────────────────
# FIGURE GENERATORS
# ─────────────────────────────────────────
VI_COLORS = [
    (0.00, "#d73027"), (0.25, "#f46d43"),
    (0.40, "#fee08b"), (0.55, "#a8d08d"),
    (0.75, "#1a9641"), (1.00, "#006837"),
]
CMAP_VI = mcolors.LinearSegmentedColormap.from_list(
    "vi", [(v, c) for v, c in VI_COLORS]
)


def _fig_to_buf(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def stretch_rgb(B4, B3, B2):
    """Per-channel percentile stretch for true-colour display."""
    rgb       = np.dstack([B4, B3, B2])
    stretched = np.zeros_like(rgb)
    for i in range(3):
        band  = rgb[:, :, i]
        valid = band[band > 0]
        if len(valid) == 0:
            continue
        p2  = np.nanpercentile(valid, 2)
        p98 = np.nanpercentile(valid, 98)
        stretched[:, :, i] = np.clip((band - p2) / (p98 - p2 + 1e-10), 0, 1)
    return stretched


def fig_rgb(B4, B3, B2):
    rgb = stretch_rgb(B4, B3, B2)
    fig, ax = plt.subplots(figsize=(5, 5))
    fig.patch.set_facecolor("white")
    ax.imshow(rgb)
    ax.set_title("True Colour Composite", fontweight="bold", fontsize=11)
    ax.axis("off")
    plt.tight_layout()
    return _fig_to_buf(fig)


def fig_index(title, arr, vmin, vmax, label):
    fig, ax = plt.subplots(figsize=(5, 5))
    fig.patch.set_facecolor("white")
    im = ax.imshow(arr, cmap=CMAP_VI, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontweight="bold", fontsize=11)
    ax.axis("off")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=label)
    plt.tight_layout()
    return _fig_to_buf(fig)


def fig_health(health_img):
    class_colors = [CLASSES[i][1] for i in range(6)]
    cmap   = mcolors.ListedColormap(class_colors)
    bounds = [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
    norm   = mcolors.BoundaryNorm(bounds, cmap.N)
    masked = np.ma.masked_where(health_img == -1, health_img)

    fig, ax = plt.subplots(figsize=(5, 5))
    fig.patch.set_facecolor("white")
    ax.imshow(masked, cmap=cmap, norm=norm, interpolation="nearest")
    ax.set_title("Crop Health Classification", fontweight="bold", fontsize=11)
    ax.axis("off")
    patches = [
        mpatches.Patch(color=CLASSES[i][1], label=CLASSES[i][0])
        for i in range(6)
    ]
    ax.legend(handles=patches, loc="lower left", fontsize=7, framealpha=0.9)
    plt.tight_layout()
    return _fig_to_buf(fig)


def fig_yield(yield_img):
    return fig_index(
        "Predicted Yield (kg/ha)",
        np.ma.masked_invalid(yield_img),
        500, 5000, "kg/hectare"
    )


def fig_pie(df):
    sizes  = [(df["health_pred"] == i).sum() for i in range(6)]
    colors = [CLASSES[i][1] for i in range(6)]
    labels = [f"C{i}" for i in range(6)]

    fig, ax = plt.subplots(figsize=(5, 4))
    fig.patch.set_facecolor("white")
    ax.pie(sizes, labels=labels, colors=colors,
           autopct="%1.1f%%", startangle=90, pctdistance=0.8)
    patches = [
        mpatches.Patch(color=CLASSES[i][1], label=CLASSES[i][0])
        for i in range(6)
    ]
    ax.legend(handles=patches, loc="lower center",
              fontsize=7, bbox_to_anchor=(0.5, -0.25), ncol=2)
    ax.set_title("Health Zone Breakdown", fontweight="bold")
    plt.tight_layout()
    return _fig_to_buf(fig)