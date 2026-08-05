"""
Precision & Smart Agriculture — Streamlit Web App
User enters field polygon coordinates → gets full crop analysis
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import rasterio
import joblib
import ee
import geemap
import os
import io
import tempfile
from PIL import Image

# ─────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(
    page_title = "Smart Agriculture — Crop Health Monitor",
    page_icon  = "🌾",
    layout     = "wide"
)

# ─────────────────────────────────────────
# CONFIG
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

# ─────────────────────────────────────────
# GEE INIT (cached)
# ─────────────────────────────────────────
@st.cache_resource
def init_gee():
    ee.Initialize(project=PROJECT_ID)
    return True

# ─────────────────────────────────────────
# LOAD MODELS (cached)
# ─────────────────────────────────────────
@st.cache_resource
def load_models():
    lr  = joblib.load(f"{MODEL_DIR}/linear_regression.pkl")
    rf  = joblib.load(f"{MODEL_DIR}/random_forest.pkl")
    svm = joblib.load(f"{MODEL_DIR}/svm_classifier.pkl")
    return lr, rf, svm

# ─────────────────────────────────────────
# FETCH IMAGE FROM GEE
# ─────────────────────────────────────────
def fetch_image(coords, start_date, end_date, season):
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

    # Save to temp file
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
# PROCESS IMAGE — DIP PIPELINE
# ─────────────────────────────────────────
def process_image(img_file):
    with rasterio.open(img_file) as src:
        B2        = src.read(1).astype(np.float32)
        B3        = src.read(2).astype(np.float32)
        B4        = src.read(3).astype(np.float32)
        B8        = src.read(4).astype(np.float32)
        transform = src.transform

    # NDVI
    denom_ndvi              = B8 + B4
    denom_ndvi[denom_ndvi == 0] = 1e-10
    ndvi                    = (B8 - B4) / denom_ndvi
    ndvi[B4 <= 0]           = np.nan
    ndvi[B8 <= 0]           = np.nan
    ndvi                    = np.clip(ndvi, -1, 1)

    # EVI
    denom_evi               = B8 + 6*B4 - 7.5*B2 + 1
    denom_evi[denom_evi == 0] = 1e-10
    evi                     = 2.5 * (B8 - B4) / denom_evi
    evi[B4 <= 0]            = np.nan
    evi[B8 <= 0]            = np.nan
    evi                     = np.clip(evi, -1, 1)

    return B2, B3, B4, B8, ndvi, evi, transform

# ─────────────────────────────────────────
# BUILD FEATURES
# ─────────────────────────────────────────
def build_features(B2, B3, B4, B8, ndvi, evi, season):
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

    return pd.DataFrame(rows_list)

# ─────────────────────────────────────────
# RUN PREDICTIONS
# ─────────────────────────────────────────
def run_predictions(df, lr, rf, svm):
    feature_cols = [
        "B2", "B3", "B4", "B8",
        "NDVI", "EVI",
        "NIR_Red_ratio", "Green_Red_ratio",
        "veg_score", "SAVI", "season_encoded"
    ]
    X = df[feature_cols]

    df["yield_lr"] = lr.predict(X).clip(min=500)
    df["yield_rf"] = rf.predict(X).clip(min=500)

    # SVM on sample
    sample_size = min(10000, len(df))
    idx = np.random.RandomState(42).choice(
        len(df), sample_size, replace=False
    )
    df["health_pred"] = -1
    df.iloc[idx, df.columns.get_loc("health_pred")] = (
        svm.predict(X.iloc[idx])
    )

    # Rule-based for rest
    mask = df["health_pred"] == -1
    df.loc[mask & (df["NDVI"] <  0.0),  "health_pred"] = 0
    df.loc[mask & (df["NDVI"] <  0.2),  "health_pred"] = 1
    df.loc[mask & (df["NDVI"] <  0.3),  "health_pred"] = 2
    df.loc[mask & (df["NDVI"] <  0.4),  "health_pred"] = 3
    df.loc[mask & (df["NDVI"] <  0.6),  "health_pred"] = 4
    df.loc[mask & (df["NDVI"] >= 0.6),  "health_pred"] = 5

    return df

# ─────────────────────────────────────────
# CORRECT RGB STRETCH
# ─────────────────────────────────────────
def stretch_rgb(B4, B3, B2):
    """Per-channel stretch — fixes yellow/orange problem"""
    rgb       = np.dstack([B4, B3, B2])
    stretched = np.zeros_like(rgb)
    for i in range(3):
        band  = rgb[:, :, i]
        valid = band[band > 0]
        if len(valid) == 0:
            continue
        p2  = np.nanpercentile(valid, 2)
        p98 = np.nanpercentile(valid, 98)
        stretched[:, :, i] = np.clip(
            (band - p2) / (p98 - p2 + 1e-10), 0, 1
        )
    return stretched

# ─────────────────────────────────────────
# GENERATE ALL FIGURES
# ─────────────────────────────────────────
def make_figure(title, img_array, cmap,
                vmin=None, vmax=None,
                colorbar_label=None):
    fig, ax = plt.subplots(figsize=(5, 5))
    fig.patch.set_facecolor("white")
    if vmin is not None:
        im = ax.imshow(img_array, cmap=cmap,
                       vmin=vmin, vmax=vmax)
    else:
        im = ax.imshow(img_array, cmap=cmap)
    ax.set_title(title, fontweight="bold", fontsize=11)
    ax.axis("off")
    if colorbar_label:
        plt.colorbar(im, ax=ax, fraction=0.046,
                     pad=0.04, label=colorbar_label)
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=130,
                bbox_inches="tight")
    plt.close()
    buf.seek(0)
    return buf

def make_health_figure(health_img):
    class_colors = [CLASSES[i][1] for i in range(6)]
    cmap   = mcolors.ListedColormap(class_colors)
    bounds = [-0.5,0.5,1.5,2.5,3.5,4.5,5.5]
    norm   = mcolors.BoundaryNorm(bounds, cmap.N)
    masked = np.ma.masked_where(health_img == -1, health_img)

    fig, ax = plt.subplots(figsize=(5, 5))
    fig.patch.set_facecolor("white")
    ax.imshow(masked, cmap=cmap, norm=norm,
              interpolation="nearest")
    ax.set_title("Crop Health Classification",
                 fontweight="bold", fontsize=11)
    ax.axis("off")
    patches = [
        mpatches.Patch(color=CLASSES[i][1],
                       label=CLASSES[i][0])
        for i in range(6)
    ]
    ax.legend(handles=patches, loc="lower left",
              fontsize=7, framealpha=0.9)
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=130,
                bbox_inches="tight")
    plt.close()
    buf.seek(0)
    return buf

def make_rgb_figure(B4, B3, B2):
    rgb = stretch_rgb(B4, B3, B2)   # fixed RGB
    fig, ax = plt.subplots(figsize=(5, 5))
    fig.patch.set_facecolor("white")
    ax.imshow(rgb)
    ax.set_title("Satellite Image (True Color)",
                 fontweight="bold", fontsize=11)
    ax.axis("off")
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=130,
                bbox_inches="tight")
    plt.close()
    buf.seek(0)
    return buf

# ─────────────────────────────────────────
# MAIN STREAMLIT UI
# ─────────────────────────────────────────
def main():
    # ── Header ──
    st.title("🌾 Precision & Smart Agriculture")
    st.markdown(
        "**Crop Health Monitoring using Satellite Imagery + ML**  \n"
        "Ongole Zone, Prakasam District, Andhra Pradesh"
    )
    st.markdown("---")

    # ── Sidebar inputs ──
    st.sidebar.title("📍 Field Configuration")
    st.sidebar.markdown("### Enter your field corner coordinates")
    st.sidebar.markdown(
        "Enter all **4 corners** of your field as "
        "longitude, latitude pairs"
    )

    # Default — known farmland in Prakasam
    defaults = {
        "Corner 1 (Bottom-Left)" : (80.020, 15.420),
        "Corner 2 (Bottom-Right)": (80.060, 15.420),
        "Corner 3 (Top-Right)"   : (80.060, 15.460),
        "Corner 4 (Top-Left)"    : (80.020, 15.460),
    }

    coords = []
    for label, (def_lon, def_lat) in defaults.items():
        st.sidebar.markdown(f"**{label}**")
        col1, col2 = st.sidebar.columns(2)
        lon = col1.number_input(
            "Lon", value=def_lon,
            format="%.6f", key=f"lon_{label}"
        )
        lat = col2.number_input(
            "Lat", value=def_lat,
            format="%.6f", key=f"lat_{label}"
        )
        coords.append([lon, lat])

    # Close polygon
    coords.append(coords[0])

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🗓️ Season Settings")

    season = st.sidebar.selectbox(
        "Select Season",
        ["kharif", "dry"],
        index=0,
        format_func=lambda x: (
            "🌱 Kharif (Jul–Oct)" if x == "kharif"
            else "🌾 Dry (Jan–Apr)"
        )
    )

    if season == "kharif":
        start_date = st.sidebar.text_input(
            "Start date", "2024-08-01"
        )
        end_date   = st.sidebar.text_input(
            "End date",   "2024-10-15"
        )
    else:
        start_date = st.sidebar.text_input(
            "Start date", "2024-01-01"
        )
        end_date   = st.sidebar.text_input(
            "End date",   "2024-04-01"
        )

    st.sidebar.markdown("---")

    # ── Show entered coordinates ──
    st.markdown("### 📌 Your Field Polygon")
    coord_df = pd.DataFrame(
        coords[:-1],
        columns=["Longitude", "Latitude"],
        index=["Corner 1 (BL)", "Corner 2 (BR)",
               "Corner 3 (TR)", "Corner 4 (TL)"]
    )
    st.dataframe(coord_df, use_container_width=True)

    # ── Analyze button ──
    analyze = st.sidebar.button(
        "🔍 Analyze My Field",
        use_container_width=True,
        type="primary"
    )

    if not analyze:
        st.info(
            "👈 Enter your field corner coordinates "
            "in the sidebar and click **Analyze My Field**"
        )

        st.markdown("### 📖 How to use")
        st.markdown("""
        1. Enter the **4 corner coordinates** of your farm field
           in the sidebar (longitude and latitude)
        2. Select the **season** and **date range**
        3. Click **Analyze My Field**
        4. The system will:
           - Fetch real Sentinel-2 satellite imagery
           - Compute NDVI and EVI using Digital Image Processing
           - Classify crop health zones
           - Predict yield using ML models
           - Show full report in this window
        """)

        st.markdown("### 🗺️ How to find your coordinates")
        st.markdown("""
        - Open **Google Maps**
        - Right-click on corner of your field
        - Copy the coordinates shown
        - Enter them here
        - Longitude = second number, Latitude = first number
        """)
        return

    # ── Run analysis ──
    st.markdown("---")
    st.markdown("## 🔬 Analysis Results")

    # Initialize GEE and models
    with st.spinner("Initializing Earth Engine..."):
        init_gee()
        lr, rf, svm = load_models()

    # Fetch satellite image
    with st.spinner(
        "📡 Fetching Sentinel-2 satellite imagery "
        "(this takes 2–5 minutes)..."
    ):
        img_file, scene_count = fetch_image(
            coords, start_date, end_date, season
        )

    if img_file is None or not os.path.exists(img_file):
        st.error(
            "❌ No satellite images found for this "
            "location and date range. "
            "Try different dates or check coordinates."
        )
        return

    st.success(f"✅ Found {scene_count} satellite scenes. "
               f"Processing...")

    # Process image
    with st.spinner("🔬 Running DIP pipeline..."):
        B2, B3, B4, B8, ndvi, evi, transform = (
            process_image(img_file)
        )

    # Build features
    with st.spinner("⚙️  Building feature matrix..."):
        df = build_features(
            B2, B3, B4, B8, ndvi, evi, season
        )

    if len(df) == 0:
        st.error(
            "❌ No valid cropland pixels found. "
            "Try a different location."
        )
        return

    # Run predictions
    with st.spinner("🤖 Running ML predictions..."):
        df = run_predictions(df, lr, rf, svm)

    # Build health image
    height, width = B4.shape
    health_img    = np.full((height, width), -1,
                            dtype=np.float32)
    yield_img     = np.full((height, width), np.nan,
                            dtype=np.float32)
    for _, row in df.iterrows():
        r, c = int(row["row"]), int(row["col"])
        if 0 <= r < height and 0 <= c < width:
            health_img[r, c] = row["health_pred"]
            yield_img[r, c]  = row["yield_rf"]

    # ── METRICS ROW ──
    st.markdown("### 📊 Key Metrics")
    c1, c2, c3, c4, c5 = st.columns(5)

    healthy_pct = (df["health_pred"] >= 4).sum() / len(df) * 100
    stressed_pct = (df["health_pred"] <= 2).sum() / len(df) * 100

    if   healthy_pct > 50: status = "🟢 GOOD"
    elif healthy_pct > 25: status = "🟡 MODERATE"
    else:                  status = "🔴 STRESSED"

    c1.metric("Overall Status",  status)
    c2.metric("NDVI Mean",       f"{df['NDVI'].mean():.3f}")
    c3.metric("EVI Mean",        f"{df['EVI'].mean():.3f}")
    c4.metric("RF Yield",        f"{df['yield_rf'].mean():.0f} kg/ha")
    c5.metric("Valid Pixels",    f"{len(df):,}")

    st.markdown("---")

    # ── MAPS ROW 1 ──
    st.markdown("### 🗺️ Satellite & Vegetation Maps")
    col1, col2, col3 = st.columns(3)

    colors_vi = [
        (0.00, "#d73027"), (0.25, "#f46d43"),
        (0.40, "#fee08b"), (0.55, "#a8d08d"),
        (0.75, "#1a9641"), (1.00, "#006837"),
    ]
    cmap_vi = mcolors.LinearSegmentedColormap.from_list(
        "vi", [(v, c) for v, c in colors_vi]
    )

    with col1:
        st.image(
            make_rgb_figure(B4, B3, B2),
            caption="True Color Satellite Image",
            use_container_width=True
        )

    with col2:
        st.image(
            make_figure(
                "NDVI Map\n(Red=stressed → Green=healthy)",
                ndvi, cmap_vi, -0.1, 0.8, "NDVI value"
            ),
            caption="NDVI — Normalized Difference Vegetation Index",
            use_container_width=True
        )

    with col3:
        st.image(
            make_figure(
                "EVI Map\n(Enhanced Vegetation Index)",
                evi, cmap_vi, -0.1, 0.8, "EVI value"
            ),
            caption="EVI — Enhanced Vegetation Index",
            use_container_width=True
        )

    # ── MAPS ROW 2 ──
    st.markdown("### 🌾 Crop Health & Yield Maps")
    col4, col5 = st.columns(2)

    with col4:
        st.image(
            make_health_figure(health_img),
            caption="Crop Health Classification (ML predicted)",
            use_container_width=True
        )

    with col5:
        st.image(
            make_figure(
                "Predicted Yield Map (kg/ha)",
                np.ma.masked_invalid(yield_img),
                "YlGn", 500, 5000, "kg/hectare"
            ),
            caption="Random Forest Yield Prediction",
            use_container_width=True
        )

    # ── HEALTH DISTRIBUTION ──
    st.markdown("---")
    st.markdown("### 📈 Health Zone Distribution")

    total       = len(df)
    class_data  = []
    for cls in range(6):
        count = (df["health_pred"] == cls).sum()
        pct   = count / total * 100
        class_data.append({
            "Class"    : f"C{cls}: {CLASSES[cls][0]}",
            "Pixels"   : count,
            "Coverage" : f"{pct:.1f}%",
            "Color"    : CLASSES[cls][1]
        })

    class_df = pd.DataFrame(class_data)

    # Progress bars for each class
    col_a, col_b = st.columns(2)
    with col_a:
        for _, row in class_df.iterrows():
            pct_val = float(row["Coverage"].replace("%", ""))
            st.markdown(f"**{row['Class']}** — {row['Coverage']}")
            st.progress(pct_val / 100)

    with col_b:
        # Pie chart
        fig_pie, ax_pie = plt.subplots(figsize=(5, 4))
        fig_pie.patch.set_facecolor("white")
        sizes  = [
            (df["health_pred"] == i).sum()
            for i in range(6)
        ]
        colors = [CLASSES[i][1] for i in range(6)]
        labels = [f"C{i}" for i in range(6)]
        ax_pie.pie(
            sizes, labels=labels,
            colors=colors, autopct="%1.1f%%",
            startangle=90, pctdistance=0.8
        )
        patches = [
            mpatches.Patch(
                color=CLASSES[i][1],
                label=CLASSES[i][0]
            )
            for i in range(6)
        ]
        ax_pie.legend(
            handles=patches,
            loc="lower center",
            fontsize=7,
            bbox_to_anchor=(0.5, -0.25),
            ncol=2
        )
        ax_pie.set_title("Health Zone Breakdown",
                          fontweight="bold")
        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=130,
                    bbox_inches="tight")
        plt.close()
        buf.seek(0)
        st.image(buf, use_container_width=True)

    # ── YIELD SUMMARY ──
    st.markdown("---")
    st.markdown("### 🌾 Yield Prediction Summary")

    y1, y2, y3, y4 = st.columns(4)
    y1.metric("Linear Regression",
              f"{df['yield_lr'].mean():.0f} kg/ha")
    y2.metric("Random Forest",
              f"{df['yield_rf'].mean():.0f} kg/ha")
    y3.metric("Min Yield",
              f"{df['yield_rf'].min():.0f} kg/ha")
    y4.metric("Max Yield",
              f"{df['yield_rf'].max():.0f} kg/ha")

    # ── RECOMMENDATIONS ──
    st.markdown("---")
    st.markdown("### 💡 Recommendations")

    stressed_pct = (
        (df["health_pred"] <= 3).sum() / total * 100
    )
    healthy_pct = (
        (df["health_pred"] >= 4).sum() / total * 100
    )
    ndvi_mean   = df["NDVI"].mean()

    if ndvi_mean < 0.2:
        st.error(
            "🔴 **Critical stress detected.** "
            "Immediate irrigation and nutrient "
            "management required."
        )
    elif ndvi_mean < 0.4:
        st.warning(
            "🟡 **Moderate stress detected.** "
            "Check water availability and consider "
            "foliar nutrient application."
        )
    else:
        st.success(
            "🟢 **Crops are healthy.** "
            "Continue current management practices."
        )

    if stressed_pct > 50:
        st.warning(
            f"⚠️ {stressed_pct:.1f}% of your field "
            f"shows stress. Consider zone-wise "
            f"irrigation management."
        )
    if healthy_pct > 50:
        st.success(
            f"✅ {healthy_pct:.1f}% of your field "
            f"is healthy or moderate. "
            f"Good crop establishment."
        )

    # ── FOOTER ──
    st.markdown("---")
    st.markdown(
        "**Precision & Smart Agriculture System** | "
        "Powered by Sentinel-2 + Google Earth Engine "
        "+ Scikit-learn  \n"
        "SRM University AP | DIP Project"
    )

# ─────────────────────────────────────────
# RUN
# ─────────────────────────────────────────
if __name__ == "__main__":
    main()