"""
app.py — UI layer for Smart Agriculture Platform
All backend logic lives in backend.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import tempfile
import os

import backend as bk

# ─────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(
    page_title="AgriSense — Precision Agriculture",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────
# GLOBAL CSS  —  light/mid/dark green palette
# ─────────────────────────────────────────
st.markdown("""
<style>
/* ── Google Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&display=swap');

/* ── Root palette ── */
:root {
    --g0: #f0f7f0;   /* lightest green tint bg */
    --g1: #c8e6c9;   /* light green */
    --g2: #66bb6a;   /* mid green */
    --g3: #2e7d32;   /* dark green */
    --g4: #1b5e20;   /* deepest green */
    --ink: #1a2e1a;
    --muted: #4a6741;
    --white: #ffffff;
    --card: #fafdfa;
    --border: #b9d9ba;
    --shadow: 0 2px 16px rgba(46,125,50,0.10);
    --radius: 12px;
}

/* ── Base reset ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--g0) !important;
    color: var(--ink) !important;
}

/* ── Hide default Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 0 !important; max-width: 1200px; }
section[data-testid="stSidebar"] { display: none; }

/* ── NAV BAR ── */
.nav-bar {
    position: sticky;
    top: 0;
    z-index: 999;
    background: var(--g4);
    display: flex;
    align-items: center;
    padding: 0 2.5rem;
    height: 60px;
    gap: 2rem;
    box-shadow: 0 2px 12px rgba(0,0,0,0.18);
    margin-bottom: 0;
    opacity:0; height:0; overflow:hidden
}
.nav-brand {
    font-family: 'DM Serif Display', serif;
    font-size: 1.35rem;
    color: var(--g1);
    letter-spacing: 0.02em;
    margin-right: auto;
    white-space: nowrap;
}
.nav-link {
    font-size: 0.88rem;
    font-weight: 500;
    color: rgba(200,230,201,0.75);
    text-decoration: none;
    padding: 0.3rem 0.75rem;
    border-radius: 6px;
    cursor: pointer;
    transition: all 0.18s;
    white-space: nowrap;
}
.nav-link:hover   { color: var(--white); background: rgba(255,255,255,0.10); }
.nav-link.active  { color: var(--white); background: var(--g3); }

/* ── PAGE HERO ── */
.page-hero {
    background: linear-gradient(135deg, var(--g4) 0%, var(--g3) 60%, var(--g2) 100%);
    padding: 3rem 2.5rem 2.5rem;
    margin-bottom: 2rem;
}
.page-hero h1 {
    font-family: 'DM Serif Display', serif;
    font-size: 2.4rem;
    color: var(--white);
    margin: 0 0 0.5rem;
    line-height: 1.15;
}
.page-hero p {
    color: var(--g1);
    font-size: 1rem;
    font-weight: 300;
    margin: 0;
    max-width: 600px;
}

/* ── CARDS ── */
.card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.5rem;
    box-shadow: var(--shadow);
    margin-bottom: 1.25rem;
}
.card-title {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 0.4rem;
}

/* ── METRIC TILES ── */
.metric-row {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 1rem;
    margin-bottom: 1.5rem;
}
.metric-tile {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.1rem 1rem;
    text-align: center;
    box-shadow: var(--shadow);
}
.metric-tile .val {
    font-family: 'DM Serif Display', serif;
    font-size: 1.65rem;
    color: var(--g3);
    line-height: 1.1;
}
.metric-tile .lbl {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--muted);
    margin-top: 0.3rem;
}

/* ── STATUS BADGE ── */
.status-badge {
    display: inline-block;
    padding: 0.35rem 1.1rem;
    border-radius: 99px;
    font-size: 0.85rem;
    font-weight: 600;
    letter-spacing: 0.04em;
}
.status-good     { background: #c8e6c9; color: #1b5e20; }
.status-moderate { background: #fff9c4; color: #f57f17; }
.status-stressed { background: #ffcdd2; color: #b71c1c; }

/* ── SECTION DIVIDER ── */
.section-head {
    font-family: 'DM Serif Display', serif;
    font-size: 1.4rem;
    color: var(--g4);
    border-left: 4px solid var(--g2);
    padding-left: 0.75rem;
    margin: 2rem 0 1rem;
}

/* ── PROGRESS BAR OVERRIDE ── */
.stProgress > div > div > div > div {
    background-color: var(--g2) !important;
}

/* ── BUTTONS ── */
.stButton > button {
    background: var(--g3) !important;
    color: var(--white) !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    padding: 0.6rem 1.8rem !important;
    letter-spacing: 0.03em !important;
    transition: background 0.18s !important;
}
.stButton > button:hover {
    background: var(--g4) !important;
}

/* ── INPUTS ── */
.stNumberInput input, .stTextInput input, .stSelectbox select {
    border-color: var(--border) !important;
    border-radius: 8px !important;
    background: var(--white) !important;
}
.stNumberInput input:focus, .stTextInput input:focus {
    border-color: var(--g2) !important;
    box-shadow: 0 0 0 2px rgba(102,187,106,0.25) !important;
}

/* ── FILE UPLOADER ── */
[data-testid="stFileUploader"] {
    border: 2px dashed var(--g2) !important;
    border-radius: var(--radius) !important;
    background: #f4faf4 !important;
    padding: 1rem !important;
}

/* ── TABS ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem;
    background: transparent !important;
    border-bottom: 2px solid var(--border);
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--muted) !important;
    font-weight: 500 !important;
    border-radius: 8px 8px 0 0 !important;
    padding: 0.5rem 1.25rem !important;
}
.stTabs [aria-selected="true"] {
    background: var(--g3) !important;
    color: var(--white) !important;
}

/* ── ALERTS ── */
.stAlert { border-radius: var(--radius) !important; }

/* ── DATA TABLE ── */
[data-testid="stDataFrame"] {
    border-radius: var(--radius) !important;
    overflow: hidden;
}

/* ── RECOMMENDATION BOX ── */
.rec-box {
    border-radius: var(--radius);
    padding: 1rem 1.25rem;
    margin-bottom: 0.75rem;
    font-size: 0.95rem;
    font-weight: 400;
    line-height: 1.5;
}
.rec-good     { background: #e8f5e9; border-left: 4px solid #2e7d32; color: #1b5e20; }
.rec-warn     { background: #fffde7; border-left: 4px solid #f9a825; color: #6d4c00; }
.rec-critical { background: #fce4ec; border-left: 4px solid #c62828; color: #7f0000; }

/* ── UPLOAD ZONE LABEL ── */
.upload-label {
    font-size: 0.8rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 0.3rem;
}

/* ── COORD TABLE ── */
.coord-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.9rem;
}
.coord-table th {
    background: var(--g3);
    color: var(--white);
    padding: 0.55rem 1rem;
    text-align: left;
    font-weight: 500;
    letter-spacing: 0.04em;
}
.coord-table td {
    padding: 0.5rem 1rem;
    border-bottom: 1px solid var(--border);
    color: var(--ink);
}
.coord-table tr:last-child td { border-bottom: none; }
.coord-table tr:nth-child(even) td { background: #f2faf2; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────
if "page" not in st.session_state:
    st.session_state.page = "dashboard"
if "results" not in st.session_state:
    st.session_state.results = None


# ─────────────────────────────────────────
# NAV BAR
# ─────────────────────────────────────────
def nav_bar():
    pages = [
        ("dashboard",  "Dashboard"),
        ("coordinate", "Coordinate Analysis"),
        ("upload",     "Upload Imagery"),
        ("results",    "Results"),
    ]
    active = st.session_state.page

    links_html = "".join(
        f'<span class="nav-link {"active" if p[0] == active else ""}" '
        f'onclick="void(0)">{p[1]}</span>'
        for p in pages
    )

    st.markdown(
        f'<div class="nav-bar">'
        f'<span class="nav-brand">AgriSense</span>'
        f'{links_html}'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Actual navigation via Streamlit columns + buttons (invisible but functional)
    cols = st.columns([3] + [1] * len(pages))
    for i, (page_id, label) in enumerate(pages):
        with cols[i + 1]:
            if st.button(label, key=f"nav_{page_id}",
                         help=f"Go to {label}",
                         use_container_width=True):
                st.session_state.page = page_id
                st.rerun()


# ─────────────────────────────────────────
# HELPER — render results
# ─────────────────────────────────────────
def render_results(res):
    """Shared results renderer used by both analysis pages."""
    df      = res["df"]
    B2      = res["B2"]
    B3      = res["B3"]
    B4      = res["B4"]
    B8      = res["B8"]
    ndvi    = res["ndvi"]
    evi     = res["evi"]
    h_img   = res["health_img"]
    y_img   = res["yield_img"]
    summary = res["summary"]

    # ── Status badge ──
    badge_cls = {
        "GOOD"    : "status-good",
        "MODERATE": "status-moderate",
        "STRESSED": "status-stressed",
    }.get(summary["status"], "status-good")

    st.markdown(
        f'<div style="margin-bottom:1.2rem">'
        f'<span class="status-badge {badge_cls}">'
        f'Field Status: {summary["status"]}'
        f'</span></div>',
        unsafe_allow_html=True,
    )

    # ── Key metrics ──
    st.markdown('<div class="metric-row">', unsafe_allow_html=True)
    tiles = [
        (f"{summary['ndvi_mean']}", "NDVI Mean"),
        (f"{summary['evi_mean']}",  "EVI Mean"),
        (f"{int(summary['yield_rf'])} kg/ha", "RF Yield"),
        (f"{summary['healthy_pct']}%",  "Healthy Area"),
        (f"{summary['valid_pixels']:,}", "Valid Pixels"),
    ]
    cols = st.columns(5)
    for col, (val, lbl) in zip(cols, tiles):
        with col:
            st.markdown(
                f'<div class="metric-tile">'
                f'<div class="val">{val}</div>'
                f'<div class="lbl">{lbl}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # ── Maps row 1 ──
    st.markdown('<div class="section-head">Satellite & Vegetation Maps</div>',
                unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.image(bk.fig_rgb(B4, B3, B2),
                 caption="True Colour", use_container_width=True)
    with c2:
        st.image(bk.fig_index("NDVI", ndvi, -0.1, 0.8, "NDVI value"),
                 caption="NDVI Map", use_container_width=True)
    with c3:
        st.image(bk.fig_index("EVI", evi, -0.1, 0.8, "EVI value"),
                 caption="EVI Map", use_container_width=True)

    # ── Maps row 2 ──
    st.markdown('<div class="section-head">Crop Health & Yield</div>',
                unsafe_allow_html=True)
    c4, c5 = st.columns(2)
    with c4:
        st.image(bk.fig_health(h_img),
                 caption="Health Classification", use_container_width=True)
    with c5:
        st.image(bk.fig_yield(y_img),
                 caption="Yield Prediction (RF)", use_container_width=True)

    # ── Health distribution ──
    st.markdown('<div class="section-head">Health Zone Distribution</div>',
                unsafe_allow_html=True)
    col_a, col_b = st.columns([1, 1])
    with col_a:
        for cls in summary["class_breakdown"]:
            st.markdown(
                f'<div style="margin-bottom:0.6rem">'
                f'<span style="font-weight:600;color:{cls["color"]}">'
                f'● </span>'
                f'<span style="font-size:0.88rem;font-weight:500">'
                f'{cls["label"]}</span>'
                f'<span style="float:right;font-size:0.85rem;color:var(--muted)">'
                f'{cls["pct"]}%</span></div>',
                unsafe_allow_html=True,
            )
            st.progress(cls["pct"] / 100)
    with col_b:
        st.image(bk.fig_pie(df), use_container_width=True)

    # ── Yield summary ──
    st.markdown('<div class="section-head">Yield Prediction Summary</div>',
                unsafe_allow_html=True)
    y1, y2, y3, y4 = st.columns(4)
    for col, (val, lbl) in zip(
        [y1, y2, y3, y4],
        [
            (f"{int(summary['yield_lr'])} kg/ha", "Linear Regression"),
            (f"{int(summary['yield_rf'])} kg/ha", "Random Forest"),
            (f"{int(summary['yield_min'])} kg/ha", "Min Yield"),
            (f"{int(summary['yield_max'])} kg/ha", "Max Yield"),
        ]
    ):
        with col:
            st.markdown(
                f'<div class="metric-tile">'
                f'<div class="val" style="font-size:1.3rem">{val}</div>'
                f'<div class="lbl">{lbl}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # ── Recommendations ──
    st.markdown('<div class="section-head">Recommendations</div>',
                unsafe_allow_html=True)
    ndvi_mean = summary["ndvi_mean"]

    if ndvi_mean < 0.2:
        st.markdown(
            '<div class="rec-box rec-critical">'
            'Critical stress detected. Immediate irrigation and '
            'nutrient management required across the field.'
            '</div>',
            unsafe_allow_html=True,
        )
    elif ndvi_mean < 0.4:
        st.markdown(
            '<div class="rec-box rec-warn">'
            'Moderate stress detected. Check water availability and '
            'consider foliar nutrient application in stressed zones.'
            '</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="rec-box rec-good">'
            'Crops are in good condition. Continue current management '
            'practices and monitor weekly.'
            '</div>',
            unsafe_allow_html=True,
        )

    if summary["stressed_pct"] > 50:
        st.markdown(
            f'<div class="rec-box rec-warn">'
            f'{summary["stressed_pct"]}% of the field shows stress. '
            f'Consider zone-wise irrigation and targeted fertilisation.'
            f'</div>',
            unsafe_allow_html=True,
        )
    if summary["healthy_pct"] > 50:
        st.markdown(
            f'<div class="rec-box rec-good">'
            f'{summary["healthy_pct"]}% of the field is healthy or at '
            f'moderate health — strong crop establishment.'
            f'</div>',
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────
# PAGE — DASHBOARD
# ─────────────────────────────────────────
def page_dashboard():
    st.markdown("""
    <div class="page-hero">
        <h1>Precision Agriculture<br>Intelligence Platform</h1>
        <p>Satellite-driven crop health monitoring and yield forecasting
           for Andhra Pradesh farmland using Sentinel-2 imagery and
           machine learning.</p>
    </div>
    """, unsafe_allow_html=True)

    # Overview cards
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="card">
            <div class="card-title">Coordinate Analysis</div>
            <p style="font-size:0.9rem;color:var(--muted);margin:0.5rem 0 0.8rem">
            Enter your field's corner coordinates to fetch live
            Sentinel-2 satellite imagery via Google Earth Engine
            and run the full DIP + ML pipeline.
            </p>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Open Coordinate Analysis", key="dash_coord"):
            st.session_state.page = "coordinate"
            st.rerun()

    with c2:
        st.markdown("""
        <div class="card">
            <div class="card-title">Upload Imagery</div>
            <p style="font-size:0.9rem;color:var(--muted);margin:0.5rem 0 0.8rem">
            Upload a multi-band GeoTIFF or individual spectral band
            images (B2, B3, B4, B8) for offline processing — no
            internet connection to GEE required.
            </p>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Open Upload Imagery", key="dash_upload"):
            st.session_state.page = "upload"
            st.rerun()

    with c3:
        st.markdown("""
        <div class="card">
            <div class="card-title">Results</div>
            <p style="font-size:0.9rem;color:var(--muted);margin:0.5rem 0 0.8rem">
            View the most recent analysis — vegetation index maps,
            health zone classification, predicted yield maps, and
            field-level recommendations.
            </p>
        </div>
        """, unsafe_allow_html=True)
        if st.button("View Results", key="dash_results"):
            st.session_state.page = "results"
            st.rerun()

    # Pipeline overview
    st.markdown('<div class="section-head">Analysis Pipeline</div>',
                unsafe_allow_html=True)

    steps = [
        ("01", "Sentinel-2 imagery fetched via GEE or local upload"),
        ("02", "Cloud masking + cropland filtering (ESA WorldCover)"),
        ("03", "NDVI & EVI computed via Digital Image Processing"),
        ("04", "Per-pixel feature matrix built (11 spectral features)"),
        ("05", "SVM health classification + RF yield regression"),
        ("06", "Spatial maps rendered + recommendations generated"),
    ]

    col_l, col_r = st.columns(2)
    for i, (num, desc) in enumerate(steps):
        col = col_l if i % 2 == 0 else col_r
        with col:
            st.markdown(
                f'<div class="card" style="display:flex;gap:1rem;align-items:flex-start;padding:1rem 1.25rem">'
                f'<span style="font-family:\'DM Serif Display\',serif;'
                f'font-size:1.6rem;color:var(--g2);line-height:1;flex-shrink:0">{num}</span>'
                f'<span style="font-size:0.9rem;color:var(--muted);padding-top:0.25rem">{desc}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # Classes legend
    st.markdown('<div class="section-head">Health Classification Classes</div>',
                unsafe_allow_html=True)
    cols = st.columns(3)
    for i, (cls_id, (label, color)) in enumerate(bk.CLASSES.items()):
        with cols[i % 3]:
            st.markdown(
                f'<div class="card" style="padding:0.9rem 1.1rem;display:flex;gap:0.75rem;align-items:center">'
                f'<span style="width:14px;height:14px;border-radius:3px;'
                f'background:{color};flex-shrink:0;display:inline-block"></span>'
                f'<span style="font-size:0.88rem"><strong style="color:var(--muted)">Class {cls_id}</strong> — {label}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )


# ─────────────────────────────────────────
# PAGE — COORDINATE ANALYSIS
# ─────────────────────────────────────────
def page_coordinate():
    st.markdown("""
    <div class="page-hero">
        <h1>Coordinate Analysis</h1>
        <p>Define your field boundary using corner coordinates and
           fetch live Sentinel-2 imagery from Google Earth Engine.</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Coordinate inputs ──
    st.markdown('<div class="section-head">Field Boundary</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<p style="font-size:0.88rem;color:var(--muted);margin-bottom:1rem">'
        'Enter all four corners of your field — longitude first, then latitude. '
        'Use Google Maps (right-click → coordinates) to find them.'
        '</p>',
        unsafe_allow_html=True,
    )

    defaults = {
        "Bottom-Left" : (80.020, 15.420),
        "Bottom-Right": (80.060, 15.420),
        "Top-Right"   : (80.060, 15.460),
        "Top-Left"    : (80.020, 15.460),
    }

    coords = []
    col_grid = st.columns(2)
    for i, (label, (def_lon, def_lat)) in enumerate(defaults.items()):
        with col_grid[i % 2]:
            st.markdown(
                f'<div class="card" style="padding:1rem 1.25rem">'
                f'<div class="card-title">Corner — {label}</div>',
                unsafe_allow_html=True,
            )
            c1, c2 = st.columns(2)
            lon = c1.number_input("Longitude", value=def_lon,
                                  format="%.6f", key=f"lon_{label}")
            lat = c2.number_input("Latitude",  value=def_lat,
                                  format="%.6f", key=f"lat_{label}")
            st.markdown('</div>', unsafe_allow_html=True)
            coords.append([lon, lat])

    coords.append(coords[0])  # close polygon

    # Preview table
    st.markdown('<div class="section-head">Polygon Preview</div>',
                unsafe_allow_html=True)
    rows_html = "".join(
        f'<tr><td>{lbl}</td><td>{coords[i][0]:.6f}</td><td>{coords[i][1]:.6f}</td></tr>'
        for i, lbl in enumerate(["Bottom-Left", "Bottom-Right",
                                  "Top-Right", "Top-Left"])
    )
    st.markdown(
        f'<table class="coord-table">'
        f'<thead><tr><th>Corner</th><th>Longitude</th><th>Latitude</th></tr></thead>'
        f'<tbody>{rows_html}</tbody></table>',
        unsafe_allow_html=True,
    )

    # ── Season & date settings ──
    st.markdown('<div class="section-head">Season Settings</div>',
                unsafe_allow_html=True)
    sc1, sc2, sc3 = st.columns([1, 1, 1])
    with sc1:
        season = st.selectbox(
            "Season",
            ["kharif", "dry"],
            format_func=lambda x: "Kharif (Jul–Oct)" if x == "kharif" else "Dry (Jan–Apr)",
        )
    with sc2:
        start_date = st.text_input(
            "Start Date",
            "2024-08-01" if season == "kharif" else "2024-01-01",
        )
    with sc3:
        end_date = st.text_input(
            "End Date",
            "2024-10-15" if season == "kharif" else "2024-04-01",
        )

    st.markdown("<br>", unsafe_allow_html=True)
    run = st.button("Run Field Analysis", use_container_width=False)

    if not run:
        return

    # ── Processing pipeline ──
    st.markdown("---")
    st.markdown('<div class="section-head">Processing</div>',
                unsafe_allow_html=True)

    try:
        with st.spinner("Initialising Earth Engine and models…"):
            bk.init_gee()
            lr, rf, svm = bk.load_models()

        with st.spinner("Fetching Sentinel-2 imagery (2–5 min)…"):
            img_file, scene_count = bk.fetch_image(
                coords, start_date, end_date, season
            )

        if img_file is None or not os.path.exists(img_file):
            st.error("No satellite images found for this location and date range.")
            return

        st.success(f"Found {scene_count} satellite scenes.")

        with st.spinner("Running DIP pipeline…"):
            B2, B3, B4, B8, ndvi, evi, transform = bk.process_image(img_file)

        with st.spinner("Building feature matrix…"):
            df = bk.build_features(B2, B3, B4, B8, ndvi, evi, season)

        if len(df) == 0:
            st.error("No valid cropland pixels found. Try a different location.")
            return

        with st.spinner("Running ML predictions…"):
            df = bk.run_predictions(df, lr, rf, svm)

        health_img, yield_img = bk.build_spatial_images(df, B4.shape)
        summary = bk.compute_summary(df)

        st.session_state.results = dict(
            df=df, B2=B2, B3=B3, B4=B4, B8=B8,
            ndvi=ndvi, evi=evi,
            health_img=health_img, yield_img=yield_img,
            summary=summary,
        )

        st.session_state.page = "results"
        st.rerun()

    except Exception as e:
        st.error(f"Analysis failed: {e}")


# ─────────────────────────────────────────
# PAGE — UPLOAD IMAGERY
# ─────────────────────────────────────────
def page_upload():
    st.markdown("""
    <div class="page-hero">
        <h1>Upload Imagery</h1>
        <p>Upload a multi-band GeoTIFF or individual spectral band files
           for offline processing — no Earth Engine connection required.</p>
    </div>
    """, unsafe_allow_html=True)

    tab_tif, tab_bands = st.tabs(
        ["  Multi-band GeoTIFF  ", "  Individual Band Images  "]
    )

    # ─── Tab 1: single TIF ───
    with tab_tif:
        st.markdown(
            '<p style="font-size:0.88rem;color:var(--muted);margin:0.75rem 0 1rem">'
            'Upload a 4-band GeoTIFF with bands in order: '
            '<strong>B2 (Blue), B3 (Green), B4 (Red), B8 (NIR)</strong>. '
            'Band values should be either 0–1 (reflectance) or 0–10000 (DN).'
            '</p>',
            unsafe_allow_html=True,
        )
        tif_file = st.file_uploader(
            "GeoTIFF file",
            type=["tif", "tiff"],
            key="upload_tif",
        )

        st.markdown('<div class="section-head">Season</div>',
                    unsafe_allow_html=True)
        season_tif = st.selectbox(
            "Season",
            ["kharif", "dry"],
            key="season_tif",
            format_func=lambda x: "Kharif (Jul–Oct)" if x == "kharif" else "Dry (Jan–Apr)",
        )

        run_tif = st.button("Analyse GeoTIFF", key="btn_tif")

        if run_tif and tif_file:
            try:
                with st.spinner("Loading models…"):
                    lr, rf, svm = bk.load_models()

                # Save upload to temp
                with tempfile.NamedTemporaryFile(
                    suffix=".tif", delete=False
                ) as tmp:
                    tmp.write(tif_file.read())
                    tmp_path = tmp.name

                with st.spinner("Processing image…"):
                    B2, B3, B4, B8, ndvi, evi, transform = (
                        bk.process_tif_upload(tmp_path)
                    )

                with st.spinner("Building features and running ML…"):
                    df = bk.build_features(
                        B2, B3, B4, B8, ndvi, evi, season_tif
                    )
                    if len(df) == 0:
                        st.error("No valid pixels found in the uploaded file.")
                        return
                    df = bk.run_predictions(df, lr, rf, svm)

                health_img, yield_img = bk.build_spatial_images(df, B4.shape)
                summary = bk.compute_summary(df)

                st.session_state.results = dict(
                    df=df, B2=B2, B3=B3, B4=B4, B8=B8,
                    ndvi=ndvi, evi=evi,
                    health_img=health_img, yield_img=yield_img,
                    summary=summary,
                )
                st.session_state.page = "results"
                st.rerun()

            except Exception as e:
                st.error(f"Processing failed: {e}")

        elif run_tif and not tif_file:
            st.warning("Please upload a GeoTIFF file first.")

    # ─── Tab 2: individual bands ───
    with tab_bands:
        st.markdown(
            '<p style="font-size:0.88rem;color:var(--muted);margin:0.75rem 0 1rem">'
            'Upload each spectral band as a separate single-band image '
            '(GeoTIFF, PNG, or any rasterio-readable format). '
            'All four bands must have the same spatial dimensions.'
            '</p>',
            unsafe_allow_html=True,
        )

        band_cols = st.columns(2)
        band_labels = [
            ("B2", "Blue band (B2)",  "band_b2"),
            ("B3", "Green band (B3)", "band_b3"),
            ("B4", "Red band (B4)",   "band_b4"),
            ("B8", "NIR band (B8)",   "band_b8"),
        ]

        uploads = {}
        for i, (band, label, key) in enumerate(band_labels):
            with band_cols[i % 2]:
                st.markdown(
                    f'<div class="upload-label">{label}</div>',
                    unsafe_allow_html=True,
                )
                uploads[band] = st.file_uploader(
                    label,
                    type=["tif", "tiff", "png", "jpg", "jpeg"],
                    key=key,
                    label_visibility="collapsed",
                )

        st.markdown('<div class="section-head">Season</div>',
                    unsafe_allow_html=True)
        season_bands = st.selectbox(
            "Season",
            ["kharif", "dry"],
            key="season_bands",
            format_func=lambda x: "Kharif (Jul–Oct)" if x == "kharif" else "Dry (Jan–Apr)",
        )

        run_bands = st.button("Analyse Band Images", key="btn_bands")

        if run_bands:
            missing = [b for b in ["B2", "B3", "B4", "B8"]
                       if uploads[b] is None]
            if missing:
                st.warning(
                    f"Missing bands: {', '.join(missing)}. "
                    "Please upload all four."
                )
            else:
                try:
                    with st.spinner("Loading models…"):
                        lr, rf, svm = bk.load_models()

                    # Save all bands to temp files
                    paths = {}
                    for band, uf in uploads.items():
                        suffix = "." + uf.name.split(".")[-1]
                        with tempfile.NamedTemporaryFile(
                            suffix=suffix, delete=False
                        ) as tmp:
                            tmp.write(uf.read())
                            paths[band] = tmp.name

                    with st.spinner("Processing band images…"):
                        B2, B3, B4, B8, ndvi, evi, transform = (
                            bk.process_band_uploads(
                                paths["B2"], paths["B3"],
                                paths["B4"], paths["B8"]
                            )
                        )

                    with st.spinner("Building features and running ML…"):
                        df = bk.build_features(
                            B2, B3, B4, B8, ndvi, evi, season_bands
                        )
                        if len(df) == 0:
                            st.error("No valid pixels found in the uploaded bands.")
                            return
                        df = bk.run_predictions(df, lr, rf, svm)

                    health_img, yield_img = bk.build_spatial_images(df, B4.shape)
                    summary = bk.compute_summary(df)

                    st.session_state.results = dict(
                        df=df, B2=B2, B3=B3, B4=B4, B8=B8,
                        ndvi=ndvi, evi=evi,
                        health_img=health_img, yield_img=yield_img,
                        summary=summary,
                    )
                    st.session_state.page = "results"
                    st.rerun()

                except Exception as e:
                    st.error(f"Processing failed: {e}")


# ─────────────────────────────────────────
# PAGE — RESULTS
# ─────────────────────────────────────────
def page_results():
    st.markdown("""
    <div class="page-hero">
        <h1>Analysis Results</h1>
        <p>Vegetation indices, health classification maps, yield forecasts,
           and field-level recommendations.</p>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.results is None:
        st.markdown(
            '<div class="card" style="text-align:center;padding:3rem">'
            '<p style="color:var(--muted);font-size:1rem">'
            'No analysis has been run yet. Use <strong>Coordinate Analysis</strong> '
            'or <strong>Upload Imagery</strong> to generate results.'
            '</p></div>',
            unsafe_allow_html=True,
        )
        c1, c2, _ = st.columns([1, 1, 2])
        with c1:
            if st.button("Coordinate Analysis"):
                st.session_state.page = "coordinate"
                st.rerun()
        with c2:
            if st.button("Upload Imagery"):
                st.session_state.page = "upload"
                st.rerun()
        return

    render_results(st.session_state.results)


# ─────────────────────────────────────────
# ROUTER
# ─────────────────────────────────────────
def main():
    nav_bar()

    page = st.session_state.page
    if   page == "dashboard":  page_dashboard()
    elif page == "coordinate": page_coordinate()
    elif page == "upload":     page_upload()
    elif page == "results":    page_results()


if __name__ == "__main__":
    main()