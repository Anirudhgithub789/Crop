"""
Step 2: Fetch Sentinel-2 Satellite Image — Proper DIP Way
Project: Precision & Smart Agriculture
Region : Ongole Agricultural Zone, Prakasam District, AP
Method : Download real 10m GeoTIFF → Extract pixel CSV → DIP from Step 3
"""

import ee
import geemap
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import rasterio
from rasterio.mask import mask as rio_mask
from shapely.geometry import mapping, Polygon

# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────
PROJECT_ID   = "dip-project-01"
MAX_CLOUD    = 20
SCALE        = 10                  
OUTPUT_DIR   = "data"

REGION_COORDS = [
    [80.02, 15.42],
    [80.06, 15.42],
    [80.06, 15.46],
    [80.02, 15.46],
    [80.02, 15.42],
]

BANDS = ["B2", "B3", "B4", "B8"]

SEASONS = {
    "kharif" : ("2024-07-01", "2024-10-01"),   # active crops
    "dry"    : ("2024-01-01", "2024-04-01"),   # harvested/bare
}

# ─────────────────────────────────────────
# STEP A: Initialize GEE
# ─────────────────────────────────────────
def init_gee():
    print("Initializing Google Earth Engine...")
    ee.Initialize(project=PROJECT_ID)
    print("GEE ready.\n")

# ─────────────────────────────────────────
# STEP B: Cloud masking (pixel-level DIP on GEE)
# ─────────────────────────────────────────
def mask_clouds(image):
    qa          = image.select("QA60")
    cloud_mask  = qa.bitwiseAnd(1 << 10).eq(0)
    shadow_mask = qa.bitwiseAnd(1 << 11).eq(0)
    return (image
            .updateMask(cloud_mask)
            .updateMask(shadow_mask)
            .divide(10000)
            .copyProperties(image, ["system:time_start"]))

# ─────────────────────────────────────────
# STEP C: Build clean cropland image
# ─────────────────────────────────────────
def build_image(start_date, end_date):
    print(f"Fetching Sentinel-2 imagery...")
    print(f"Period : {start_date} → {end_date}")
    print(f"Region : Ongole zone, Prakasam District\n")

    region    = ee.Geometry.Polygon(REGION_COORDS)
    landcover = ee.Image("ESA/WorldCover/v200/2021")
    crop_mask = landcover.eq(40)

    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(region)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", MAX_CLOUD))
        .map(mask_clouds)
        .select(BANDS)
    )

    count = collection.size().getInfo()
    print(f"Found {count} clean scenes.\n")

    image = (collection
             .median()
             .updateMask(crop_mask)
             .clip(region))

    print("Median composite + cropland mask applied.\n")
    return image, region

# ─────────────────────────────────────────
# STEP D: Download actual GeoTIFF at 10m
# ─────────────────────────────────────────
def download_geotiff(image, region, img_file):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if os.path.exists(img_file):
        size = os.path.getsize(img_file)
        if size > 10000:
            print(f"Already exists ({size/1024:.1f} KB) → skipping\n")
            return
        else:
            os.remove(img_file)

    print(f"Downloading GeoTIFF → {img_file}")
    print("   This may take 3–8 minutes...\n")

    try:
        geemap.ee_export_image(
            image,
            filename      = img_file,
            scale         = SCALE,
            region        = region,
            file_per_band = False,
            timeout       = 300
        )
        if os.path.exists(img_file) and os.path.getsize(img_file) > 10000:
            print(f"Saved → {img_file}")
            print(f"Size: {os.path.getsize(img_file)/1024/1024:.2f} MB\n")
        else:
            raise Exception("File too small")
    except Exception as e:
        print(f"Method 1 failed: {e}")
        print("Trying Method 2...\n")
        download_via_url(image, region, img_file)


def download_via_url(image, region,IMAGE_FILE):
    """Fallback: use GEE getDownloadURL directly"""
    import requests
    import zipfile
    import io

    print("Requesting download URL from GEE...")

    url = image.getDownloadURL({
        "scale"  : SCALE,
        "region" : region,
        "bands"  : BANDS,
        "format" : "GEO_TIFF"
    })

    print(f"URL received. Downloading...\n")

    response = requests.get(url, stream=True, timeout=300)
    response.raise_for_status()

    total = int(response.headers.get("content-length", 0))
    downloaded = 0
    chunks = []

    for chunk in response.iter_content(chunk_size=1024*1024):
        chunks.append(chunk)
        downloaded += len(chunk)
        if total:
            pct = downloaded / total * 100
            print(f"   Progress: {pct:.1f}%  "
                  f"({downloaded/1024/1024:.1f} MB)", end="\r")

    print(f"\n   Download complete: {downloaded/1024/1024:.1f} MB")

    # GEE returns a zip containing the tif
    data = b"".join(chunks)
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            names = z.namelist()
            print(f"   Files in zip: {names}")
            tif_files = [n for n in names if n.endswith(".tif")]
            if tif_files:
                with z.open(tif_files[0]) as zf:
                    with open(IMAGE_FILE, "wb") as f:
                        f.write(zf.read())
            else:
                # Sometimes GEE returns raw tif directly
                with open(IMAGE_FILE, "wb") as f:
                    f.write(data)
    except zipfile.BadZipFile:
        # Raw tif, not zipped
        with open(IMAGE_FILE, "wb") as f:
            f.write(data)

    if os.path.exists(IMAGE_FILE):
        print(f"GeoTIFF saved → {IMAGE_FILE}")
        print(f"Size: {os.path.getsize(IMAGE_FILE)/1024/1024:.2f} MB\n")
    else:
        print("Download failed completely. Check internet connection.")

# ─────────────────────────────────────────
# STEP E: Open image + read band matrices
# ─────────────────────────────────────────
def load_image_bands(img_file):
    print(f"Loading {img_file} with Rasterio...")

    with rasterio.open(img_file) as src:
        print(f"   Size      : {src.width} x {src.height} pixels")
        print(f"   Bands     : {src.count}")
        print(f"   CRS       : {src.crs}")

        B2        = src.read(1).astype(np.float32)
        B3        = src.read(2).astype(np.float32)
        B4        = src.read(3).astype(np.float32)
        B8        = src.read(4).astype(np.float32)
        transform = src.transform

    print(f"   B4 range  : {B4[B4>0].min():.4f} → {B4.max():.4f}")
    print(f"   B8 range  : {B8[B8>0].min():.4f} → {B8.max():.4f}\n")
    return B2, B3, B4, B8, transform


def extract_pixels_to_csv(B2, B3, B4, B8, transform, csv_file):
    print("Extracting pixel values → CSV...")

    rows_list = []
    height, width = B4.shape

    for row in range(height):
        for col in range(width):
            b4_val = B4[row, col]
            b8_val = B8[row, col]
            if b4_val <= 0 or b8_val <= 0:
                continue
            b2_val = B2[row, col]
            b3_val = B3[row, col]
            lon, lat = rasterio.transform.xy(transform, row, col)
            rows_list.append({
                "lon" : round(lon, 6),
                "lat" : round(lat, 6),
                "B2"  : round(float(b2_val), 6),
                "B3"  : round(float(b3_val), 6),
                "B4"  : round(float(b4_val), 6),
                "B8"  : round(float(b8_val), 6),
            })

    df = pd.DataFrame(rows_list)
    df.to_csv(csv_file, index=False)
    print(f"{len(df):,} cropland pixels saved → {csv_file}\n")
    return df


def visualize(B2, B3, B4, B8, season):
    print(f"Generating {season} preview...")

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(
        f"Sentinel-2 — Ongole Zone, Prakasam District\n"
        f"Season: {season.upper()} | 10m resolution | Cropland only",
        fontsize=13, fontweight="bold"
    )

    # True color
    r = (B4 - np.min(B4)) / (np.max(B4) - np.min(B4) + 1e-10)
    g = (B3 - np.min(B3)) / (np.max(B3) - np.min(B3) + 1e-10)
    b = (B2 - np.min(B2)) / (np.max(B2) - np.min(B2) + 1e-10)

    rgb = np.dstack([r, g, b])
    rgb = np.clip(rgb * 2.5, 0, 1)
    axes[0].imshow(np.clip(rgb * 3.5, 0, 1))
    axes[0].set_title("True Color RGB", fontweight="bold")
    axes[0].axis("off")

    # NIR band
    im1 = axes[1].imshow(B8, cmap="YlGn", vmin=0, vmax=0.6)
    axes[1].set_title("NIR Band (B8)\nBright = healthy crops",
                      fontweight="bold")
    axes[1].axis("off")
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    # False color
    fc = np.dstack([B8, B4, B3])
    fc = np.clip(
        (fc - np.nanpercentile(fc, 2)) /
        (np.nanpercentile(fc, 98) - np.nanpercentile(fc, 2) + 1e-10),
        0, 1
    )
    axes[2].imshow(fc)
    axes[2].set_title("False Color (B8-B4-B3)\nVegetation = red/pink",
                      fontweight="bold")
    axes[2].axis("off")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, f"preview_{season}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Preview saved → {path}\n")

# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
if __name__ == "__main__":
    init_gee()

    for season, (start, end) in SEASONS.items():
        print(f"\n{'='*52}")
        print(f"  Processing season: {season.upper()}  ({start} → {end})")
        print(f"{'='*52}\n")

        image, region = build_image(start, end)

        img_file = f"data/prakasam_{season}_10m.tif"
        csv_file = f"data/prakasam_{season}_pixels.csv"

        download_geotiff(image, region, img_file)
        B2, B3, B4, B8, transform = load_image_bands(img_file)
        df = extract_pixels_to_csv(B2, B3, B4, B8, transform, csv_file)
        visualize(B2, B3, B4, B8, season)

        print(f"\n{season.upper()} done!")
        print(f"   Image  : {img_file}")
        print(f"   CSV    : {csv_file}")
        print(f"   Pixels : {len(df):,}")

    print("\nStep 2 Complete — Both seasons downloaded!")
    print("   data/prakasam_kharif_10m.tif")
    print("   data/prakasam_kharif_pixels.csv")
    print("   data/prakasam_dry_10m.tif")
    print("   data/prakasam_dry_pixels.csv")