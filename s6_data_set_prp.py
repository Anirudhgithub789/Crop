"""
Step 6: Dataset Preparation for ML
Project: Precision & Smart Agriculture
Input  : data/master_pixels.csv
Output : cleaned + engineered ML-ready train/test splits
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os

# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────
MASTER_CSV  = "data/master_pixels.csv"
OUTPUT_DIR  = "outputs"
DATA_DIR    = "data"
RANDOM_SEED = 42
TEST_SIZE   = 0.2      # 80% train, 20% test

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(DATA_DIR,   exist_ok=True)

# ─────────────────────────────────────────
# STEP A: Load and inspect raw data
# ─────────────────────────────────────────
def load_data():
    print("📂 Loading master dataset...")

    df = pd.read_csv(MASTER_CSV)

    print(f"   Total rows    : {len(df):,}")
    print(f"   Columns       : {list(df.columns)}")
    print(f"   Seasons       : {df['season'].value_counts().to_dict()}")
    print(f"   Health classes: {sorted(df['health_class'].unique())}")
    print(f"\n   Sample rows:")
    print(df.head(3).to_string(index=False))
    print()

    return df

# ─────────────────────────────────────────
# STEP B: Clean data
# ─────────────────────────────────────────
def clean_data(df):
    print("🧹 Cleaning data...")
    before = len(df)

    # Remove nulls
    df = df.dropna()

    # Remove invalid band values
    df = df[(df["B2"] > 0) & (df["B2"] < 1)]
    df = df[(df["B3"] > 0) & (df["B3"] < 1)]
    df = df[(df["B4"] > 0) & (df["B4"] < 1)]
    df = df[(df["B8"] > 0) & (df["B8"] < 1)]

    # Remove invalid NDVI/EVI
    df = df[(df["NDVI"] >= -1) & (df["NDVI"] <= 1)]
    df = df[(df["EVI"]  >= -1) & (df["EVI"]  <= 1)]

    # Remove extreme outliers using IQR
    for col in ["NDVI", "EVI", "B4", "B8"]:
        Q1  = df[col].quantile(0.01)
        Q99 = df[col].quantile(0.99)
        df  = df[(df[col] >= Q1) & (df[col] <= Q99)]

    after = len(df)
    print(f"   Before cleaning : {before:,} rows")
    print(f"   After cleaning  : {after:,} rows")
    print(f"   Removed         : {before - after:,} rows\n")

    return df.reset_index(drop=True)

# ─────────────────────────────────────────
# STEP C: Feature engineering
# ─────────────────────────────────────────
def engineer_features(df):
    print("⚙️  Engineering features...")

    # Vegetation ratios
    df["NIR_Red_ratio"] = df["B8"] / (df["B4"] + 1e-10)
    df["Green_Red_ratio"] = df["B3"] / (df["B4"] + 1e-10)

    # NDVI + EVI combined score
    df["veg_score"] = (df["NDVI"] + df["EVI"]) / 2.0

    # Soil adjusted index (simple version)
    df["SAVI"] = 1.5 * (df["B8"] - df["B4"]) / (df["B8"] + df["B4"] + 0.5)

    # Season encoding (0 = dry, 1 = kharif)
    df["season_encoded"] = (df["season"] == "kharif").astype(int)

    print(f"   New features added:")
    print(f"   → NIR_Red_ratio   : NIR / Red")
    print(f"   → Green_Red_ratio : Green / Red")
    print(f"   → veg_score       : (NDVI + EVI) / 2")
    print(f"   → SAVI            : soil adjusted VI")
    print(f"   → season_encoded  : kharif=1, dry=0")
    print(f"\n   Total features: {len(df.columns)} columns\n")

    return df

# ─────────────────────────────────────────
# STEP D: Simulate yield labels
# ─────────────────────────────────────────
def add_yield_labels(df):
    print("🌾 Generating yield labels (kg/hectare)...")

    np.random.seed(RANDOM_SEED)

    # Agronomic yield formula
    # Higher NDVI + EVI = higher yield
    # Season matters — kharif yields more
    base_yield    = 800
    ndvi_weight   = 2500
    evi_weight    = 1800
    season_bonus  = df["season_encoded"] * 400
    noise         = np.random.normal(0, 150, len(df))

    df["yield_kgha"] = (
        base_yield
        + (df["NDVI"]   * ndvi_weight)
        + (df["EVI"]    * evi_weight)
        + season_bonus
        + noise
    ).clip(lower=500)   # minimum 500 kg/ha

    df["yield_kgha"] = df["yield_kgha"].round(2)

    print(f"   Yield range  : {df['yield_kgha'].min():.1f} → "
          f"{df['yield_kgha'].max():.1f} kg/ha")
    print(f"   Yield mean   : {df['yield_kgha'].mean():.1f} kg/ha")
    print(f"   Yield std    : {df['yield_kgha'].std():.1f} kg/ha")
    print(f"\n   By season:")

    for season in ["kharif", "dry"]:
        sub = df[df["season"] == season]
        print(f"   {season.upper():<10} mean: "
              f"{sub['yield_kgha'].mean():.1f} kg/ha  "
              f"range: {sub['yield_kgha'].min():.0f}–"
              f"{sub['yield_kgha'].max():.0f}")
    print()

    return df

# ─────────────────────────────────────────
# STEP E: Define features and labels
# ─────────────────────────────────────────
def define_features(df):
    print("📋 Defining feature matrix and labels...")

    feature_cols = [
        "B2", "B3", "B4", "B8",
        "NDVI", "EVI",
        "NIR_Red_ratio", "Green_Red_ratio",
        "veg_score", "SAVI",
        "season_encoded"
    ]

    X           = df[feature_cols]
    y_yield     = df["yield_kgha"]
    y_class     = df["health_class"]

    print(f"   Feature columns : {feature_cols}")
    print(f"   X shape         : {X.shape}")
    print(f"   y_yield shape   : {y_yield.shape}")
    print(f"   y_class shape   : {y_class.shape}\n")

    return X, y_yield, y_class, feature_cols

# ─────────────────────────────────────────
# STEP F: Train/test split + scaling
# ─────────────────────────────────────────
def split_and_scale(X, y_yield, y_class):
    print("✂️  Splitting into train/test sets...")
    print(f"   Train: {int((1-TEST_SIZE)*100)}%  "
          f"Test: {int(TEST_SIZE*100)}%\n")

    # Split
    (X_train, X_test,
     y_train_yield, y_test_yield,
     y_train_class, y_test_class) = train_test_split(
        X, y_yield, y_class,
        test_size    = TEST_SIZE,
        random_state = RANDOM_SEED,
        stratify     = y_class     # balanced class split
    )

    print(f"   X_train : {X_train.shape}")
    print(f"   X_test  : {X_test.shape}")
    print(f"   Train class distribution: "
          f"{y_train_class.value_counts().sort_index().to_dict()}")
    print(f"   Test  class distribution: "
          f"{y_test_class.value_counts().sort_index().to_dict()}\n")

    # Scale features
    print("⚖️  Scaling features with StandardScaler...")
    scaler       = StandardScaler()
    X_train_sc   = scaler.fit_transform(X_train)
    X_test_sc    = scaler.transform(X_test)

    X_train_sc = pd.DataFrame(X_train_sc, columns=X_train.columns)
    X_test_sc  = pd.DataFrame(X_test_sc,  columns=X_test.columns)

    print(f"   Scaling done ✅")
    print(f"   Mean per feature (should be ~0 after scaling):")
    for col in X_train_sc.columns:
        print(f"   {col:<20}: {X_train_sc[col].mean():.4f}")
    print()

    return (X_train_sc, X_test_sc,
            y_train_yield, y_test_yield,
            y_train_class, y_test_class,
            scaler)

# ─────────────────────────────────────────
# STEP G: Save all datasets
# ─────────────────────────────────────────
def save_datasets(df, X_train, X_test,
                  y_train_yield, y_test_yield,
                  y_train_class, y_test_class):
    print("💾 Saving all datasets...")

    df.to_csv(f"{DATA_DIR}/ml_dataset.csv", index=False)
    X_train.to_csv(f"{DATA_DIR}/X_train.csv",         index=False)
    X_test.to_csv(f"{DATA_DIR}/X_test.csv",           index=False)
    y_train_yield.to_csv(f"{DATA_DIR}/y_train_yield.csv", index=False)
    y_test_yield.to_csv(f"{DATA_DIR}/y_test_yield.csv",   index=False)
    y_train_class.to_csv(f"{DATA_DIR}/y_train_class.csv", index=False)
    y_test_class.to_csv(f"{DATA_DIR}/y_test_class.csv",   index=False)

    print(f"   ✅ data/ml_dataset.csv      ({len(df):,} rows)")
    print(f"   ✅ data/X_train.csv         ({len(X_train):,} rows)")
    print(f"   ✅ data/X_test.csv          ({len(X_test):,} rows)")
    print(f"   ✅ data/y_train_yield.csv")
    print(f"   ✅ data/y_test_yield.csv")
    print(f"   ✅ data/y_train_class.csv")
    print(f"   ✅ data/y_test_class.csv\n")

# ─────────────────────────────────────────
# STEP H: Visualize dataset
# ─────────────────────────────────────────
def visualize_dataset(df):
    print("🖼️  Generating dataset analysis charts...")

    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle(
        "ML Dataset Analysis — Ongole Zone, Prakasam District\n"
        "Both seasons combined | 397,832 pixels",
        fontsize=14, fontweight="bold"
    )

    colors = {
        "kharif" : "#1a9641",
        "dry"    : "#d73027"
    }

    # ── Plot 1: NDVI distribution by season ──
    for season, color in colors.items():
        sub = df[df["season"] == season]["NDVI"]
        axes[0, 0].hist(sub, bins=60, color=color,
                         alpha=0.6, label=season.upper(),
                         edgecolor="none")
    axes[0, 0].set_title("NDVI Distribution by Season",
                          fontweight="bold")
    axes[0, 0].set_xlabel("NDVI value")
    axes[0, 0].set_ylabel("Pixel count")
    axes[0, 0].legend()
    axes[0, 0].grid(axis="y", alpha=0.3)
    axes[0, 0].spines[["top", "right"]].set_visible(False)

    # ── Plot 2: EVI distribution by season ──
    for season, color in colors.items():
        sub = df[df["season"] == season]["EVI"]
        axes[0, 1].hist(sub, bins=60, color=color,
                         alpha=0.6, label=season.upper(),
                         edgecolor="none")
    axes[0, 1].set_title("EVI Distribution by Season",
                          fontweight="bold")
    axes[0, 1].set_xlabel("EVI value")
    axes[0, 1].set_ylabel("Pixel count")
    axes[0, 1].legend()
    axes[0, 1].grid(axis="y", alpha=0.3)
    axes[0, 1].spines[["top", "right"]].set_visible(False)

    # ── Plot 3: Yield distribution ──
    for season, color in colors.items():
        sub = df[df["season"] == season]["yield_kgha"]
        axes[0, 2].hist(sub, bins=60, color=color,
                         alpha=0.6, label=season.upper(),
                         edgecolor="none")
    axes[0, 2].set_title("Yield Distribution by Season\n(kg/hectare)",
                          fontweight="bold")
    axes[0, 2].set_xlabel("Yield (kg/ha)")
    axes[0, 2].set_ylabel("Pixel count")
    axes[0, 2].legend()
    axes[0, 2].grid(axis="y", alpha=0.3)
    axes[0, 2].spines[["top", "right"]].set_visible(False)

    # ── Plot 4: Health class distribution ──
    class_colors = ["#2166ac", "#d9b99b", "#d73027",
                    "#f46d43", "#a8d08d", "#1a9641"]
    class_names  = ["Water", "Bare", "Sev.stress",
                    "Stressed", "Moderate", "Healthy"]
    counts = [
        (df["health_class"] == i).sum() for i in range(6)
    ]
    bars = axes[1, 0].bar(class_names, counts,
                           color=class_colors, edgecolor="white")
    for bar, count in zip(bars, counts):
        axes[1, 0].text(
            bar.get_x() + bar.get_width()/2,
            bar.get_height() + 500,
            f"{count:,}", ha="center", va="bottom", fontsize=8
        )
    axes[1, 0].set_title("Health Class Distribution\n(all pixels)",
                          fontweight="bold")
    axes[1, 0].set_xlabel("Health class")
    axes[1, 0].set_ylabel("Pixel count")
    axes[1, 0].grid(axis="y", alpha=0.3)
    axes[1, 0].spines[["top", "right"]].set_visible(False)

    # ── Plot 5: NDVI vs Yield scatter ──
    sample = df.sample(min(5000, len(df)), random_state=42)
    axes[1, 1].scatter(
        sample["NDVI"], sample["yield_kgha"],
        c=sample["health_class"],
        cmap="RdYlGn", alpha=0.4, s=3
    )
    axes[1, 1].set_title("NDVI vs Yield\n(coloured by health class)",
                          fontweight="bold")
    axes[1, 1].set_xlabel("NDVI value")
    axes[1, 1].set_ylabel("Yield (kg/ha)")
    axes[1, 1].grid(alpha=0.3)
    axes[1, 1].spines[["top", "right"]].set_visible(False)

    # ── Plot 6: Feature correlation heatmap ──
    feature_cols = ["B4", "B8", "NDVI", "EVI",
                    "veg_score", "SAVI", "yield_kgha"]
    corr = df[feature_cols].corr()

    im = axes[1, 2].imshow(corr, cmap="RdYlGn",
                             vmin=-1, vmax=1, aspect="auto")
    axes[1, 2].set_xticks(range(len(feature_cols)))
    axes[1, 2].set_yticks(range(len(feature_cols)))
    axes[1, 2].set_xticklabels(feature_cols,
                                rotation=45, ha="right", fontsize=8)
    axes[1, 2].set_yticklabels(feature_cols, fontsize=8)
    axes[1, 2].set_title("Feature Correlation Matrix",
                          fontweight="bold")
    plt.colorbar(im, ax=axes[1, 2], fraction=0.046, pad=0.04)

    # Add correlation values
    for i in range(len(feature_cols)):
        for j in range(len(feature_cols)):
            axes[1, 2].text(j, i, f"{corr.iloc[i, j]:.2f}",
                             ha="center", va="center",
                             fontsize=6, color="black")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "dataset_analysis.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   ✅ Saved → {path}\n")

# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 52)
    print("  STEP 6: Dataset Preparation for ML")
    print("=" * 52 + "\n")

    df                     = load_data()
    df                     = clean_data(df)
    df                     = engineer_features(df)
    df                     = add_yield_labels(df)
    X, y_yield, y_class, _ = define_features(df)

    (X_train, X_test,
     y_train_yield, y_test_yield,
     y_train_class, y_test_class,
     scaler)               = split_and_scale(X, y_yield, y_class)

    save_datasets(df, X_train, X_test,
                  y_train_yield, y_test_yield,
                  y_train_class, y_test_class)
    visualize_dataset(df)

    print("=" * 52)
    print("🎉 Step 6 Complete!")
    print(f"   Total pixels     : {len(df):,}")
    print(f"   Training samples : {len(X_train):,}")
    print(f"   Testing  samples : {len(X_test):,}")
    print(f"   Features         : {X_train.shape[1]}")
    print(f"   Labels           : yield_kgha + health_class")
    print("\n   Step 7 → Linear Regression for yield ✅")
    print("=" * 52)