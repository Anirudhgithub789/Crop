"""
Step 7: Train ML Models
Project: Precision & Smart Agriculture
Models : Linear Regression (yield) + Random Forest (yield) + SVM (health class)
Input  : data/X_train.csv + y_train files
Output : saved model files in models/
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVC
from sklearn.metrics import (r2_score, mean_absolute_error,
                             mean_squared_error, accuracy_score,
                             classification_report)
import joblib
import os
import time

# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────
DATA_DIR   = "data"
MODEL_DIR  = "models"
OUTPUT_DIR = "outputs"

os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────
# STEP A: Load training data
# ─────────────────────────────────────────
def load_training_data():
    print("📂 Loading training data...")

    X_train       = pd.read_csv(f"{DATA_DIR}/X_train.csv")
    y_train_yield = pd.read_csv(f"{DATA_DIR}/y_train_yield.csv").squeeze()
    y_train_class = pd.read_csv(f"{DATA_DIR}/y_train_class.csv").squeeze()

    print(f"   X_train shape       : {X_train.shape}")
    print(f"   y_train_yield shape : {y_train_yield.shape}")
    print(f"   y_train_class shape : {y_train_class.shape}")
    print(f"   Features            : {list(X_train.columns)}")
    print(f"   Yield range         : {y_train_yield.min():.1f} → "
          f"{y_train_yield.max():.1f} kg/ha")
    print(f"   Classes             : "
          f"{sorted(y_train_class.unique())}\n")

    return X_train, y_train_yield, y_train_class

# ─────────────────────────────────────────
# STEP B: Train Linear Regression
# ─────────────────────────────────────────
def train_linear_regression(X_train, y_train_yield):
    print("─" * 52)
    print("  Model 1: Linear Regression — Yield Prediction")
    print("─" * 52)

    start = time.time()
    model = LinearRegression()
    model.fit(X_train, y_train_yield)
    elapsed = time.time() - start

    # Training score
    y_pred  = model.predict(X_train)
    r2      = r2_score(y_train_yield, y_pred)
    mae     = mean_absolute_error(y_train_yield, y_pred)
    rmse    = np.sqrt(mean_squared_error(y_train_yield, y_pred))

    print(f"   Training time : {elapsed:.2f}s")
    print(f"   R² score      : {r2:.4f}")
    print(f"   MAE           : {mae:.2f} kg/ha")
    print(f"   RMSE          : {rmse:.2f} kg/ha")
    print(f"\n   Feature coefficients:")

    for feat, coef in zip(X_train.columns, model.coef_):
        print(f"   {feat:<22}: {coef:>10.4f}")

    joblib.dump(model, f"{MODEL_DIR}/linear_regression.pkl")
    print(f"\n   ✅ Saved → models/linear_regression.pkl\n")

    return model, {"r2": r2, "mae": mae, "rmse": rmse}

# ─────────────────────────────────────────
# STEP C: Train Random Forest
# ─────────────────────────────────────────
def train_random_forest(X_train, y_train_yield):
    print("─" * 52)
    print("  Model 2: Random Forest — Yield Prediction")
    print("─" * 52)

    start = time.time()
    model = RandomForestRegressor(
        n_estimators = 100,
        max_depth    = 15,
        min_samples_split = 10,
        random_state = 42,
        n_jobs       = -1     # use all CPU cores
    )
    model.fit(X_train, y_train_yield)
    elapsed = time.time() - start

    y_pred = model.predict(X_train)
    r2     = r2_score(y_train_yield, y_pred)
    mae    = mean_absolute_error(y_train_yield, y_pred)
    rmse   = np.sqrt(mean_squared_error(y_train_yield, y_pred))

    print(f"   Training time    : {elapsed:.2f}s")
    print(f"   Trees            : 100")
    print(f"   R² score         : {r2:.4f}")
    print(f"   MAE              : {mae:.2f} kg/ha")
    print(f"   RMSE             : {rmse:.2f} kg/ha")
    print(f"\n   Top 5 important features:")

    importances = pd.Series(
        model.feature_importances_,
        index=X_train.columns
    ).sort_values(ascending=False)

    for feat, imp in importances.head(5).items():
        bar = "█" * int(imp * 50)
        print(f"   {feat:<22}: {imp:.4f}  {bar}")

    joblib.dump(model, f"{MODEL_DIR}/random_forest.pkl")
    print(f"\n   ✅ Saved → models/random_forest.pkl\n")

    return model, {"r2": r2, "mae": mae, "rmse": rmse}, importances

# ─────────────────────────────────────────
# STEP D: Train SVM Classifier
# ─────────────────────────────────────────
def train_svm(X_train, y_train_class):
    print("─" * 52)
    print("  Model 3: SVM — Crop Health Classification")
    print("─" * 52)
    print("   Training SVM (this may take 2–5 mins)...")

    # Use subset for SVM — full dataset too large
    sample_size = min(50000, len(X_train))
    idx         = np.random.RandomState(42).choice(
        len(X_train), sample_size, replace=False
    )
    X_svm = X_train.iloc[idx]
    y_svm = y_train_class.iloc[idx]

    print(f"   Using {sample_size:,} samples for SVM training")

    start = time.time()
    model = SVC(
        kernel      = "rbf",
        C           = 10,
        gamma       = "scale",
        probability = True,
        random_state= 42
    )
    model.fit(X_svm, y_svm)
    elapsed = time.time() - start

    y_pred   = model.predict(X_svm)
    accuracy = accuracy_score(y_svm, y_pred)

    print(f"\n   Training time : {elapsed:.2f}s")
    print(f"   Samples used  : {sample_size:,}")
    print(f"   Accuracy      : {accuracy:.4f} "
          f"({accuracy*100:.2f}%)")
    print(f"\n   Classification report (training):")
    print(classification_report(y_svm, y_pred, digits=3))

    joblib.dump(model, f"{MODEL_DIR}/svm_classifier.pkl")
    print(f"   ✅ Saved → models/svm_classifier.pkl\n")

    return model, {"accuracy": accuracy}

# ─────────────────────────────────────────
# STEP E: Visualize training results
# ─────────────────────────────────────────
def visualize_training(X_train, y_train_yield,
                        lr_model, rf_model,
                        lr_metrics, rf_metrics,
                        rf_importances):
    print("🖼️  Generating training visualization...")

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(
        "Model Training Results\n"
        "Precision & Smart Agriculture — Prakasam District",
        fontsize=13, fontweight="bold"
    )

    # ── LR: Actual vs Predicted ──
    sample      = np.random.RandomState(42).choice(
        len(y_train_yield), 3000, replace=False
    )
    y_sample    = y_train_yield.iloc[sample]
    lr_pred     = lr_model.predict(X_train.iloc[sample])

    axes[0].scatter(y_sample, lr_pred, alpha=0.3,
                    s=3, color="#2166ac")
    axes[0].plot([y_sample.min(), y_sample.max()],
                 [y_sample.min(), y_sample.max()],
                 "r--", linewidth=1.5, label="Perfect fit")
    axes[0].set_title(f"Linear Regression\nActual vs Predicted Yield\n"
                      f"R²={lr_metrics['r2']:.3f}  "
                      f"MAE={lr_metrics['mae']:.0f} kg/ha",
                      fontweight="bold")
    axes[0].set_xlabel("Actual yield (kg/ha)")
    axes[0].set_ylabel("Predicted yield (kg/ha)")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.3)
    axes[0].spines[["top", "right"]].set_visible(False)

    # ── RF: Actual vs Predicted ──
    rf_pred = rf_model.predict(X_train.iloc[sample])
    axes[1].scatter(y_sample, rf_pred, alpha=0.3,
                    s=3, color="#1a9641")
    axes[1].plot([y_sample.min(), y_sample.max()],
                 [y_sample.min(), y_sample.max()],
                 "r--", linewidth=1.5, label="Perfect fit")
    axes[1].set_title(f"Random Forest\nActual vs Predicted Yield\n"
                      f"R²={rf_metrics['r2']:.3f}  "
                      f"MAE={rf_metrics['mae']:.0f} kg/ha",
                      fontweight="bold")
    axes[1].set_xlabel("Actual yield (kg/ha)")
    axes[1].set_ylabel("Predicted yield (kg/ha)")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.3)
    axes[1].spines[["top", "right"]].set_visible(False)

    # ── RF Feature Importance ──
    top10  = rf_importances.head(10)
    colors = ["#1a9641" if i < 3 else "#a8d08d"
              if i < 6 else "#f46d43"
              for i in range(len(top10))]
    axes[2].barh(top10.index[::-1], top10.values[::-1],
                 color=colors[::-1], edgecolor="white")
    axes[2].set_title("Random Forest\nFeature Importance",
                      fontweight="bold")
    axes[2].set_xlabel("Importance score")
    axes[2].grid(axis="x", alpha=0.3)
    axes[2].spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    path = f"{OUTPUT_DIR}/training_results.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   ✅ Saved → {path}\n")

# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 52)
    print("  STEP 7: Train ML Models")
    print("=" * 52 + "\n")

    X_train, y_train_yield, y_train_class = load_training_data()

    lr_model,  lr_metrics               = train_linear_regression(
        X_train, y_train_yield)
    rf_model,  rf_metrics, rf_imp       = train_random_forest(
        X_train, y_train_yield)
    svm_model, svm_metrics              = train_svm(
        X_train, y_train_class)

    visualize_training(X_train, y_train_yield,
                       lr_model, rf_model,
                       lr_metrics, rf_metrics, rf_imp)

    print("=" * 52)
    print("🎉 Step 7 Complete! Models saved:")
    print("   models/linear_regression.pkl")
    print("   models/random_forest.pkl")
    print("   models/svm_classifier.pkl")
    print(f"\n   LR  → R²: {lr_metrics['r2']:.4f}")
    print(f"   RF  → R²: {rf_metrics['r2']:.4f}")
    print(f"   SVM → Accuracy: {svm_metrics['accuracy']*100:.2f}%")
    print("\n   Step 8 → Test models ✅")
    print("=" * 52)