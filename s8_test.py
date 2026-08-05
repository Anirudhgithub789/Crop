"""
Step 8: Test ML Models
Project: Precision & Smart Agriculture
Input  : trained models + test data
Output : evaluation metrics + test charts
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (r2_score, mean_absolute_error,
                             mean_squared_error, accuracy_score,
                             classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
import joblib
import os

# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────
DATA_DIR   = "data"
MODEL_DIR  = "models"
OUTPUT_DIR = "outputs"

CLASS_NAMES = [
    "Water", "Bare soil", "Sev.stressed",
    "Stressed", "Moderate", "Healthy"
]

# ─────────────────────────────────────────
# STEP A: Load test data + models
# ─────────────────────────────────────────
def load_test_data():
    print("📂 Loading test data and models...")

    X_test        = pd.read_csv(f"{DATA_DIR}/X_test.csv")
    y_test_yield  = pd.read_csv(f"{DATA_DIR}/y_test_yield.csv").squeeze()
    y_test_class  = pd.read_csv(f"{DATA_DIR}/y_test_class.csv").squeeze()

    lr_model  = joblib.load(f"{MODEL_DIR}/linear_regression.pkl")
    rf_model  = joblib.load(f"{MODEL_DIR}/random_forest.pkl")
    svm_model = joblib.load(f"{MODEL_DIR}/svm_classifier.pkl")

    print(f"   X_test shape : {X_test.shape}")
    print(f"   Models loaded: LR ✅  RF ✅  SVM ✅\n")

    return (X_test, y_test_yield, y_test_class,
            lr_model, rf_model, svm_model)

# ─────────────────────────────────────────
# STEP B: Test Linear Regression
# ─────────────────────────────────────────
def test_linear_regression(X_test, y_test_yield, lr_model):
    print("─" * 52)
    print("  Testing: Linear Regression")
    print("─" * 52)

    y_pred = lr_model.predict(X_test)
    r2     = r2_score(y_test_yield, y_pred)
    mae    = mean_absolute_error(y_test_yield, y_pred)
    rmse   = np.sqrt(mean_squared_error(y_test_yield, y_pred))
    mape   = np.mean(np.abs(
        (y_test_yield - y_pred) / (y_test_yield + 1e-10)
    )) * 100

    print(f"   R² Score  : {r2:.4f}")
    print(f"   MAE       : {mae:.2f} kg/ha")
    print(f"   RMSE      : {rmse:.2f} kg/ha")
    print(f"   MAPE      : {mape:.2f}%")

    verdict = "✅ Good" if r2 > 0.7 else "⚠️ Moderate" if r2 > 0.5 else "❌ Poor"
    print(f"   Verdict   : {verdict}\n")

    return y_pred, {"r2": r2, "mae": mae, "rmse": rmse, "mape": mape}

# ─────────────────────────────────────────
# STEP C: Test Random Forest
# ─────────────────────────────────────────
def test_random_forest(X_test, y_test_yield, rf_model):
    print("─" * 52)
    print("  Testing: Random Forest")
    print("─" * 52)

    y_pred = rf_model.predict(X_test)
    r2     = r2_score(y_test_yield, y_pred)
    mae    = mean_absolute_error(y_test_yield, y_pred)
    rmse   = np.sqrt(mean_squared_error(y_test_yield, y_pred))
    mape   = np.mean(np.abs(
        (y_test_yield - y_pred) / (y_test_yield + 1e-10)
    )) * 100

    print(f"   R² Score  : {r2:.4f}")
    print(f"   MAE       : {mae:.2f} kg/ha")
    print(f"   RMSE      : {rmse:.2f} kg/ha")
    print(f"   MAPE      : {mape:.2f}%")

    verdict = "✅ Good" if r2 > 0.7 else "⚠️ Moderate" if r2 > 0.5 else "❌ Poor"
    print(f"   Verdict   : {verdict}\n")

    return y_pred, {"r2": r2, "mae": mae, "rmse": rmse, "mape": mape}

# ─────────────────────────────────────────
# STEP D: Test SVM Classifier
# ─────────────────────────────────────────
def test_svm(X_test, y_test_class, svm_model):
    print("─" * 52)
    print("  Testing: SVM Classifier")
    print("─" * 52)
    print("   Running predictions (may take a minute)...")

    sample_size  = min(20000, len(X_test))
    idx          = np.random.RandomState(42).choice(
        len(X_test), sample_size, replace=False
    )
    X_svm_test   = X_test.iloc[idx]
    y_svm_test   = y_test_class.iloc[idx]

    y_pred       = svm_model.predict(X_svm_test)
    accuracy     = accuracy_score(y_svm_test, y_pred)

    print(f"\n   Test samples : {sample_size:,}")
    print(f"   Accuracy     : {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"\n   Classification Report:")
    print(classification_report(
        y_svm_test, y_pred,
        target_names=CLASS_NAMES, digits=3
    ))

    verdict = ("✅ Good" if accuracy > 0.8
               else "⚠️ Moderate" if accuracy > 0.6
               else "❌ Poor")
    print(f"   Verdict : {verdict}\n")

    return y_pred, y_svm_test, {"accuracy": accuracy}

# ─────────────────────────────────────────
# STEP E: Model comparison summary
# ─────────────────────────────────────────
def print_comparison(lr_metrics, rf_metrics, svm_metrics):
    print("=" * 52)
    print("  MODEL COMPARISON SUMMARY")
    print("=" * 52)
    print(f"\n{'Metric':<15} {'Linear Reg':>12} {'Random Forest':>14}")
    print("-" * 44)
    print(f"{'R² Score':<15} {lr_metrics['r2']:>12.4f} "
          f"{rf_metrics['r2']:>14.4f}")
    print(f"{'MAE (kg/ha)':<15} {lr_metrics['mae']:>12.2f} "
          f"{rf_metrics['mae']:>14.2f}")
    print(f"{'RMSE (kg/ha)':<15} {lr_metrics['rmse']:>12.2f} "
          f"{rf_metrics['rmse']:>14.2f}")
    print(f"{'MAPE (%)':<15} {lr_metrics['mape']:>12.2f} "
          f"{rf_metrics['mape']:>14.2f}")
    print(f"\nSVM Classifier Accuracy : "
          f"{svm_metrics['accuracy']*100:.2f}%")

    best = ("Random Forest" if rf_metrics["r2"] > lr_metrics["r2"]
            else "Linear Regression")
    print(f"\n🏆 Best yield model : {best}")
    print()

# ─────────────────────────────────────────
# STEP F: Visualize test results
# ─────────────────────────────────────────
def visualize_testing(X_test, y_test_yield, y_test_class,
                      lr_pred, rf_pred,
                      svm_pred, svm_true,
                      lr_metrics, rf_metrics):
    print("🖼️  Generating test result charts...")

    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle(
        "Model Testing Results — Precision & Smart Agriculture\n"
        "Ongole Zone, Prakasam District",
        fontsize=13, fontweight="bold"
    )

    sample = np.random.RandomState(42).choice(
        len(y_test_yield), 3000, replace=False
    )
    y_s      = np.array(y_test_yield)[sample]
    lr_s     = lr_pred[sample]
    rf_s     = rf_pred[sample]

    # ── LR Actual vs Predicted ──
    axes[0, 0].scatter(y_s, lr_s, alpha=0.3, s=3, color="#2166ac")
    axes[0, 0].plot([y_s.min(), y_s.max()],
                    [y_s.min(), y_s.max()],
                    "r--", linewidth=1.5)
    axes[0, 0].set_title(
        f"Linear Regression — Test Set\n"
        f"R²={lr_metrics['r2']:.3f}  MAE={lr_metrics['mae']:.0f}",
        fontweight="bold")
    axes[0, 0].set_xlabel("Actual yield (kg/ha)")
    axes[0, 0].set_ylabel("Predicted yield (kg/ha)")
    axes[0, 0].grid(alpha=0.3)
    axes[0, 0].spines[["top", "right"]].set_visible(False)

    # ── RF Actual vs Predicted ──
    axes[0, 1].scatter(y_s, rf_s, alpha=0.3, s=3, color="#1a9641")
    axes[0, 1].plot([y_s.min(), y_s.max()],
                    [y_s.min(), y_s.max()],
                    "r--", linewidth=1.5)
    axes[0, 1].set_title(
        f"Random Forest — Test Set\n"
        f"R²={rf_metrics['r2']:.3f}  MAE={rf_metrics['mae']:.0f}",
        fontweight="bold")
    axes[0, 1].set_xlabel("Actual yield (kg/ha)")
    axes[0, 1].set_ylabel("Predicted yield (kg/ha)")
    axes[0, 1].grid(alpha=0.3)
    axes[0, 1].spines[["top", "right"]].set_visible(False)

    # ── Model comparison bar chart ──
    metrics  = ["R²", "MAE/1000", "RMSE/1000"]
    lr_vals  = [lr_metrics["r2"],
                lr_metrics["mae"]/1000,
                lr_metrics["rmse"]/1000]
    rf_vals  = [rf_metrics["r2"],
                rf_metrics["mae"]/1000,
                rf_metrics["rmse"]/1000]

    x     = np.arange(len(metrics))
    width = 0.35
    axes[0, 2].bar(x - width/2, lr_vals, width,
                   label="Linear Reg", color="#2166ac", alpha=0.8)
    axes[0, 2].bar(x + width/2, rf_vals, width,
                   label="Random Forest", color="#1a9641", alpha=0.8)
    axes[0, 2].set_title("Model Comparison\n(R² higher=better, MAE/RMSE lower=better)",
                          fontweight="bold")
    axes[0, 2].set_xticks(x)
    axes[0, 2].set_xticklabels(metrics)
    axes[0, 2].legend()
    axes[0, 2].grid(axis="y", alpha=0.3)
    axes[0, 2].spines[["top", "right"]].set_visible(False)

    # ── Residuals LR ──
    residuals_lr = y_s - lr_s
    axes[1, 0].hist(residuals_lr, bins=60,
                    color="#2166ac", alpha=0.7, edgecolor="none")
    axes[1, 0].axvline(0, color="red", linestyle="--", linewidth=1.5)
    axes[1, 0].set_title("LR Residuals\n(should be centered at 0)",
                          fontweight="bold")
    axes[1, 0].set_xlabel("Residual (kg/ha)")
    axes[1, 0].set_ylabel("Count")
    axes[1, 0].grid(axis="y", alpha=0.3)
    axes[1, 0].spines[["top", "right"]].set_visible(False)

    # ── Residuals RF ──
    residuals_rf = y_s - rf_s
    axes[1, 1].hist(residuals_rf, bins=60,
                    color="#1a9641", alpha=0.7, edgecolor="none")
    axes[1, 1].axvline(0, color="red", linestyle="--", linewidth=1.5)
    axes[1, 1].set_title("RF Residuals\n(should be centered at 0)",
                          fontweight="bold")
    axes[1, 1].set_xlabel("Residual (kg/ha)")
    axes[1, 1].set_ylabel("Count")
    axes[1, 1].grid(axis="y", alpha=0.3)
    axes[1, 1].spines[["top", "right"]].set_visible(False)

    # ── SVM Confusion Matrix ──
    cm  = confusion_matrix(svm_true, svm_pred)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=CLASS_NAMES
    )
    disp.plot(ax=axes[1, 2], colorbar=False, cmap="Blues")
    axes[1, 2].set_title("SVM Confusion Matrix\n(test set)",
                          fontweight="bold")
    axes[1, 2].tick_params(axis="x", rotation=30)

    plt.tight_layout()
    path = f"{OUTPUT_DIR}/testing_results.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   ✅ Saved → {path}\n")

# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 52)
    print("  STEP 8: Test ML Models")
    print("=" * 52 + "\n")

    (X_test, y_test_yield, y_test_class,
     lr_model, rf_model, svm_model) = load_test_data()

    lr_pred,  lr_metrics            = test_linear_regression(
        X_test, y_test_yield, lr_model)
    rf_pred,  rf_metrics            = test_random_forest(
        X_test, y_test_yield, rf_model)
    svm_pred, svm_true, svm_metrics = test_svm(
        X_test, y_test_class, svm_model)

    print_comparison(lr_metrics, rf_metrics, svm_metrics)
    visualize_testing(X_test, y_test_yield, y_test_class,
                      lr_pred, rf_pred,
                      svm_pred, svm_true,
                      lr_metrics, rf_metrics)

    print("=" * 52)
    print("🎉 Step 8 Complete!")
    print(f"   LR  R²       : {lr_metrics['r2']:.4f}")
    print(f"   RF  R²       : {rf_metrics['r2']:.4f}")
    print(f"   SVM Accuracy : {svm_metrics['accuracy']*100:.2f}%")
    print("   outputs/testing_results.png saved")
    print("\n   Step 9 → User image prediction ✅")
    print("=" * 52)