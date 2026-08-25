"""
evaluate.py
===========
Evaluates all three trained AMP classifiers on the held-out test set
and saves a comparison table and a confusion matrix plot.

Loads (pre-saved by src/train.py)
-----------------------------------
  models/logistic_regression.pkl  -- Pipeline: StandardScaler + LR
  models/random_forest.pkl        -- RandomForestClassifier
  models/svm.pkl                  -- Pipeline: StandardScaler + SVM
  models/X_test.pkl               -- 1,670 held-out feature rows
  models/y_test.pkl               -- 1,670 held-out labels

Outputs
-------
  results/model_comparison.csv    -- accuracy / precision / recall / F1
  results/confusion_matrix.png    -- confusion matrix of the best model

Usage
-----
    python src/evaluate.py
"""

import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR   = os.path.join(PROJECT_ROOT, "models")
RESULTS_DIR  = os.path.join(PROJECT_ROOT, "results")

MODEL_FILES = {
    "Logistic Regression": os.path.join(MODELS_DIR, "logistic_regression.pkl"),
    "Random Forest"      : os.path.join(MODELS_DIR, "random_forest.pkl"),
    "SVM"                : os.path.join(MODELS_DIR, "svm.pkl"),
}

X_TEST_PATH       = os.path.join(MODELS_DIR, "X_test.pkl")
Y_TEST_PATH       = os.path.join(MODELS_DIR, "y_test.pkl")
COMPARISON_PATH   = os.path.join(RESULTS_DIR, "model_comparison.csv")
CONF_MATRIX_PATH  = os.path.join(RESULTS_DIR, "confusion_matrix.png")


# ---------------------------------------------------------------------------
# Step 1 — Load test data
# ---------------------------------------------------------------------------

def load_test_data():
    """
    Load the held-out test features and labels saved by src/train.py.

    These are the exact 1,670 samples set aside during training.
    We never retrain or re-split — we use this frozen set for fair
    comparison of all three models.

    Returns
    -------
    X_test : pd.DataFrame  -- feature matrix  (1670 x 7)
    y_test : pd.Series     -- label vector    (1670,)
    """
    for path in (X_TEST_PATH, Y_TEST_PATH):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"\n[ERROR] Test data not found: {path}\n"
                "Please run training first:\n"
                "    python src/train.py"
            )

    X_test = joblib.load(X_TEST_PATH)
    y_test = joblib.load(Y_TEST_PATH)

    print(f"[load_test_data] X_test shape : {X_test.shape}")
    print(f"[load_test_data] y_test dist  : "
          f"AMP(1)={int((y_test == 1).sum())}  "
          f"Non-AMP(0)={int((y_test == 0).sum())}")

    return X_test, y_test


# ---------------------------------------------------------------------------
# Step 2 — Evaluate one model
# ---------------------------------------------------------------------------

def evaluate_model(name: str, model_path: str, X_test, y_test) -> dict:
    """
    Load one saved model, predict on X_test, and compute all metrics.

    Metrics computed
    ----------------
    Accuracy  : fraction of all predictions that are correct
    Precision : of all sequences predicted as AMP, how many really are AMP?
    Recall    : of all real AMPs, how many did the model correctly find?
    F1-score  : harmonic mean of precision and recall

    The confusion matrix counts four categories:
      TN (True Negative)  : predicted Non-AMP, actually Non-AMP  ✓
      FP (False Positive) : predicted AMP,     actually Non-AMP  ✗
      FN (False Negative) : predicted Non-AMP, actually AMP      ✗
      TP (True Positive)  : predicted AMP,     actually AMP      ✓

    Parameters
    ----------
    name       : str  -- human-readable model name
    model_path : str  -- path to the saved .pkl file
    X_test     : pd.DataFrame
    y_test     : pd.Series

    Returns
    -------
    dict with keys: model, accuracy, precision, recall, f1, cm, y_pred
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"\n[ERROR] Model not found: {model_path}\n"
            "Please run training first:\n"
            "    python src/train.py"
        )

    # Load the saved model (Pipeline or direct estimator)
    model = joblib.load(model_path)

    # Predict class labels on the test set
    # For LR and SVM pipelines, this automatically applies the fitted
    # StandardScaler before predicting — no manual scaling needed.
    y_pred = model.predict(X_test)

    # Compute metrics
    # zero_division=0 prevents division-by-zero warnings if a class
    # has no predicted samples (unlikely here but good practice)
    accuracy  = round(accuracy_score(y_test, y_pred), 4)
    precision = round(precision_score(y_test, y_pred, zero_division=0), 4)
    recall    = round(recall_score(y_test, y_pred, zero_division=0), 4)
    f1        = round(f1_score(y_test, y_pred, zero_division=0), 4)
    cm        = confusion_matrix(y_test, y_pred)

    return {
        "model"    : name,
        "accuracy" : accuracy,
        "precision": precision,
        "recall"   : recall,
        "f1"       : f1,
        "cm"       : cm,
        "y_pred"   : y_pred,
    }


# ---------------------------------------------------------------------------
# Step 3 — Print classification report
# ---------------------------------------------------------------------------

def print_report(name: str, y_test, result: dict) -> None:
    """
    Print a formatted classification report and confusion matrix
    for one model to the terminal.

    Parameters
    ----------
    name   : str
    y_test : pd.Series
    result : dict  (returned by evaluate_model)
    """
    print(f"\n{'=' * 60}")
    print(f"  {name}")
    print(f"{'=' * 60}")
    print(f"  Accuracy  : {result['accuracy']:.4f}")
    print(f"  Precision : {result['precision']:.4f}")
    print(f"  Recall    : {result['recall']:.4f}")
    print(f"  F1-score  : {result['f1']:.4f}")

    cm = result["cm"]
    tn, fp, fn, tp = cm.ravel()
    print(f"\n  Confusion Matrix:")
    print(f"                 Predicted")
    print(f"                 Non-AMP   AMP")
    print(f"  Actual Non-AMP   {tn:5d}   {fp:5d}")
    print(f"  Actual AMP       {fn:5d}   {tp:5d}")

    print(f"\n  Classification Report:")
    print(classification_report(
        y_test,
        result["y_pred"],
        target_names=["Non-AMP (0)", "AMP (1)"],
    ))


# ---------------------------------------------------------------------------
# Step 4 — Comparison table
# ---------------------------------------------------------------------------

def build_comparison_table(results: list) -> pd.DataFrame:
    """
    Build a tidy DataFrame comparing all models side-by-side.

    Parameters
    ----------
    results : list of dicts (one per model, from evaluate_model)

    Returns
    -------
    pd.DataFrame sorted by F1-score descending.
    """
    rows = []
    for r in results:
        rows.append({
            "Model"    : r["model"],
            "Accuracy" : r["accuracy"],
            "Precision": r["precision"],
            "Recall"   : r["recall"],
            "F1-score" : r["f1"],
        })

    df = pd.DataFrame(rows).sort_values("F1-score", ascending=False)
    df = df.reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Step 5 — Save comparison CSV
# ---------------------------------------------------------------------------

def save_comparison(df: pd.DataFrame) -> None:
    """
    Save the model comparison table to a CSV file.

    Parameters
    ----------
    df : pd.DataFrame  -- the comparison table
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df.to_csv(COMPARISON_PATH, index=False)
    print(f"\n[save] Comparison table -> {os.path.relpath(COMPARISON_PATH)}")


# ---------------------------------------------------------------------------
# Step 6 — Plot confusion matrix for best model
# ---------------------------------------------------------------------------

def plot_confusion_matrix(result: dict, class_names: list) -> None:
    """
    Create and save a styled confusion matrix figure for the best model.

    The matrix shows four cells:
      Top-left  (TN) : Non-AMP correctly predicted as Non-AMP
      Top-right (FP) : Non-AMP incorrectly predicted as AMP
      Bot-left  (FN) : AMP incorrectly predicted as Non-AMP
      Bot-right (TP) : AMP correctly predicted as AMP

    Cells are coloured by count — darker = more samples.
    Each cell shows both the count and the percentage of the true class.

    Parameters
    ----------
    result      : dict  (from evaluate_model, for the best model)
    class_names : list  -- e.g. ["Non-AMP", "AMP"]
    """
    cm   = result["cm"]
    name = result["model"]

    # Normalise row-wise to get percentages (what fraction of each true class
    # was correctly/incorrectly classified)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    fig, ax = plt.subplots(figsize=(6, 5))

    # Draw the heatmap manually using imshow
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Axis labels and ticks
    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(class_names, fontsize=12)
    ax.set_yticklabels(class_names, fontsize=12)
    ax.set_xlabel("Predicted Label", fontsize=13)
    ax.set_ylabel("True Label", fontsize=13)
    ax.set_title(f"Confusion Matrix\n{name} (Best Model by F1)", fontsize=13)

    # Annotate each cell with count and percentage
    threshold = cm.max() / 2.0  # switch text colour for readability
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            count = cm[i, j]
            pct   = cm_pct[i, j]
            color = "white" if count > threshold else "black"
            ax.text(
                j, i,
                f"{count}\n({pct:.1f}%)",
                ha="center", va="center",
                color=color, fontsize=12, fontweight="bold",
            )

    plt.tight_layout()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    plt.savefig(CONF_MATRIX_PATH, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[save] Confusion matrix    -> {os.path.relpath(CONF_MATRIX_PATH)}")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Run the full evaluation pipeline:
      1. Load frozen test split
      2. Evaluate all three models
      3. Print reports
      4. Build and print comparison table
      5. Save comparison CSV
      6. Plot and save confusion matrix for the best model (by F1)
    """
    print("=" * 60)
    print("  AMP Classifier — Model Evaluation")
    print("=" * 60)

    # 1. Load frozen test set
    X_test, y_test = load_test_data()

    # 2. Evaluate each model on the SAME X_test / y_test
    results = []
    for model_name, model_path in MODEL_FILES.items():
        result = evaluate_model(model_name, model_path, X_test, y_test)
        results.append(result)

    # 3. Print individual reports
    for result in results:
        print_report(result["model"], y_test, result)

    # 4. Comparison table
    comparison_df = build_comparison_table(results)

    print("\n" + "=" * 60)
    print("  Model Comparison (sorted by F1-score, best first)")
    print("=" * 60)
    print(comparison_df.to_string(index=False))

    # 5. Save comparison CSV
    save_comparison(comparison_df)

    # 6. Best model = highest F1-score
    best_name   = comparison_df.iloc[0]["Model"]
    best_result = next(r for r in results if r["model"] == best_name)

    print(f"\n  Best model (by F1-score): {best_name}  "
          f"[F1 = {best_result['f1']:.4f}]")

    # 7. Plot confusion matrix for best model
    plot_confusion_matrix(best_result, class_names=["Non-AMP", "AMP"])

    print("\n" + "=" * 60)
    print("  Evaluation complete.")
    print("=" * 60)
    print(f"\n  results/model_comparison.csv")
    print(f"  results/confusion_matrix.png")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main()
