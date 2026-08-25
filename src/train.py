"""
train.py
========
Trains three binary classification models on the AMP numerical feature
dataset and saves each trained model (with its scaler where applicable)
to disk using joblib.

Models trained
--------------
  1. Logistic Regression  (with StandardScaler via Pipeline)
  2. Random Forest        (no scaling needed)
  3. SVM                  (with StandardScaler via Pipeline)

Output files
------------
  models/logistic_regression.pkl  -- Pipeline(scaler + LR model)
  models/random_forest.pkl        -- RandomForestClassifier
  models/svm.pkl                  -- Pipeline(scaler + SVM model)
  models/X_test.pkl               -- Held-out test features
  models/y_test.pkl               -- Held-out test labels

Input
-----
  data/processed/features.csv
  Columns: sequence_length, positive_count, negative_count, net_charge,
           hydrophobic_count, hydrophobic_fraction, average_hydrophobicity,
           label

Usage
-----
    python src/train.py
"""

import os

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_ROOT  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURES_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "features.csv")
MODELS_DIR    = os.path.join(PROJECT_ROOT, "models")

LR_MODEL_PATH  = os.path.join(MODELS_DIR, "logistic_regression.pkl")
RF_MODEL_PATH  = os.path.join(MODELS_DIR, "random_forest.pkl")
SVM_MODEL_PATH = os.path.join(MODELS_DIR, "svm.pkl")
X_TEST_PATH    = os.path.join(MODELS_DIR, "X_test.pkl")
Y_TEST_PATH    = os.path.join(MODELS_DIR, "y_test.pkl")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

LABEL_COLUMN = "label"
TEST_SIZE    = 0.20   # 80% train / 20% test
RANDOM_STATE = 42     # fixed seed for reproducibility


# ---------------------------------------------------------------------------
# Step 1 — Load data
# ---------------------------------------------------------------------------

def load_features(filepath: str = FEATURES_PATH):
    """
    Load the feature CSV and split it into X (input features) and y (labels).

    X  — the feature matrix: every column except 'label'.
         Shape: (8346, 7).  These are the 7 numerical features computed
         in src/features.py.

    y  — the label vector: the 'label' column only.
         Shape: (8346,).  Values: 1 = AMP, 0 = Non-AMP.

    Parameters
    ----------
    filepath : str
        Path to features.csv.

    Returns
    -------
    X : pd.DataFrame
    y : pd.Series
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"\n[ERROR] Feature file not found: {filepath}\n"
            "Run feature extraction first:\n"
            "    python src/features.py"
        )

    df = pd.read_csv(filepath)
    print(f"[load_features] Loaded {len(df):,} rows | "
          f"columns: {list(df.columns)}")

    X = df.drop(columns=[LABEL_COLUMN])
    y = df[LABEL_COLUMN]

    print(f"[load_features] X shape : {X.shape}  "
          f"(samples x features)")
    print(f"[load_features] y dist  : "
          f"AMP(1)={int((y==1).sum()):,}  "
          f"Non-AMP(0)={int((y==0).sum()):,}")
    return X, y


# ---------------------------------------------------------------------------
# Step 2 — Train/test split
# ---------------------------------------------------------------------------

def split_data(X, y):
    """
    Split the dataset into training (80%) and test (20%) sets.

    stratify=y
        Ensures the AMP / Non-AMP ratio is the same in both the training
        set and the test set.  Without this, a random split might put too
        many AMPs in one set and too few in the other.

    random_state=RANDOM_STATE
        Locks the shuffle so the split is identical every time the script
        runs.  Without a fixed seed, results would be different on every
        run, making the project impossible to reproduce.

    Parameters
    ----------
    X : pd.DataFrame
    y : pd.Series

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    print(f"\n[split_data] Train : {len(X_train):,} samples "
          f"| AMP={int((y_train==1).sum()):,} "
          f"Non-AMP={int((y_train==0).sum()):,}")
    print(f"[split_data] Test  : {len(X_test):,} samples  "
          f"| AMP={int((y_test==1).sum()):,} "
          f"Non-AMP={int((y_test==0).sum()):,}")

    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# Step 3 — Build pipelines
# ---------------------------------------------------------------------------

def build_lr_pipeline() -> Pipeline:
    """
    Build a scikit-learn Pipeline for Logistic Regression.

    Pipeline steps:
      1. StandardScaler — scales each feature to zero mean and unit variance
      2. LogisticRegression — trains the classifier on the scaled features

    WHY a Pipeline?
    ---------------
    If we scaled X first and then split, the scaler would have 'seen' the
    test data during fitting — this is called data leakage and produces
    over-optimistic results.

    A Pipeline prevents leakage:
      - pipeline.fit(X_train, y_train) → scaler fits on X_train ONLY,
        then transforms X_train, then trains the model on scaled X_train.
      - pipeline.predict(X_test)       → scaler transforms X_test using
        the mean/std learned from X_train (not re-fitted on X_test).

    WHY StandardScaler for Logistic Regression?
    --------------------------------------------
    Logistic Regression computes a weighted sum of feature values:
      score = w1*length + w2*net_charge + ... + bias
    If sequence_length ranges from 2 to 183 and hydrophobic_fraction
    ranges from 0 to 1, the model assigns a proportionally larger weight
    to length just because of its scale, not because of its importance.
    Scaling brings all features to the same range so weights are
    comparable and the optimiser converges faster.

    Returns
    -------
    Pipeline
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model",  LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])


def build_svm_pipeline() -> Pipeline:
    """
    Build a scikit-learn Pipeline for an SVM classifier.

    Pipeline steps:
      1. StandardScaler — same reason as Logistic Regression
      2. CalibratedClassifierCV(SVC) — SVM with probability output enabled

    WHY StandardScaler for SVM?
    ----------------------------
    SVM finds the hyperplane that maximises the margin between two classes.
    The margin is measured as a distance in feature space.  If one feature
    has a range of 180 and another has a range of 1, the distance
    calculation is completely dominated by the large-range feature.
    Scaling ensures every feature contributes equally to the distance
    computation, so the SVM can find a truly optimal boundary.

    WHY CalibratedClassifierCV?
    ---------------------------
    SVC by itself does not output probabilities — it only outputs a class
    label.  CalibratedClassifierCV wraps the SVC and adds probability
    calibration so we can call .predict_proba() in the evaluation step
    to compute the ROC-AUC score.

    Returns
    -------
    Pipeline
    """
    svc = SVC(kernel="rbf", random_state=RANDOM_STATE)
    calibrated_svc = CalibratedClassifierCV(svc)

    return Pipeline([
        ("scaler", StandardScaler()),
        ("model",  calibrated_svc),
    ])


def build_rf_model() -> RandomForestClassifier:
    """
    Build a Random Forest classifier (no scaling needed).

    WHY Random Forest does NOT need StandardScaler?
    ------------------------------------------------
    A Decision Tree splits data by asking threshold questions:
      "Is net_charge > 3?"
    The answer to this question is the same whether net_charge is in its
    original scale or scaled — the relative ordering of values does not
    change.  Random Forest is an ensemble of Decision Trees, so it
    inherits this property.  Scaling does not change the splits and
    therefore does not affect the result.

    Configuration:
      n_estimators=100  — 100 trees (a safe, well-performing default for
                          this dataset size; more trees = more stable but
                          slower training)
      random_state      — same split/tree-building every run

    Returns
    -------
    RandomForestClassifier
    """
    return RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
    )


# ---------------------------------------------------------------------------
# Step 4 — Train models
# ---------------------------------------------------------------------------

def train_model(model, X_train, y_train, name: str):
    """
    Fit a model (or Pipeline) on the training data.

    Parameters
    ----------
    model     : scikit-learn estimator or Pipeline
    X_train   : pd.DataFrame — training features
    y_train   : pd.Series    — training labels
    name      : str          — display name for the log

    Returns
    -------
    The fitted model/Pipeline.
    """
    print(f"\n[train] Training {name}...")
    model.fit(X_train, y_train)
    print(f"[train] {name} — done.")
    return model


# ---------------------------------------------------------------------------
# Step 5 — Save model
# ---------------------------------------------------------------------------

def save_model(model, filepath: str, name: str) -> None:
    """
    Save a fitted scikit-learn model (or Pipeline) to disk using joblib.

    joblib vs pickle
    ----------------
    Python's built-in pickle works, but joblib is faster and more memory-
    efficient for objects that contain large NumPy arrays — which is
    exactly what a Random Forest (hundreds of trees × many split thresholds)
    contains.

    When the Pipeline is saved, the fitted StandardScaler is saved inside
    it automatically.  At prediction time, loading the .pkl and calling
    .predict() will scale the input identically to how training was done.

    Parameters
    ----------
    model    : fitted estimator or Pipeline
    filepath : str  — output path
    name     : str  — display name
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(model, filepath)
    print(f"[save]  {name:30s} -> {os.path.relpath(filepath)}")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Run the full training pipeline end-to-end:
      1. Load features.csv
      2. Stratified 80/20 train/test split
      3. Build LR, RF, SVM models/pipelines
      4. Train all three on X_train
      5. Save all three .pkl files
      6. Save the test split for the evaluation step
    """
    print("=" * 60)
    print("  AMP Classifier — Model Training")
    print("=" * 60)

    # 1. Load
    X, y = load_features()

    # 2. Split
    X_train, X_test, y_train, y_test = split_data(X, y)

    # 3. Build
    lr_pipeline  = build_lr_pipeline()
    rf_model     = build_rf_model()
    svm_pipeline = build_svm_pipeline()

    # 4. Train
    lr_pipeline  = train_model(lr_pipeline,  X_train, y_train, "Logistic Regression")
    rf_model     = train_model(rf_model,     X_train, y_train, "Random Forest (100 trees)")
    svm_pipeline = train_model(svm_pipeline, X_train, y_train, "SVM (RBF kernel)")

    # 5. Save models
    print()
    save_model(lr_pipeline,  LR_MODEL_PATH,  "Logistic Regression Pipeline")
    save_model(rf_model,     RF_MODEL_PATH,  "Random Forest")
    save_model(svm_pipeline, SVM_MODEL_PATH, "SVM Pipeline")

    # 6. Save test split
    #    We freeze the test split here so the evaluation script uses the
    #    exact same 1,670 samples, not a re-shuffled version.
    joblib.dump(X_test,  X_TEST_PATH)
    joblib.dump(y_test,  Y_TEST_PATH)
    print(f"[save]  {'Test features':30s} -> {os.path.relpath(X_TEST_PATH)}")
    print(f"[save]  {'Test labels':30s} -> {os.path.relpath(Y_TEST_PATH)}")

    print("\n" + "=" * 60)
    print("  Training complete.")
    print("=" * 60)
    print(f"\n  Training samples : {len(X_train):,}")
    print(f"  Test samples     : {len(X_test):,}  (held out for evaluation)")
    print(f"\n  Saved models:")
    print(f"    models/logistic_regression.pkl  (Pipeline: Scaler + LR)")
    print(f"    models/random_forest.pkl        (RandomForestClassifier)")
    print(f"    models/svm.pkl                  (Pipeline: Scaler + SVM)")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main()
