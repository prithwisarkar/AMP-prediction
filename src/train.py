"""
train.py
========
Trains three binary classification models on the extracted AMP features
and saves each trained model to disk.

Models trained
--------------
  1. Logistic Regression   -> models/logistic_regression.pkl
  2. Random Forest         -> models/random_forest.pkl
  3. Support Vector Machine-> models/svm.pkl

Also saves the test split for use in evaluation:
  -> models/X_test.pkl
  -> models/y_test.pkl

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
from sklearn.svm import SVC

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_ROOT      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURES_PATH     = os.path.join(PROJECT_ROOT, "data", "processed", "features.csv")
MODELS_DIR        = os.path.join(PROJECT_ROOT, "models")

# Output model files
LR_MODEL_PATH     = os.path.join(MODELS_DIR, "logistic_regression.pkl")
RF_MODEL_PATH     = os.path.join(MODELS_DIR, "random_forest.pkl")
SVM_MODEL_PATH    = os.path.join(MODELS_DIR, "svm.pkl")

# Save the test split so the evaluation step uses the exact same data
X_TEST_PATH       = os.path.join(MODELS_DIR, "X_test.pkl")
Y_TEST_PATH       = os.path.join(MODELS_DIR, "y_test.pkl")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# The label column in the feature CSV
LABEL_COLUMN = "label"

# 80 % of data goes to training, 20 % reserved for evaluation
TEST_SIZE = 0.20

# Fixed seed so every run produces the identical split and model weights.
# Without this, results would change on every run, making the project
# impossible to reproduce.
RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Step 1 — Load data
# ---------------------------------------------------------------------------

def load_features(filepath: str = FEATURES_PATH):
    """
    Load the numerical feature dataset from a CSV file.

    Separates the dataset into:
      X  — input features (all columns except 'label')
      y  — target label   (the 'label' column: 1=AMP, 0=Non-AMP)

    Parameters
    ----------
    filepath : str
        Path to the features CSV file.

    Returns
    -------
    X : pd.DataFrame
        Feature matrix of shape (n_samples, n_features).
    y : pd.Series
        Label vector of shape (n_samples,).
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"\n[ERROR] Feature file not found at: {filepath}\n"
            "Please run the feature extraction step first:\n"
            "    python src/features.py"
        )

    df = pd.read_csv(filepath)
    print(f"[load_features] Loaded {len(df):,} rows from '{filepath}'")
    print(f"[load_features] Columns: {list(df.columns)}")

    # X = every column except the label column
    # These are the 7 numerical features we computed in features.py
    X = df.drop(columns=[LABEL_COLUMN])

    # y = the label column only  (1 = AMP, 0 = Non-AMP)
    y = df[LABEL_COLUMN]

    print(f"[load_features] Feature matrix shape : {X.shape}  "
          f"(rows=samples, cols=features)")
    print(f"[load_features] Label distribution   : "
          f"Non-AMP (0)={int((y == 0).sum()):,}  "
          f"AMP (1)={int((y == 1).sum()):,}")

    return X, y


# ---------------------------------------------------------------------------
# Step 2 — Train / test split
# ---------------------------------------------------------------------------

def split_data(X, y):
    """
    Split features and labels into training and test sets.

    Uses:
      - 80 % training  / 20 % test
      - Stratified splitting  — preserves the AMP/Non-AMP ratio in both sets
      - Fixed random_state    — same split every time the script runs

    Parameters
    ----------
    X : pd.DataFrame  — full feature matrix
    y : pd.Series     — full label vector

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,           # preserve class proportions in both splits
        random_state=RANDOM_STATE,
    )

    print(f"\n[split_data] Training set : {len(X_train):,} samples")
    print(f"[split_data] Test set     : {len(X_test):,} samples")
    print(f"[split_data] Train AMP ratio : "
          f"{int((y_train == 1).sum()):,} AMP / "
          f"{int((y_train == 0).sum()):,} Non-AMP")
    print(f"[split_data] Test  AMP ratio : "
          f"{int((y_test == 1).sum()):,} AMP / "
          f"{int((y_test == 0).sum()):,} Non-AMP")

    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# Step 3 — Model training
# ---------------------------------------------------------------------------

def train_logistic_regression(X_train, y_train) -> LogisticRegression:
    """
    Train a Logistic Regression classifier.

    Logistic Regression fits a linear decision boundary between AMP and
    Non-AMP by learning a weight for each feature.  It outputs a
    probability — if the probability of AMP > 0.5 the sequence is
    classified as AMP.

    Hyperparameters used:
      max_iter=1000  — maximum number of optimisation steps (increased
                       from the default 100 to ensure convergence on this
                       dataset size)
      random_state   — for reproducibility

    Parameters
    ----------
    X_train : pd.DataFrame  — training features
    y_train : pd.Series     — training labels

    Returns
    -------
    LogisticRegression
        The fitted model.
    """
    print("\n[train_logistic_regression] Training Logistic Regression...")

    model = LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)

    print("[train_logistic_regression] Done.")
    return model


def train_random_forest(X_train, y_train) -> RandomForestClassifier:
    """
    Train a Random Forest classifier.

    A Random Forest builds many Decision Trees on random subsets of the
    training data (this is called 'bagging').  Each tree votes on a
    prediction, and the majority vote is the final answer.  Because many
    different trees vote, the model is much more robust than a single
    Decision Tree.

    Hyperparameters used:
      n_estimators=100  — number of trees in the forest (100 is a good
                          default for a dataset of this size)
      random_state      — ensures the same trees are grown every run

    Parameters
    ----------
    X_train : pd.DataFrame  — training features
    y_train : pd.Series     — training labels

    Returns
    -------
    RandomForestClassifier
        The fitted model.
    """
    print("\n[train_random_forest] Training Random Forest (100 trees)...")

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)

    print("[train_random_forest] Done.")
    return model


def train_svm(X_train, y_train) -> SVC:
    """
    Train a Support Vector Machine (SVM) classifier.

    An SVM finds the hyperplane (decision boundary) that maximises the
    margin — the gap between the closest AMP and the closest Non-AMP
    sequence in feature space.  The 'RBF' kernel allows the SVM to
    learn a curved (non-linear) boundary when a straight line cannot
    cleanly separate the two classes.

    We wrap the SVM in CalibratedClassifierCV so that it can produce
    probability estimates (needed later in the evaluation step for
    ROC-AUC). This is the sklearn-recommended approach since version 1.9.

    Hyperparameters used:
      kernel='rbf'  — Radial Basis Function kernel; handles non-linear
                      separation (standard, well-performing default)

    Parameters
    ----------
    X_train : pd.DataFrame  — training features
    y_train : pd.Series     — training labels

    Returns
    -------
    CalibratedClassifierCV
        A calibrated SVM that supports predict_proba().
    """
    print("\n[train_svm] Training SVM (RBF kernel)...")

    # CalibratedClassifierCV wraps SVC and adds probability calibration
    # using cross-validation internally.  It exposes predict_proba()
    # which is needed for ROC-AUC computation in the evaluation step.
    svc   = SVC(kernel="rbf", random_state=RANDOM_STATE)
    model = CalibratedClassifierCV(svc)
    model.fit(X_train, y_train)

    print("[train_svm] Done.")
    return model


# ---------------------------------------------------------------------------
# Step 4 — Save models
# ---------------------------------------------------------------------------

def save_model(model, filepath: str, name: str) -> None:
    """
    Serialise a trained scikit-learn model to disk using joblib.

    joblib is preferred over Python's built-in pickle for scikit-learn
    models because it is faster and more memory-efficient when models
    contain large NumPy arrays (which Random Forest does).

    Parameters
    ----------
    model    : a fitted scikit-learn estimator
    filepath : str   — full path to the output .pkl file
    name     : str   — human-readable model name for the log message
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(model, filepath)
    print(f"[save_model] Saved {name} -> '{filepath}'")


# ---------------------------------------------------------------------------
# Step 5 — Full training pipeline
# ---------------------------------------------------------------------------

def run_training() -> None:
    """
    Orchestrate the full training pipeline:
      1. Load feature data
      2. Split into train / test sets
      3. Train Logistic Regression, Random Forest, SVM
      4. Save all three models to the models/ directory
      5. Save the test split for use in evaluation
    """
    print("=" * 60)
    print("  AMP Classifier — Model Training")
    print("=" * 60)

    # Load features and labels
    X, y = load_features()

    # Split into train / test
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Train all three models
    lr_model  = train_logistic_regression(X_train, y_train)
    rf_model  = train_random_forest(X_train, y_train)
    svm_model = train_svm(X_train, y_train)

    # Save trained models
    print()
    save_model(lr_model,  LR_MODEL_PATH,  "Logistic Regression")
    save_model(rf_model,  RF_MODEL_PATH,  "Random Forest")
    save_model(svm_model, SVM_MODEL_PATH, "SVM")

    # Save the test split so the evaluation script uses the identical data
    # without re-splitting (which would produce a different test set).
    joblib.dump(X_test,  X_TEST_PATH)
    joblib.dump(y_test,  Y_TEST_PATH)
    print(f"[save_model] Saved test split  -> '{X_TEST_PATH}'")
    print(f"[save_model] Saved test labels -> '{Y_TEST_PATH}'")

    print("\n" + "=" * 60)
    print("  Training complete. Models saved to models/")
    print("=" * 60)
    print("\n  models/logistic_regression.pkl")
    print("  models/random_forest.pkl")
    print("  models/svm.pkl")
    print("  models/X_test.pkl")
    print("  models/y_test.pkl")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_training()
