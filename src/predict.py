"""
predict.py
==========
Prediction module for the AMP (Antimicrobial Peptide) classifier.

Loads the trained Random Forest model and predicts whether a given
peptide sequence is an AMP (Antimicrobial Peptide) or not.

Model used
----------
  models/random_forest.pkl
  Best-performing model: F1-score = 0.8294 on the held-out test set.

Usage
-----
Command line (single sequence):
    python src/predict.py "KWKLFKKIGAVLKVL"

Import in another script:
    from src.predict import predict_peptide
    result = predict_peptide("KWKLFKKIGAVLKVL")
    print(result)
"""

import os
import sys

import joblib
import pandas as pd

# Import extract_features from our own features module.
# This is critical: we must use the EXACT same function that was used
# to create the training data. If any constant (e.g. hydrophobicity
# scale, hydrophobic residues) were defined differently here, the model
# would receive different numbers than it was trained on.
from features import extract_features
from preprocess import STANDARD_AMINO_ACIDS

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH      = os.path.join(PROJECT_ROOT, "models", "random_forest.pkl")

# The feature columns in EXACTLY the same order as features.csv.
# The Random Forest learned splits like "if sequence_length > 20" using
# column position. If the order changes, column 0 is still read as
# sequence_length even if we put net_charge there — wrong prediction.
FEATURE_COLUMNS = [
    "sequence_length",
    "positive_count",
    "negative_count",
    "net_charge",
    "hydrophobic_count",
    "hydrophobic_fraction",
    "average_hydrophobicity",
]

# Human-readable label names
LABEL_NAMES = {0: "Non-AMP", 1: "AMP"}


# ---------------------------------------------------------------------------
# Step 1 — Load the model (once, at module level)
# ---------------------------------------------------------------------------

def load_model(model_path: str = MODEL_PATH):
    """
    Load the saved Random Forest model from disk using joblib.

    joblib.load() deserialises the .pkl file back into the exact
    Python object that was saved — a fitted RandomForestClassifier
    with all 100 trained decision trees intact.

    After loading, the model is ready to call .predict() and
    .predict_proba() immediately, with no retraining needed.

    Parameters
    ----------
    model_path : str
        Path to the saved .pkl file.

    Returns
    -------
    Fitted RandomForestClassifier.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"\n[ERROR] Model not found: {model_path}\n"
            "Please train the model first:\n"
            "    python src/train.py"
        )
    return joblib.load(model_path)


# ---------------------------------------------------------------------------
# Step 2 — Validate input sequence
# ---------------------------------------------------------------------------

def validate_sequence(sequence: str) -> str:
    """
    Validate and normalise a peptide sequence before prediction.

    Checks performed:
      1. Not empty
      2. Uppercase conversion
      3. Strip whitespace
      4. Contains only the 20 standard amino-acid one-letter codes

    Parameters
    ----------
    sequence : str
        Raw input string from the user.

    Returns
    -------
    str
        Cleaned, uppercase sequence ready for feature extraction.

    Raises
    ------
    ValueError
        If the sequence is empty or contains non-standard characters.
    """
    sequence = sequence.strip().upper()

    if not sequence:
        raise ValueError("[ERROR] Sequence is empty. Please provide a valid peptide.")

    invalid_chars = [ch for ch in sequence if ch not in STANDARD_AMINO_ACIDS]
    if invalid_chars:
        raise ValueError(
            f"[ERROR] Sequence contains invalid characters: "
            f"{sorted(set(invalid_chars))}\n"
            f"Only the 20 standard amino acid letters are allowed:\n"
            f"A C D E F G H I K L M N P Q R S T V W Y"
        )

    return sequence


# ---------------------------------------------------------------------------
# Step 3 — Convert sequence to a one-row feature DataFrame
# ---------------------------------------------------------------------------

def sequence_to_features(sequence: str) -> pd.DataFrame:
    """
    Extract the 7 numerical features from one sequence and return them
    as a single-row DataFrame with column names matching the training data.

    WHY a DataFrame (not just a list)?
    -----------------------------------
    scikit-learn models remember the feature names they were trained on.
    Passing a plain numpy array would lose the column names and could
    silently misalign features. Using a DataFrame with the exact same
    column names and order as features.csv guarantees correct alignment.

    Parameters
    ----------
    sequence : str
        A validated, uppercase peptide sequence.

    Returns
    -------
    pd.DataFrame
        Shape (1, 7) — one row, seven named feature columns.
    """
    # extract_features() returns a dict like:
    # {"sequence_length": 15, "positive_count": 5, ..., "average_hydrophobicity": 1.2}
    feature_dict = extract_features(sequence)

    # Build a one-row DataFrame.
    # We pass columns=FEATURE_COLUMNS to enforce the exact order.
    # If extract_features ever returned keys in a different order,
    # this line would still produce the correct column arrangement.
    df = pd.DataFrame([feature_dict], columns=FEATURE_COLUMNS)
    return df


# ---------------------------------------------------------------------------
# Step 4 — Run prediction
# ---------------------------------------------------------------------------

def predict_peptide(sequence: str, model=None) -> dict:
    """
    Predict whether a peptide sequence is an AMP or Non-AMP.

    This is the main function. It:
      1. Validates the sequence
      2. Extracts the 7 features
      3. Runs model.predict() to get the class label (0 or 1)
      4. Runs model.predict_proba() to get confidence scores
      5. Returns a structured result dictionary

    What is predict_proba?
    ----------------------
    Random Forest builds 100 decision trees. Each tree votes for a class.
    predict_proba() returns the fraction of trees that voted for each class:
      [0.18, 0.82]  → 18% of trees voted Non-AMP, 82% voted AMP
    predict()       returns the majority vote (the class with higher fraction).
    The probability gives us confidence, not just a binary yes/no.

    Parameters
    ----------
    sequence : str
        Raw peptide sequence from the user. Case-insensitive.
    model : fitted RandomForestClassifier, optional
        Pass a pre-loaded model to avoid re-loading from disk on every call.
        If None, loads from MODEL_PATH automatically.

    Returns
    -------
    dict
        {
            "sequence"        : str   -- the cleaned input sequence
            "prediction"      : str   -- "AMP" or "Non-AMP"
            "label"           : int   -- 1 (AMP) or 0 (Non-AMP)
            "amp_probability" : float -- confidence the model is AMP (0 to 1)
            "features"        : dict  -- the 7 extracted feature values
        }

    Raises
    ------
    ValueError
        If the sequence is empty or contains invalid characters.
    """
    # Load model if not provided
    if model is None:
        model = load_model()

    # Validate and clean the sequence
    clean_seq = validate_sequence(sequence)

    # Convert sequence to a one-row feature DataFrame
    X = sequence_to_features(clean_seq)

    # model.predict() returns an array like [1] or [0]
    label = int(model.predict(X)[0])

    # model.predict_proba() returns an array like [[0.18, 0.82]]
    # Column 0 = probability of Non-AMP (class 0)
    # Column 1 = probability of AMP     (class 1)
    probabilities  = model.predict_proba(X)[0]
    amp_probability = round(float(probabilities[1]), 4)

    return {
        "sequence"        : clean_seq,
        "prediction"      : LABEL_NAMES[label],
        "label"           : label,
        "amp_probability" : amp_probability,
        "features"        : X.iloc[0].to_dict(),
    }


# ---------------------------------------------------------------------------
# Step 5 — Pretty print result
# ---------------------------------------------------------------------------

def print_result(result: dict) -> None:
    """
    Print a human-readable prediction result to the terminal.

    Parameters
    ----------
    result : dict  -- returned by predict_peptide()
    """
    pred  = result["prediction"]
    prob  = result["amp_probability"]
    label = result["label"]

    # Confidence bar: shows how strong the prediction is
    bar_filled = int(prob * 20)
    bar        = "#" * bar_filled + "-" * (20 - bar_filled)

    print("\n" + "=" * 55)
    print("  AMP Prediction Result")
    print("=" * 55)
    print(f"  Sequence    : {result['sequence']}")
    print(f"  Length      : {len(result['sequence'])} amino acids")
    print(f"\n  Prediction  : {pred}  (label = {label})")
    print(f"  AMP Prob    : {prob:.4f}  [{bar}]")
    print(f"  Non-AMP Prob: {1 - prob:.4f}")
    print(f"\n  Extracted Features:")

    feat = result["features"]
    print(f"    sequence_length       : {feat['sequence_length']}")
    print(f"    positive_count (K,R)  : {feat['positive_count']}")
    print(f"    negative_count (D,E)  : {feat['negative_count']}")
    print(f"    net_charge            : {feat['net_charge']}")
    print(f"    hydrophobic_count     : {feat['hydrophobic_count']}")
    print(f"    hydrophobic_fraction  : {feat['hydrophobic_fraction']}")
    print(f"    avg hydrophobicity    : {feat['average_hydrophobicity']}")
    print("=" * 55)


# ---------------------------------------------------------------------------
# Entry point — command-line usage
# ---------------------------------------------------------------------------

def main():
    """
    Command-line interface for predict.py.

    Usage:
        python src/predict.py "KWKLFKKIGAVLKVL"

    If no sequence is provided, a built-in example is used.
    """
    # Use argument from command line, or fall back to a demo sequence
    if len(sys.argv) >= 2:
        input_sequence = sys.argv[1]
    else:
        # Magainin-2: a well-known, real AMP from frog skin
        input_sequence = "GIGKFLHSAKKFGKAFVGEIMNS"
        print("[INFO] No sequence provided. Using demo sequence (Magainin-2 analog).")

    try:
        # Load the model once
        model = load_model()
        print(f"[INFO] Model loaded: {os.path.relpath(MODEL_PATH)}")

        # Run prediction
        result = predict_peptide(input_sequence, model=model)

        # Display result
        print_result(result)

    except (FileNotFoundError, ValueError) as e:
        print(str(e))
        sys.exit(1)


if __name__ == "__main__":
    main()
