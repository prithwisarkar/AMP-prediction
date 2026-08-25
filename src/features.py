"""
features.py
===========
Feature extraction module for the AMP (Antimicrobial Peptide) classifier.

Converts each cleaned peptide sequence into a set of 7 numerical features
that encode the three key biological properties of AMPs:

  1. Length            -> sequence_length
  2. Charge            -> positive_count, negative_count, net_charge
  3. Hydrophobicity    -> hydrophobic_count, hydrophobic_fraction,
                         average_hydrophobicity

Expected input  : data/processed/cleaned_amp_dataset.csv
                  Columns: sequence (str), label (int 0 or 1)

Output          : data/processed/features.csv
                  Columns: all 7 features + label

Usage
-----
Run directly from the project root:

    python src/features.py

Or import individual functions:

    from src.features import extract_features, create_feature_dataset
    features = extract_features("GIGKFLKKAKKFGKAFVKILKK")
    print(features)
"""

import os
import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CLEANED_DATA_PATH = os.path.join(
    PROJECT_ROOT, "data", "processed", "cleaned_amp_dataset.csv"
)
FEATURES_DATA_PATH = os.path.join(
    PROJECT_ROOT, "data", "processed", "features.csv"
)

# ---------------------------------------------------------------------------
# Biochemistry constants
# ---------------------------------------------------------------------------

# Positively charged amino acids at physiological pH (~7.4)
# K = Lysine   (side chain has -NH3+ group, always positive)
# R = Arginine (side chain has guanidinium group, always positive)
POSITIVE_RESIDUES = set("KR")

# Negatively charged amino acids at physiological pH (~7.4)
# D = Aspartic acid  (side chain has -COO- group, always negative)
# E = Glutamic acid  (side chain has -COO- group, always negative)
NEGATIVE_RESIDUES = set("DE")

# Hydrophobic amino acids — residues that prefer to hide from water
# These are the amino acids with non-polar, water-repelling side chains.
# Source: standard biochemistry classification (Lehninger, Stryer)
#   A = Alanine      (small, non-polar)
#   V = Valine       (branched, non-polar)
#   I = Isoleucine   (branched, non-polar)
#   L = Leucine      (branched, non-polar)
#   M = Methionine   (sulfur-containing, non-polar)
#   F = Phenylalanine (aromatic, very hydrophobic)
#   W = Tryptophan   (aromatic, very hydrophobic)
#   P = Proline      (cyclic, non-polar)
HYDROPHOBIC_RESIDUES = set("AVILMFWP")

# Kyte-Doolittle hydrophobicity scale (1982)
# This is the most widely cited, simple scale for estimating
# how hydrophobic each amino acid is.
# Positive value  = prefers to be buried inside (hydrophobic)
# Negative value  = prefers to be on the surface (hydrophilic)
# Source: Kyte J, Doolittle RF. J Mol Biol. 1982;157(1):105-132.
HYDROPHOBICITY_SCALE = {
    "A":  1.8,   # Alanine
    "R": -4.5,   # Arginine
    "N": -3.5,   # Asparagine
    "D": -3.5,   # Aspartic acid
    "C":  2.5,   # Cysteine
    "Q": -3.5,   # Glutamine
    "E": -3.5,   # Glutamic acid
    "G": -0.4,   # Glycine
    "H": -3.2,   # Histidine
    "I":  4.5,   # Isoleucine
    "L":  3.8,   # Leucine
    "K": -3.9,   # Lysine
    "M":  1.9,   # Methionine
    "F":  2.8,   # Phenylalanine
    "P": -1.6,   # Proline
    "S": -0.8,   # Serine
    "T": -0.7,   # Threonine
    "W": -0.9,   # Tryptophan
    "Y": -1.3,   # Tyrosine
    "V":  4.2,   # Valine
}


# ---------------------------------------------------------------------------
# Core feature extraction — one sequence at a time
# ---------------------------------------------------------------------------

def extract_features(sequence: str) -> dict:
    """
    Extract 7 numerical features from a single peptide sequence.

    All features are computed from first principles using only basic
    Python arithmetic — no external libraries.

    Parameters
    ----------
    sequence : str
        A peptide sequence using uppercase one-letter amino acid codes.
        Example: "GIGKFLKKAKKFGKAFVKILKK"

    Returns
    -------
    dict
        A dictionary with exactly 7 keys:
        {
            "sequence_length"       : int,
            "positive_count"        : int,
            "negative_count"        : int,
            "net_charge"            : int,
            "hydrophobic_count"     : int,
            "hydrophobic_fraction"  : float,
            "average_hydrophobicity": float,
        }

    Notes
    -----
    - net_charge = positive_count - negative_count
    - hydrophobic_fraction = hydrophobic_count / sequence_length
    - average_hydrophobicity is computed using the Kyte-Doolittle scale
    """
    # --- Feature 1: sequence_length ---
    # Simply count the total number of amino acids in the peptide.
    sequence_length = len(sequence)

    # --- Feature 2: positive_count ---
    # Count every K (Lysine) and R (Arginine) in the sequence.
    # These residues carry a positive charge at physiological pH.
    positive_count = sum(1 for aa in sequence if aa in POSITIVE_RESIDUES)

    # --- Feature 3: negative_count ---
    # Count every D (Aspartic acid) and E (Glutamic acid).
    # These residues carry a negative charge at physiological pH.
    negative_count = sum(1 for aa in sequence if aa in NEGATIVE_RESIDUES)

    # --- Feature 4: net_charge ---
    # Net charge = total positive charges minus total negative charges.
    # AMPs typically have a high positive net charge (+2 to +9)
    # because bacterial membranes are negatively charged.
    net_charge = positive_count - negative_count

    # --- Feature 5: hydrophobic_count ---
    # Count every amino acid that belongs to the hydrophobic set.
    # AMPs use hydrophobic residues to insert into and disrupt
    # bacterial membranes.
    hydrophobic_count = sum(1 for aa in sequence if aa in HYDROPHOBIC_RESIDUES)

    # --- Feature 6: hydrophobic_fraction ---
    # What fraction of the peptide is hydrophobic?
    # Formula: hydrophobic_count / sequence_length
    # We round to 4 decimal places for readability.
    hydrophobic_fraction = round(hydrophobic_count / sequence_length, 4)

    # --- Feature 7: average_hydrophobicity ---
    # Look up the Kyte-Doolittle score for each amino acid in the sequence,
    # then compute the arithmetic mean (sum / count).
    # This gives a single number summarising how hydrophobic the whole
    # peptide is on average.
    kd_scores = [HYDROPHOBICITY_SCALE[aa] for aa in sequence]
    average_hydrophobicity = round(sum(kd_scores) / sequence_length, 4)

    return {
        "sequence_length"       : sequence_length,
        "positive_count"        : positive_count,
        "negative_count"        : negative_count,
        "net_charge"            : net_charge,
        "hydrophobic_count"     : hydrophobic_count,
        "hydrophobic_fraction"  : hydrophobic_fraction,
        "average_hydrophobicity": average_hydrophobicity,
    }


# ---------------------------------------------------------------------------
# Dataset-level feature extraction
# ---------------------------------------------------------------------------

def create_feature_dataset(
    input_path: str = CLEANED_DATA_PATH,
    output_path: str = FEATURES_DATA_PATH,
) -> pd.DataFrame:
    """
    Load the cleaned AMP dataset, extract features for every sequence,
    and save the numerical feature matrix to a CSV file.

    Steps:
      1. Load the cleaned CSV (sequence + label columns)
      2. Apply extract_features() to every sequence
      3. Combine the feature columns with the original label column
      4. Save the resulting DataFrame to data/processed/features.csv

    Parameters
    ----------
    input_path : str
        Path to the cleaned CSV file.
        Defaults to data/processed/cleaned_amp_dataset.csv.
    output_path : str
        Path to save the feature CSV file.
        Defaults to data/processed/features.csv.

    Returns
    -------
    pd.DataFrame
        A DataFrame where each row is one peptide and each column is
        one numerical feature, plus the 'label' column.

    Raises
    ------
    FileNotFoundError
        If the cleaned dataset does not exist at input_path.
    """
    print("=" * 60)
    print("  AMP Feature Extraction")
    print("=" * 60)

    # Step 1 — Load cleaned dataset
    if not os.path.exists(input_path):
        raise FileNotFoundError(
            f"\n[ERROR] Cleaned dataset not found at: {input_path}\n"
            "Please run the preprocessing pipeline first:\n"
            "    python src/preprocess.py"
        )

    df = pd.read_csv(input_path)
    print(f"[create_feature_dataset] Loaded {len(df):,} sequences from '{input_path}'")

    # Step 2 — Apply extract_features() to every row
    # pd.Series(extract_features(seq)) converts the returned dict
    # into a single row of named columns.
    # .apply() runs this for every sequence in the column,
    # and the result is a new DataFrame with one row per peptide.
    print("[create_feature_dataset] Extracting features...")
    feature_df = df["sequence"].apply(
        lambda seq: pd.Series(extract_features(seq))
    )

    # Step 3 — Attach the original label column
    # We copy it directly — no modification to labels.
    feature_df["label"] = df["label"].values

    # Step 4 — Save to CSV
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    feature_df.to_csv(output_path, index=False)

    print(f"[create_feature_dataset] Saved {len(feature_df):,} rows to '{output_path}'")
    print(f"[create_feature_dataset] Feature columns: {list(feature_df.columns)}")
    print("=" * 60)
    print("  Feature extraction complete.")
    print("=" * 60)

    return feature_df


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    feature_df = create_feature_dataset()

    # Print a preview of the feature table
    print("\nSample output (first 5 rows):")
    print(feature_df.head().to_string(index=False))

    print("\nFeature summary statistics:")
    print(feature_df.describe().round(3).to_string())
