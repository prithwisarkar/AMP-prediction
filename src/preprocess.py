"""
preprocess.py
=============
Data-loading and preprocessing pipeline for the AMP (Antimicrobial Peptide)
binary classification dataset.

Expected input  : data/raw/amp_dataset.csv
                  Columns: sequence (str), label (int 0 or 1)

Output          : data/processed/cleaned_amp_dataset.csv

Usage
-----
Run directly from the project root:

    python src/preprocess.py

Or import individual functions in a notebook or other script:

    from src.preprocess import run_pipeline
    df = run_pipeline()
"""

import os
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

# Project root is one level above the src/ folder
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "raw", "amp_dataset.csv")
PROCESSED_DATA_PATH = os.path.join(
    PROJECT_ROOT, "data", "processed", "cleaned_amp_dataset.csv"
)

# The 20 standard amino acid one-letter codes
STANDARD_AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")


# ---------------------------------------------------------------------------
# Step 1 — Load
# ---------------------------------------------------------------------------

def load_dataset(filepath: str = RAW_DATA_PATH) -> pd.DataFrame:
    """
    Load the raw AMP dataset from a CSV file.

    Parameters
    ----------
    filepath : str
        Path to the CSV file. Defaults to data/raw/amp_dataset.csv.

    Returns
    -------
    pd.DataFrame
        Raw DataFrame with at least 'sequence' and 'label' columns.

    Raises
    ------
    FileNotFoundError
        If the CSV file does not exist at the given path.
    ValueError
        If the required columns ('sequence', 'label') are missing.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"\n[ERROR] Dataset not found at: {filepath}\n"
            "Please download the AMP dataset and place it at that path.\n"
            "See README_dataset.md for instructions on where to get the data."
        )

    df = pd.read_csv(filepath)
    print(f"[load_dataset]     Loaded {len(df):,} rows from '{filepath}'")

    # Check that the required columns are present
    required_columns = {"sequence", "label"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(
            f"[ERROR] The CSV is missing required columns: {missing}\n"
            "The file must contain exactly a 'sequence' column and a 'label' column."
        )

    return df


# ---------------------------------------------------------------------------
# Step 2 — Clean sequences
# ---------------------------------------------------------------------------

def clean_sequences(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the 'sequence' column:
      - Strip leading/trailing whitespace
      - Convert to uppercase
      - Drop rows where 'sequence' is empty or missing (NaN)

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with a 'sequence' column.

    Returns
    -------
    pd.DataFrame
        DataFrame with cleaned sequences and no missing values.
    """
    before = len(df)

    # Convert to string first (guards against accidental numeric values)
    df = df.copy()
    df["sequence"] = df["sequence"].astype(str).str.strip().str.upper()

    # Treat the string "nan" (result of converting float NaN) as missing
    df = df[df["sequence"].notna() & (df["sequence"] != "") & (df["sequence"] != "NAN")]

    after = len(df)
    removed = before - after
    print(f"[clean_sequences]  Removed {removed:,} rows with missing/empty sequences. "
          f"Remaining: {after:,}")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Step 3 — Remove duplicates
# ---------------------------------------------------------------------------

def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove rows that have an identical 'sequence' value.

    Only the first occurrence of each sequence is kept.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with a 'sequence' column.

    Returns
    -------
    pd.DataFrame
        DataFrame with duplicate sequences removed.
    """
    before = len(df)
    df = df.drop_duplicates(subset=["sequence"], keep="first")
    after = len(df)
    removed = before - after
    print(f"[remove_duplicates] Removed {removed:,} duplicate sequences. "
          f"Remaining: {after:,}")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Step 4 — Validate amino acid letters
# ---------------------------------------------------------------------------

def validate_amino_acids(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep only sequences that are composed entirely of the 20 standard
    amino acid one-letter codes: A C D E F G H I K L M N P Q R S T V W Y

    Any sequence containing numbers, spaces, special characters, or
    non-standard letters (e.g. B, J, O, U, X, Z) is removed.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with a 'sequence' column.

    Returns
    -------
    pd.DataFrame
        DataFrame containing only valid amino acid sequences.
    """
    def is_valid(seq: str) -> bool:
        return all(char in STANDARD_AMINO_ACIDS for char in seq)

    before = len(df)
    valid_mask = df["sequence"].apply(is_valid)
    df = df[valid_mask]
    after = len(df)
    removed = before - after
    print(f"[validate_amino_acids] Removed {removed:,} sequences with non-standard "
          f"characters. Remaining: {after:,}")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Step 5 — Validate labels
# ---------------------------------------------------------------------------

def validate_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure the 'label' column contains only binary values: 0 or 1.

      1 = AMP     (Antimicrobial Peptide)
      0 = Non-AMP

    Rows with any other label value are removed.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with a 'label' column.

    Returns
    -------
    pd.DataFrame
        DataFrame with only 0 and 1 labels.
    """
    before = len(df)

    # Coerce to numeric; non-numeric values become NaN
    df = df.copy()
    df["label"] = pd.to_numeric(df["label"], errors="coerce")

    # Keep only rows with label == 0 or label == 1
    valid_mask = df["label"].isin([0, 1])
    df = df[valid_mask]
    df["label"] = df["label"].astype(int)  # ensure integer dtype

    after = len(df)
    removed = before - after
    print(f"[validate_labels]  Removed {removed:,} rows with invalid labels. "
          f"Remaining: {after:,}")

    # Print class distribution
    counts = df["label"].value_counts().sort_index()
    print(f"[validate_labels]  Class distribution -> "
          f"Non-AMP (0): {counts.get(0, 0):,}  |  AMP (1): {counts.get(1, 0):,}")

    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Step 6 — Save
# ---------------------------------------------------------------------------

def save_cleaned_data(df: pd.DataFrame, filepath: str = PROCESSED_DATA_PATH) -> None:
    """
    Save the cleaned DataFrame to a CSV file.

    The output directory is created automatically if it does not exist.

    Parameters
    ----------
    df : pd.DataFrame
        The cleaned DataFrame to save.
    filepath : str
        Destination path. Defaults to data/processed/cleaned_amp_dataset.csv.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=False)
    print(f"[save_cleaned_data] Saved {len(df):,} rows to '{filepath}'")


# ---------------------------------------------------------------------------
# Step 7 — Pipeline orchestrator
# ---------------------------------------------------------------------------

def run_pipeline(
    input_path: str = RAW_DATA_PATH,
    output_path: str = PROCESSED_DATA_PATH,
) -> pd.DataFrame:
    """
    Run the full preprocessing pipeline end-to-end.

    Steps executed in order:
      1. Load raw CSV
      2. Clean sequences (uppercase, strip, drop nulls)
      3. Remove duplicate sequences
      4. Validate amino acid characters
      5. Validate labels (must be 0 or 1)
      6. Save cleaned data to disk

    Parameters
    ----------
    input_path : str
        Path to the raw CSV. Defaults to data/raw/amp_dataset.csv.
    output_path : str
        Path to save the cleaned CSV. Defaults to data/processed/cleaned_amp_dataset.csv.

    Returns
    -------
    pd.DataFrame
        The final cleaned DataFrame (also saved to disk).
    """
    print("=" * 60)
    print("  AMP Dataset Preprocessing Pipeline")
    print("=" * 60)

    df = load_dataset(input_path)
    df = clean_sequences(df)
    df = remove_duplicates(df)
    df = validate_amino_acids(df)
    df = validate_labels(df)
    save_cleaned_data(df, output_path)

    print("=" * 60)
    print(f"  Pipeline complete. Final dataset: {len(df):,} samples")
    print("=" * 60)

    return df


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_pipeline()
