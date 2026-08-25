"""
download_dataset.py
===================
Downloads the publicly available AMPlify balanced dataset from GitHub
and converts it into our project's expected CSV format.

Dataset source
--------------
Repository  : https://github.com/BirolLab/AMPlify
Authors     : Chenkai Li, Mehdi Rahimian, Jens Langner, Inanc Birol
License     : GNU General Public License v3.0
Paper       : Li C. et al. (2022) AMPlify: attentive deep learning model
              for discovery of novel antimicrobial peptides effective
              against WHO priority pathogens. BMC Genomics 23, 77.
              https://doi.org/10.1186/s12864-022-08310-4

Source FASTA files used (balanced subset only)
-----------------------------------------------
  1. AMPlify_AMP_train_common.fa      -- AMP sequences, training split
  2. AMPlify_AMP_test_common.fa       -- AMP sequences, test split
  3. AMPlify_non_AMP_train_balanced.fa -- Non-AMP sequences, training split
  4. AMPlify_non_AMP_test_balanced.fa  -- Non-AMP sequences, test split

NOTE: The imbalanced non-AMP files (AMPlify_non_AMP_train_imbalanced.fa
and AMPlify_non_AMP_test_imbalanced.fa) are intentionally NOT used.
See comments in the code for the reason.

Output
------
  data/raw/amp_dataset.csv   -- Columns: sequence, label  (1=AMP, 0=Non-AMP)

Usage
-----
    python src/download_dataset.py

No third-party libraries required.
"""

import os
import urllib.request

import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_PATH  = os.path.join(PROJECT_ROOT, "data", "raw", "amp_dataset.csv")

# ---------------------------------------------------------------------------
# Standard amino-acid alphabet
# ---------------------------------------------------------------------------

STANDARD_AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")

# ---------------------------------------------------------------------------
# Dataset source — four FASTA files from BirolLab/AMPlify (master branch)
# ---------------------------------------------------------------------------

GITHUB_RAW_BASE = (
    "https://raw.githubusercontent.com/BirolLab/AMPlify/master/data/"
)

# Each entry is (filename, label_int)
# Label assignment comes directly from the filename:
#   "AMP"     files → 1 (confirmed antimicrobial peptides)
#   "non_AMP" files → 0 (confirmed non-antimicrobial peptides)
FASTA_SOURCES = [
    ("AMPlify_AMP_train_common.fa",       1),
    ("AMPlify_AMP_test_common.fa",        1),
    ("AMPlify_non_AMP_train_balanced.fa", 0),
    ("AMPlify_non_AMP_test_balanced.fa",  0),
]

# WHY balanced files only?
# The imbalanced files contain many more non-AMP sequences than AMP sequences.
# Training a binary classifier on heavily imbalanced data causes the model
# to learn to predict "non-AMP" for almost everything, because that is the
# easy path to high accuracy. By using the balanced files, we give the model
# an equal number of examples from each class, which is the correct starting
# point for classical ML (Logistic Regression, Random Forest, SVM).


# ---------------------------------------------------------------------------
# Step 1 — FASTA parser
# ---------------------------------------------------------------------------

def parse_fasta_from_text(text: str) -> list:
    """
    Parse a FASTA-formatted string and return a list of sequence strings.

    FASTA format:
        >sequence_id_line        <- starts with ">"
        AMINOACIDSEQUENCE        <- the actual peptide string
        >next_sequence_id
        ANOTHERSEQUENCE
        ...

    This parser:
      - Skips every line that starts with ">"  (the ID/header lines)
      - Collects every other non-empty line as one sequence
      - Converts each sequence to uppercase
      - Strips whitespace from each sequence

    Parameters
    ----------
    text : str
        The raw text content of a FASTA file.

    Returns
    -------
    list of str
        List of peptide sequences (uppercase, stripped).
    """
    sequences = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith(">"):
            # This is a header line — e.g. ">trAMP0001"
            # We discard it completely; we don't need the sequence ID.
            continue
        if line:
            # Any non-empty, non-header line is a sequence
            sequences.append(line.upper())
    return sequences


# ---------------------------------------------------------------------------
# Step 2 — Downloader
# ---------------------------------------------------------------------------

def download_fasta(filename: str) -> str:
    """
    Download a single FASTA file from the AMPlify GitHub repository.

    Uses Python's built-in urllib — no third-party libraries needed.

    Parameters
    ----------
    filename : str
        The FASTA filename (e.g. 'AMPlify_AMP_train_common.fa').

    Returns
    -------
    str
        The raw text content of the downloaded file.

    Raises
    ------
    urllib.error.URLError
        If the network request fails.
    """
    url = GITHUB_RAW_BASE + filename
    print(f"  Downloading: {url}")
    with urllib.request.urlopen(url, timeout=30) as response:
        content = response.read().decode("utf-8")
    return content


# ---------------------------------------------------------------------------
# Step 3 — Inline quality checks
# ---------------------------------------------------------------------------

def is_valid_sequence(seq: str) -> bool:
    """
    Return True if the sequence contains only the 20 standard amino-acid
    one-letter codes and is not empty.

    This is a fast pre-check so that the raw CSV is already clean before
    it reaches src/preprocess.py.

    Parameters
    ----------
    seq : str
        An uppercase amino-acid sequence string.

    Returns
    -------
    bool
    """
    return bool(seq) and all(char in STANDARD_AMINO_ACIDS for char in seq)


# ---------------------------------------------------------------------------
# Step 4 — Main pipeline
# ---------------------------------------------------------------------------

def build_dataset(output_path: str = OUTPUT_PATH) -> pd.DataFrame:
    """
    Download the four AMPlify FASTA files, parse them, clean the sequences,
    and save the result as a CSV file.

    Steps performed:
      1. Download each FASTA file using urllib
      2. Parse FASTA text → list of sequences
      3. Assign label based on the source file name
      4. Combine all sequences into a single DataFrame
      5. Convert to uppercase and strip whitespace (already done in parser)
      6. Remove empty sequences
      7. Validate standard amino-acid characters
      8. Remove exact duplicate sequences
      9. Save to data/raw/amp_dataset.csv
      10. Print a summary

    Parameters
    ----------
    output_path : str
        Where to write the final CSV.

    Returns
    -------
    pd.DataFrame
        The cleaned, labeled dataset.
    """
    print("=" * 60)
    print("  AMPlify Dataset Download and Conversion")
    print("=" * 60)

    all_records = []  # will hold dicts with {"sequence": ..., "label": ...}

    # ------------------------------------------------------------------
    # Download and parse each FASTA file
    # ------------------------------------------------------------------
    for filename, label in FASTA_SOURCES:
        print(f"\n[{label_name(label)}]")
        text = download_fasta(filename)
        sequences = parse_fasta_from_text(text)
        print(f"  Parsed {len(sequences):,} raw sequences from '{filename}'")

        for seq in sequences:
            all_records.append({"sequence": seq, "label": label})

    # ------------------------------------------------------------------
    # Build the initial DataFrame
    # ------------------------------------------------------------------
    df = pd.DataFrame(all_records, columns=["sequence", "label"])
    print(f"\n[build_dataset] Total raw sequences loaded: {len(df):,}")

    # ------------------------------------------------------------------
    # Remove empty sequences
    # (should not occur in AMPlify data, but we check defensively)
    # ------------------------------------------------------------------
    before = len(df)
    df = df[df["sequence"].notna() & (df["sequence"].str.len() > 0)]
    removed_empty = before - len(df)
    if removed_empty > 0:
        print(f"[build_dataset] Removed {removed_empty:,} empty sequences.")

    # ------------------------------------------------------------------
    # Validate standard amino-acid characters
    # Sequences with non-standard characters (X, B, U, Z, etc.) are dropped.
    # ------------------------------------------------------------------
    before = len(df)
    valid_mask = df["sequence"].apply(is_valid_sequence)
    df = df[valid_mask]
    removed_invalid = before - len(df)
    if removed_invalid > 0:
        print(f"[build_dataset] Removed {removed_invalid:,} sequences with "
              f"non-standard amino-acid characters.")

    # ------------------------------------------------------------------
    # Remove exact duplicate sequences
    # Only the first occurrence is kept.
    # WHY: Duplicate sequences artificially inflate a class.
    # If the same peptide appears in both the train and test FASTA files
    # (which can happen because the AMPlify paper drew from overlapping
    # databases), keeping both copies would leak information and bias the
    # model's performance estimate.
    # ------------------------------------------------------------------
    before = len(df)
    df = df.drop_duplicates(subset=["sequence"], keep="first")
    duplicates_removed = before - len(df)
    df = df.reset_index(drop=True)

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)

    # ------------------------------------------------------------------
    # Print summary
    # ------------------------------------------------------------------
    amp_count     = int((df["label"] == 1).sum())
    non_amp_count = int((df["label"] == 0).sum())
    min_len       = int(df["sequence"].str.len().min())
    max_len       = int(df["sequence"].str.len().max())

    print("\n" + "=" * 60)
    print("  Dataset Summary")
    print("=" * 60)
    print(f"  Total sequences     : {len(df):,}")
    print(f"  AMP  (label = 1)    : {amp_count:,}")
    print(f"  Non-AMP (label = 0) : {non_amp_count:,}")
    print(f"  Duplicates removed  : {duplicates_removed:,}")
    print(f"  Min sequence length : {min_len}")
    print(f"  Max sequence length : {max_len}")
    print("=" * 60)
    print(f"\n  Saved to: {output_path}")

    return df


def label_name(label: int) -> str:
    """Return a human-readable name for a label integer."""
    return "AMP (label=1)" if label == 1 else "Non-AMP (label=0)"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    build_dataset()
