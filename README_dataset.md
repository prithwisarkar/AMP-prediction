# Dataset Documentation

## Source

This project uses the publicly available **AMPlify balanced dataset**.

| Field | Details |
|---|---|
| **Repository** | https://github.com/BirolLab/AMPlify |
| **Authors** | Chenkai Li, Mehdi Rahimian, Jens Langner, Inanc Birol |
| **License** | GNU General Public License v3.0 |
| **Paper** | Li C. et al. (2022) *AMPlify: attentive deep learning model for discovery of novel antimicrobial peptides effective against WHO priority pathogens.* BMC Genomics 23, 77. https://doi.org/10.1186/s12864-022-08310-4 |

> **Important**: We use **only the dataset** from AMPlify. We do NOT use
> the AMPlify deep-learning model. Our project uses classical ML:
> Logistic Regression, Random Forest, and SVM.

---

## Source FASTA Files Used

The four files downloaded are from the `data/` folder of the AMPlify repository:

| File | Label | Description |
|---|---|---|
| `AMPlify_AMP_train_common.fa` | `1` (AMP) | AMP sequences, training split |
| `AMPlify_AMP_test_common.fa` | `1` (AMP) | AMP sequences, test split |
| `AMPlify_non_AMP_train_balanced.fa` | `0` (Non-AMP) | Non-AMP sequences, training split (balanced) |
| `AMPlify_non_AMP_test_balanced.fa` | `0` (Non-AMP) | Non-AMP sequences, test split (balanced) |

### Why not the imbalanced files?

The AMPlify repository also provides `AMPlify_non_AMP_train_imbalanced.fa` and
`AMPlify_non_AMP_test_imbalanced.fa`. These are intentionally excluded because:

- They contain far more non-AMP sequences than AMP sequences.
- Training on imbalanced data causes the classifier to be biased toward predicting
  "non-AMP" for almost everything, as that is the path to high raw accuracy.
- The balanced files give an approximately equal number of examples from each class,
  which is the correct starting point for Logistic Regression, Random Forest, and SVM.

---

## Output Format

All four FASTA files are merged and saved as:

```
data/raw/amp_dataset.csv
```

With exactly two columns:

| Column | Type | Description |
|---|---|---|
| `sequence` | string | Peptide amino acid sequence (uppercase, standard letters only) |
| `label` | int | `1` = AMP, `0` = Non-AMP |

---

## How to Reproduce

Run the download script from the project root:

```bash
python src/download_dataset.py
```

Then run preprocessing and feature extraction:

```bash
python src/preprocess.py
python src/features.py
```

## Required Format

Place your dataset at:

```
data/raw/amp_dataset.csv
```

The CSV must contain **exactly these two columns**:

| Column     | Type   | Description                          |
|------------|--------|--------------------------------------|
| `sequence` | string | Peptide amino acid sequence (e.g. `ACDEFG`) |
| `label`    | int    | `1` = AMP (Antimicrobial), `0` = Non-AMP |

### Example rows

```
sequence,label
GIGKFLKKAKKFGKAFVKILKK,1
ACDEFGHIKLMNPQRSTVWY,0
KWKLFKKIEKVGQNIRDGIVKAGPAVAVVGQATQIAK,1
```

---

## Where to Download Real AMP Data

The following are well-known, publicly available AMP databases:

### 1. DBAASP (Recommended for beginners)
- **URL**: https://dbaasp.org/
- Contains thousands of experimentally validated AMPs
- Allows CSV export after filtering

### 2. APD3 — Antimicrobial Peptide Database
- **URL**: https://aps.unmc.edu/
- One of the most established AMP databases
- Download the full peptide list as a text/CSV file

### 3. DRAMP — Data Repository of Antimicrobial Peptides
- **URL**: http://dramp.cpu-bioinfor.org/
- Contains both AMP and non-AMP (control) sequences
- Directly downloadable as CSV

### 4. UniProt (for Non-AMP sequences)
- **URL**: https://www.uniprot.org/
- Search for reviewed proteins NOT annotated as antimicrobial
- Use as negative (Non-AMP, label=0) examples

---

## Quick Start with a Small Test File

To test the pipeline before getting the real data, create a small CSV manually:

```
sequence,label
ACDEFGHIKLMNPQRSTVWY,0
GIGKFLKKAKKFGKAFVKILKK,1
KWKLFKKIEKVGQNIRDGIVKAGPAVAVVGQATQIAK,1
FLPIIAEIAESI,0
MAGAININ,1
```

Save it as `data/raw/amp_dataset.csv` and run:

```bash
python src/preprocess.py
```

---

## Notes

- Sequences must use only the **20 standard amino acid letters**: `A C D E F G H I K L M N P Q R S T V W Y`
- Sequences with non-standard characters (e.g. `X`, `B`, `U`, `Z`) will be automatically removed
- Duplicate sequences are automatically removed (first occurrence is kept)
