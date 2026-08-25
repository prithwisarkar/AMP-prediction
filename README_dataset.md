# Dataset Setup Guide

This project requires a binary classification dataset of peptide sequences.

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
