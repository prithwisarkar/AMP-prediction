# Antimicrobial Peptide (AMP) Prediction

A classical machine-learning project to predict whether a peptide
sequence is an **Antimicrobial Peptide (AMP)** or **non-AMP**.

Built with Python, Pandas, NumPy, scikit-learn, Matplotlib, and Streamlit.
Designed to be simple, readable, and easy to explain line-by-line.

---

## Project Structure

```
amp-prediction-ml/
├── data/
│   ├── raw/          ← Original dataset files (CSV / FASTA). Never modified.
│   └── processed/    ← Cleaned data + extracted features ready for ML.
├── src/              ← Python source modules (validation, features, models, evaluation).
├── models/           ← Saved trained model files (.pkl / .joblib).
├── tests/            ← Unit tests for each src module.
├── app.py            ← Streamlit user interface entry point.
├── requirements.txt  ← Python package dependencies.
├── README.md         ← This file.
└── .gitignore        ← Files/folders excluded from version control.
```

---

## Planned Workflow

```
Peptide Sequence
       ↓
Sequence Validation
       ↓
Feature Extraction
       ↓
ML Models (Logistic Regression / Random Forest / SVM)
       ↓
Model Evaluation
       ↓
Best Model
       ↓
Prediction
       ↓
Streamlit Interface
```

---

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate  # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the Streamlit app
streamlit run app.py
```

---

## Models Used

| Model | Why |
|---|---|
| Logistic Regression | Fast, interpretable baseline |
| Random Forest | Handles non-linearity, gives feature importance |
| SVM | Works well in high-dimensional spaces |

---

## Features Extracted from Peptide Sequences

*(Implemented in a later step)*

- Amino acid composition
- Physicochemical properties (charge, hydrophobicity, molecular weight)
- Sequence length

---

## License

MIT
