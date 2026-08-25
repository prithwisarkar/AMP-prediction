"""
app.py
======
Streamlit user interface for the Antimicrobial Peptide (AMP) Prediction tool.

Connects directly to the existing ML pipeline:
  src/predict.py  -> predict_peptide(), load_model(), validate_sequence()
  src/features.py -> extract_features()  (called inside predict_peptide)
  models/random_forest.pkl -> saved trained model (F1 = 0.8294)

Run with:
    streamlit run app.py
"""

import os
import sys

import streamlit as st

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
# app.py is at the project root. src/ modules (predict, features, preprocess)
# are one level down. We add src/ to sys.path so Python can find them when
# we do `from predict import ...`.
SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from predict import load_model, predict_peptide, validate_sequence  # noqa: E402

# ---------------------------------------------------------------------------
# Page configuration  (must be the first Streamlit call)
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="AMP Prediction",
    page_icon="🧬",
    layout="centered",
)

# ---------------------------------------------------------------------------
# Load model — cached so it is read from disk only once per session
# ---------------------------------------------------------------------------

@st.cache_resource
def get_model():
    """
    Load the trained Random Forest model exactly once.

    @st.cache_resource stores the returned object in memory for the
    lifetime of the Streamlit session.  Without caching, the 18 MB
    model file would be re-read from disk on every button click,
    making the app slow.
    """
    return load_model()


# ---------------------------------------------------------------------------
# UI — Header
# ---------------------------------------------------------------------------

st.title("🧬 Antimicrobial Peptide Prediction")
st.markdown(
    "Enter a peptide sequence to predict whether it is likely to be an "
    "**antimicrobial peptide (AMP)**."
)
st.markdown("---")

# ---------------------------------------------------------------------------
# UI — Model information sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("ℹ️ About")
    st.markdown(
        """
        **Model**: Random Forest Classifier  
        **Test F1-score**: 0.8294  
        **Test Accuracy**: 82.9 %  
        **Training samples**: 6,676  
        **Dataset**: AMPlify (BirolLab), balanced  

        ---
        **Features used**
        - Sequence length
        - Positive charge (K, R)
        - Negative charge (D, E)
        - Net charge
        - Hydrophobic count
        - Hydrophobic fraction
        - Avg hydrophobicity (Kyte-Doolittle)

        ---
        **Label key**  
        🟢 AMP — Antimicrobial Peptide  
        🔴 Non-AMP — Not antimicrobial  
        """
    )

# ---------------------------------------------------------------------------
# UI — Input area
# ---------------------------------------------------------------------------

st.subheader("Enter Peptide Sequence")
st.caption(
    "Use single-letter amino acid codes (A, C, D, E, F, G, H, I, K, L, "
    "M, N, P, Q, R, S, T, V, W, Y). Case-insensitive."
)

sequence_input = st.text_area(
    label="Enter peptide sequence",
    placeholder="e.g. KWKLFKKIGAVLKVL",
    height=100,
    label_visibility="collapsed",   # label shown via st.subheader above
)

predict_button = st.button("🔍 Predict", use_container_width=True, type="primary")

# ---------------------------------------------------------------------------
# UI — Prediction output
# ---------------------------------------------------------------------------

if predict_button:
    raw_sequence = sequence_input.strip()

    # Guard: empty input
    if not raw_sequence:
        st.error("⚠️ Please enter a peptide sequence before clicking Predict.")
        st.stop()

    # Validate and run prediction
    try:
        # validate_sequence raises ValueError for invalid input
        clean_sequence = validate_sequence(raw_sequence)

        # Load model (cached — instantaneous after first call)
        model = get_model()

        # Run the prediction pipeline
        result = predict_peptide(clean_sequence, model=model)

    except ValueError as err:
        st.error(f"⚠️ Invalid sequence: {err}")
        st.stop()

    except FileNotFoundError as err:
        st.error(f"⚠️ {err}")
        st.stop()

    # ------------------------------------------------------------------
    # Display — Prediction verdict
    # ------------------------------------------------------------------
    st.markdown("---")
    st.subheader("Prediction Result")

    prediction   = result["prediction"]    # "AMP" or "Non-AMP"
    amp_prob     = result["amp_probability"]
    nonamp_prob  = round(1.0 - amp_prob, 4)
    features     = result["features"]

    if prediction == "AMP":
        st.success(f"### 🟢 {prediction}")
        st.markdown(
            "This sequence is predicted to be an **Antimicrobial Peptide**."
        )
    else:
        st.warning(f"### 🔴 {prediction}")
        st.markdown(
            "This sequence is predicted to be **Non-Antimicrobial**."
        )

    # ------------------------------------------------------------------
    # Display — Probability metrics
    # ------------------------------------------------------------------
    st.markdown("#### Confidence")
    col_amp, col_nonamp = st.columns(2)

    with col_amp:
        st.metric(
            label="AMP Probability",
            value=f"{amp_prob:.1%}",
        )

    with col_nonamp:
        st.metric(
            label="Non-AMP Probability",
            value=f"{nonamp_prob:.1%}",
        )

    # Probability bar
    st.progress(float(amp_prob), text=f"AMP likelihood: {amp_prob:.1%}")

    # ------------------------------------------------------------------
    # Display — Extracted features table
    # ------------------------------------------------------------------
    st.markdown("---")
    st.subheader("Extracted Features")
    st.caption("These 7 numerical features were passed to the model.")

    feature_display = {
        "Feature": [
            "Sequence Length",
            "Positive Count (K, R)",
            "Negative Count (D, E)",
            "Net Charge",
            "Hydrophobic Count",
            "Hydrophobic Fraction",
            "Avg Hydrophobicity (Kyte-Doolittle)",
        ],
        "Value": [
            int(features["sequence_length"]),
            int(features["positive_count"]),
            int(features["negative_count"]),
            int(features["net_charge"]),
            int(features["hydrophobic_count"]),
            round(features["hydrophobic_fraction"], 4),
            round(features["average_hydrophobicity"], 4),
        ],
    }

    import pandas as pd  # noqa: E402
    feature_df = pd.DataFrame(feature_display)
    st.dataframe(feature_df, use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # Display — Input echo
    # ------------------------------------------------------------------
    st.markdown("---")
    st.caption(f"Sequence analysed: `{clean_sequence}` ({len(clean_sequence)} residues)")
