"""Streamlit app: five-grade diabetic retinopathy grading with Grad-CAM (CM4126, Section 4.10).

Run locally:   streamlit run app/app.py
The fine-tuned EfficientNet-B0 weights (Section 4.2) are read from models/efficientnetb0_ft.weights.h5,
or from the path in the environment variable DR_WEIGHTS.
For research and teaching only. Not a medical device.
"""
import os

import cv2
import numpy as np
import streamlit as st

from dr_core import GRADES, THRESHOLDS, analyse, load_model

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_WEIGHTS = os.path.join(HERE, "..", "models", "efficientnetb0_ft.weights.h5")
WEIGHTS = os.environ.get("DR_WEIGHTS", DEFAULT_WEIGHTS)

st.set_page_config(page_title="DR grading (CM4126)", layout="wide")


@st.cache_resource
def get_model(path):
    """Load the model once per session."""
    return load_model(path)


st.title("Diabetic retinopathy grading from a retinal photograph")
st.caption("Fine-tuned EfficientNet-B0 trained on APTOS 2019 (test QWK 0.906). "
           "Research and teaching demo only, not for clinical use.")

with st.sidebar:
    st.header("Settings")
    rule = st.radio("Referral threshold", list(THRESHOLDS), index=0,
                    help="Both thresholds were chosen on the validation set only (notebook Section 4.7).")
    threshold = THRESHOLDS[rule]
    st.markdown(f"Refer when the referral score is at least **{threshold:.3f}**.")
    st.markdown("**Referral score** = probability of Moderate + Severe + Proliferative.")
    st.markdown("**Grad-CAM** shows the regions that drove the predicted grade "
                "(8 × 8 grid, so regions rather than single lesions).")

if not os.path.exists(WEIGHTS):
    st.error(f"Model weights not found at `{WEIGHTS}`. Copy `runs/efficientnetb0_ft/best.weights.h5` "
             "from the CM4126 Drive folder to `models/efficientnetb0_ft.weights.h5`, "
             "or set the DR_WEIGHTS environment variable.")
    st.stop()

model, base = get_model(WEIGHTS)

# Example photographs: copied by the notebook (Section 4.10) when the APTOS data is available.
# They are not in the GitHub repository, because the Kaggle competition rules do not allow sharing the dataset.
SAMPLE_DIR = os.path.join(HERE, "samples")
samples = sorted(f for f in os.listdir(SAMPLE_DIR) if f.lower().endswith(".png")) if os.path.isdir(SAMPLE_DIR) else []

files = st.file_uploader("Upload one or more colour fundus photographs (PNG or JPG)",
                         type=["png", "jpg", "jpeg"], accept_multiple_files=True)
images = [(f.name, f.read()) for f in files or []]
if samples:
    # file names look like grade2_Moderate_<image id>.png
    labels = {f"Test image {s.split('_')[-1][:-4]} (true grade: {GRADES[int(s[5])]})": s for s in samples}
    choice = st.selectbox("Or try an example from the test set", ["None"] + list(labels))
    if choice != "None":
        with open(os.path.join(SAMPLE_DIR, labels[choice]), "rb") as fh:
            images.append((choice, fh.read()))
if not images:
    st.info("Upload a retinal photograph, or pick an example, to see the predicted grade, "
            "the referral decision and the Grad-CAM heatmap.")
    st.stop()

for name, data in images:
    img_bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    st.subheader(name)
    if img_bgr is None:
        st.warning("This file could not be read as an image.")
        continue
    try:
        r = analyse(model, base, img_bgr, threshold)
    except ValueError as err:
        st.warning(str(err))
        continue

    c1, c2, c3 = st.columns([1, 1, 1.2])
    c1.image(r["image"], caption="Standardised input (crop, pad, 256 × 256)")
    c2.image(r["overlay"], caption="Grad-CAM for the predicted grade")
    with c3:
        g = r["grade"]
        st.markdown(f"**Predicted grade:** {g} {GRADES[g]} ({r['probs'][g] * 100:.1f}%)")
        if r["refer"]:
            st.error(f"Refer to an eye specialist (referral score {r['referral_score']:.3f} ≥ {threshold:.3f})")
        else:
            st.success(f"No referral needed (referral score {r['referral_score']:.3f} < {threshold:.3f})")
        st.markdown("**Probability of each grade**")
        for k, name in enumerate(GRADES):
            p = float(r["probs"][k])
            st.progress(p, text=f"{k} {name}: {p * 100:.1f}%")
    st.divider()
