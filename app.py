"""
AI Resume Analyzer & Enhancer
------------------------------
Streamlit app that:
  1. Lets a user upload their resume (PDF/DOCX)
  2. Predicts the best-matching job category using an ML model
     (TF-IDF + Linear SVM trained on the Kaggle "Resume Dataset")
  3. Runs a rule-based ATS analysis (structure, keywords, quantified
     impact, action verbs, weak phrasing) and gives concrete suggestions
  4. Optionally compares the resume against a pasted job description
     using TF-IDF cosine similarity, and lists missing keywords

Run locally:
    streamlit run app.py
"""

import os
import joblib
import streamlit as st
import plotly.graph_objects as go

from src.resume_parser import extract_text, clean_text
from src.ats_analyzer import analyze_resume

st.set_page_config(page_title="AI Resume Analyzer & Enhancer", page_icon="📄", layout="wide")

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "category_model.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")


@st.cache_resource
def load_ml_artifacts():
    if not (os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH) and os.path.exists(ENCODER_PATH)):
        return None, None, None
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    encoder = joblib.load(ENCODER_PATH)
    return model, vectorizer, encoder


def predict_category(raw_text, model, vectorizer, encoder, top_k=3):
    cleaned = clean_text(raw_text)
    X = vectorizer.transform([cleaned])
    decision = model.decision_function(X)[0]
    # Rank categories by decision function score (LinearSVC has no predict_proba by default)
    ranked_idx = decision.argsort()[::-1][:top_k]
    return [(encoder.classes_[i], float(decision[i])) for i in ranked_idx]


def gauge_chart(score, title):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        title={"text": title, "font": {"size": 16}},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#4C6EF5"},
            "steps": [
                {"range": [0, 50], "color": "#FFE3E3"},
                {"range": [50, 75], "color": "#FFF3BF"},
                {"range": [75, 100], "color": "#D3F9D8"},
            ],
        },
    ))
    fig.update_layout(height=220, margin=dict(l=10, r=10, t=40, b=10))
    return fig


# ---------------- UI ----------------

st.title("📄 AI Resume Analyzer & Enhancer")
st.caption(
    "Upload your resume to get an ML-predicted job category, an ATS-friendliness score, "
    "and concrete suggestions to improve it."
)

model, vectorizer, encoder = load_ml_artifacts()
if model is None:
    st.warning(
        "⚠️ No trained model found yet. Run `python -m src.train_model --data data/sample_resume_dataset.csv` "
        "(or point it at the full Kaggle dataset) to generate `models/*.pkl`, then refresh this page. "
        "The ATS analysis below still works without the model."
    )

col_left, col_right = st.columns([1, 1])

with col_left:
    uploaded_file = st.file_uploader("Upload your resume", type=["pdf", "docx"])

with col_right:
    job_description = st.text_area(
        "Optional: paste a job description to check keyword match",
        height=150,
        placeholder="Paste the JD here to see how well your resume aligns with it...",
    )

if uploaded_file is not None:
    file_bytes = uploaded_file.read()
    try:
        raw_text = extract_text(file_bytes, uploaded_file.name)
    except Exception as e:
        st.error(f"Could not read this file: {e}")
        st.stop()

    if not raw_text.strip():
        st.error("No readable text found in this file. If it's a scanned/image-based PDF, try a text-based export.")
        st.stop()

    st.divider()

    # ---- ML Category Prediction ----
    if model is not None:
        st.subheader("🎯 Predicted Job Category Fit")
        predictions = predict_category(raw_text, model, vectorizer, encoder, top_k=3)
        pred_cols = st.columns(len(predictions))
        for col, (label, score) in zip(pred_cols, predictions):
            with col:
                st.metric(label, f"confidence: {score:.2f}")
        st.caption(
            "Confidence is the SVM decision function score (higher = stronger match), not a calibrated probability."
        )

    # ---- ATS Analysis ----
    st.divider()
    st.subheader("✅ ATS Friendliness Analysis")

    result = analyze_resume(raw_text, job_description if job_description.strip() else None)

    top_cols = st.columns(4)
    with top_cols[0]:
        st.plotly_chart(gauge_chart(result["overall_score"], "Overall Score"), use_container_width=True)
    with top_cols[1]:
        st.metric("Word Count", result["word_count"])
    with top_cols[2]:
        st.metric("Bullet Points Detected", result["bullet_count"])
    with top_cols[3]:
        st.metric("Quantified Bullets", result["quantified_bullets"])

    st.markdown("**Sub-scores**")
    sub_cols = st.columns(len(result["sub_scores"]))
    for col, (name, score) in zip(sub_cols, result["sub_scores"].items()):
        with col:
            st.metric(name, f"{score}/100")

    st.markdown("**Detected Skills**")
    if result["matched_skills"]:
        st.write(", ".join(f"`{s}`" for s in result["matched_skills"]))
    else:
        st.write("No recognizable technical skills detected -- consider adding a clear Skills section.")

    if "jd_match_score" in result:
        st.divider()
        st.subheader("🧩 Job Description Match")
        st.metric("Keyword/Content Match Score", f"{result['jd_match_score']}%")
        if result["missing_jd_keywords"]:
            st.markdown("**Top terms from the JD not found in your resume:**")
            st.write(", ".join(f"`{k}`" for k in result["missing_jd_keywords"]))

    st.divider()
    st.subheader("💡 Suggestions to Improve Your Resume")
    if result["suggestions"]:
        for s in result["suggestions"]:
            st.warning(s)
    else:
        st.success("Great job! No major issues detected.")

else:
    st.info("👆 Upload a PDF or DOCX resume to get started.")

st.divider()
with st.expander("ℹ️ About this project"):
    st.markdown(
        """
        **How it works:**
        - The job-category classifier is a TF-IDF + Linear SVM model trained on the
          [Kaggle Resume Dataset](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset)
          (962 resumes across 25 job categories).
        - The ATS analyzer is a rule-based engine checking structure, quantified achievements,
          action-verb usage, weak phrasing, and skill-keyword coverage.
        - The optional JD match score uses TF-IDF + cosine similarity between your resume and a
          pasted job description.
        """
    )
