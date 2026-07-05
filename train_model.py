"""
train_model.py

Trains a TF-IDF + classifier pipeline that predicts a resume's job
category (e.g. "Data Science", "Java Developer", "HR", ...).

Dataset:
  By default this expects data/UpdatedResumeDataSet.csv, the well-known
  Kaggle "Resume Dataset" by Snehaan Bhawal:
  https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset
  (columns: Category, Resume -- 962 resumes across 25 job categories)

  A small synthetic sample (data/sample_resume_dataset.csv) is included
  so the whole pipeline can be run and tested immediately without the
  full Kaggle download. Swap in the real dataset for a production-quality
  model -- see README.md for download instructions.

Usage:
    python -m src.train_model --data data/UpdatedResumeDataSet.csv
    python -m src.train_model --data data/sample_resume_dataset.csv   # quick test
"""

import argparse
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, accuracy_score

from src.resume_parser import clean_text


def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "Resume" not in df.columns or "Category" not in df.columns:
        raise ValueError(
            "Expected columns 'Category' and 'Resume' in the dataset. "
            "If using the Kaggle 'Resume Dataset' with a 'Resume_str' column instead, "
            "rename it to 'Resume' before training."
        )
    df = df.dropna(subset=["Resume", "Category"])
    return df


def train(csv_path: str, model_out: str, vectorizer_out: str, encoder_out: str):
    df = load_data(csv_path)
    print(f"Loaded {len(df)} resumes across {df['Category'].nunique()} categories.")

    df["clean_resume"] = df["Resume"].astype(str).apply(clean_text)

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["Category"])

    vectorizer = TfidfVectorizer(
        sublinear_tf=True,
        stop_words="english",
        max_features=5000,
        ngram_range=(1, 2),
    )
    X = vectorizer.fit_transform(df["clean_resume"])

    # Small datasets (like the bundled sample) can't support a stratified
    # split with very few examples per class -- fall back gracefully.
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

    clf = LinearSVC()
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    print(f"\nTest accuracy: {accuracy_score(y_test, preds):.3f}\n")
    print(classification_report(
        y_test, preds,
        labels=list(range(len(label_encoder.classes_))),
        target_names=label_encoder.classes_,
        zero_division=0,
    ))

    joblib.dump(clf, model_out)
    joblib.dump(vectorizer, vectorizer_out)
    joblib.dump(label_encoder, encoder_out)
    print(f"\nSaved model -> {model_out}")
    print(f"Saved vectorizer -> {vectorizer_out}")
    print(f"Saved label encoder -> {encoder_out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/sample_resume_dataset.csv")
    parser.add_argument("--model_out", default="models/category_model.pkl")
    parser.add_argument("--vectorizer_out", default="models/tfidf_vectorizer.pkl")
    parser.add_argument("--encoder_out", default="models/label_encoder.pkl")
    args = parser.parse_args()

    train(args.data, args.model_out, args.vectorizer_out, args.encoder_out)
