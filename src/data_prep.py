#!/usr/bin/env python3
"""
Data preparation for Fake News Detector.
Loads raw CSV, cleans text, creates TF-IDF features, writes processed data.
Run: python src/data_prep.py (from repo root)
"""
import pandas as pd
import re
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
from scipy.sparse import save_npz
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = REPO_ROOT / "data" / "raw" / "fake_real_news.csv"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = PROCESSED_DIR / "fake_real_clean.csv"
VECTORIZER_PATH = REPO_ROOT / "models" / "tfidf_vectorizer.joblib"

def clean_text(text: str) -> str:
    """Basic text cleaning for headlines."""
    if not isinstance(text, str):
        return ""
    # Lowercase
    text = text.lower()
    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)
    # Remove special characters but keep basic punctuation
    text = re.sub(r'[^\w\s\.\,\!\?]', ' ', text)
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def main():
    print(f"Loading raw data from {RAW_PATH}...")
    df = pd.read_csv(RAW_PATH)
    print(f"Raw shape: {df.shape}")
    print(f"Label distribution:\n{df['label'].value_counts()}")

    # Clean title text
    print("Cleaning text...")
    df['title_clean'] = df['title'].apply(clean_text)

    # Drop rows with empty titles after cleaning
    before = len(df)
    df = df[df['title_clean'].str.len() > 0].reset_index(drop=True)
    print(f"Dropped {before - len(df)} rows with empty titles")

    # Encode labels
    df['label_num'] = df['label'].map({'fake': 1, 'real': 0})

    # TF-IDF vectorization on title
    print("Creating TF-IDF features...")
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        stop_words='english',
        min_df=2,
        max_df=0.95
    )
    X = vectorizer.fit_transform(df['title_clean'])
    y = df['label_num'].values

    print(f"TF-IDF matrix shape: {X.shape}")
    print(f"Vocabulary size: {len(vectorizer.vocabulary_)}")

    # STRATIFIED train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")
    print(f"Train label dist: {np.bincount(y_train)}")
    print(f"Test label dist: {np.bincount(y_test)}")

    # Save processed data
    save_npz(PROCESSED_DIR / "X_train.npz", X_train)
    save_npz(PROCESSED_DIR / "X_test.npz", X_test)
    np.save(PROCESSED_DIR / "y_train.npy", y_train)
    np.save(PROCESSED_DIR / "y_test.npy", y_test)

    # Save vectorizer
    REPO_ROOT.joinpath("models").mkdir(exist_ok=True)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print(f"Saved vectorizer to {VECTORIZER_PATH}")

    # Also save a CSV with clean text + label for inspection
    df[['title_clean', 'label', 'label_num']].to_csv(OUT_PATH, index=False)
    print(f"Saved clean CSV to {OUT_PATH}")

    print("Data preparation complete.")

if __name__ == "__main__":
    main()
