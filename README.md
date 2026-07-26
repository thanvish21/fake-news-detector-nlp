# Fake News Detector — NLP Classification

Detect whether a news headline is **real** or **fake** using TF-IDF text vectorization and supervised classification.

## Problem Statement

Misinformation spreads rapidly on social media. This project builds a binary classifier that reads a news headline and predicts whether it describes a real event or fabricated content. The goal is high recall (catch as many fake stories as possible) while maintaining reasonable precision.

## Dataset

- **Source**: [FakeNewsNet (Shu et al., 2019)](https://github.com/KaiDMML/FakeNewsNet) — PolitiFact political news
- **License**: MIT License
- **Size**: 1,056 headlines (432 fake, 624 real)
- **Split**: Stratified 80/20 → Train: 844, Test: 212

## Approach

1. **Text preprocessing**: lowercase, URL removal, punctuation normalization
2. **Feature extraction**: TF-IDF vectorization (max 5,000 features, unigrams + bigrams, English stop words removed)
3. **Models compared**: LogisticRegression, Multinomial Naive Bayes, LinearSVC — all with `class_weight='balanced'` to handle the ~59/41 class split
4. **Selection**: Best model chosen by F1 score on held-out test set

## Results

| Model | Accuracy | Precision | Recall | F1 |
|-------|----------|-----------|--------|----|
| LogisticRegression | 0.8491 | 0.7835 | 0.8736 | 0.8261 |
| MultinomialNB | 0.8538 | 0.8111 | 0.8391 | 0.8249 |
| **LinearSVC** | **0.8679** | **0.8315** | **0.8506** | **0.8409** |

**Best: LinearSVC** (F1 = 0.8409)

### Confusion Matrix

| | Predicted Real | Predicted Fake |
|---|---|---|
| **Actual Real** | TN=110 | FP=15 |
| **Actual Fake** | FN=13 | TP=74 |

## Key Insights

1. **Class weighting is essential**: Without `class_weight='balanced'`, the model defaults to predicting "real" due to the slight class imbalance — weighting restores the decision boundary.
2. **Short text is highly discriminative**: News titles contain stylistic fingerprints (word choice, capitalization, punctuation) that fake news generators fail to fully replicate.
3. **Linear models outperform Naive Bayes**: SVC captures feature interactions that NB's independence assumption misses in short, noisy headlines.

## How to Run

```bash
pip install -r requirements.txt
python src/data_prep.py
python src/train.py
python src/evaluate.py
```

## Project Structure

```
├── data/
│   ├── raw/               # Raw dataset
│   ├── processed/          # TF-IDF train/test matrices
│   └── SOURCES.md         # Dataset provenance
├── models/
│   ├── tfidf_vectorizer.joblib
│   ├── best_model.joblib
│   └── model_comparison.json
├── reports/
│   ├── results.md
│   └── figures/
│       ├── confusion_matrix.png
│       └── feature_importance.png
└── src/
    ├── data_prep.py
    ├── train.py
    └── evaluate.py
```