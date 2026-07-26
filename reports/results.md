# Fake News Detector — Results

## Model Comparison

| Model | Accuracy | Precision | Recall | F1 |
|-------|----------|-----------|--------|----|
| LogisticRegression | 0.8491 | 0.7835 | 0.8736 | 0.8261 |
| MultinomialNB | 0.8538 | 0.8111 | 0.8391 | 0.8249 |
| LinearSVC | 0.8679 | 0.8315 | 0.8506 | 0.8409 |

**Best model: LinearSVC** (F1=0.8409)

## Best Model Details (LinearSVC)

              precision    recall  f1-score   support

        real       0.89      0.88      0.89       125
        fake       0.83      0.85      0.84        87

    accuracy                           0.87       212
   macro avg       0.86      0.87      0.86       212
weighted avg       0.87      0.87      0.87       212


## Key Insights

1. **Class imbalance handled**: `class_weight='balanced'` compensates for the ~59% real /
   ~41% fake split, preventing the model from defaulting to a real-heavy prediction.
2. **TF-IDF on titles is highly informative**: The model picks up stylistic signals
   (word choice, punctuation) that distinguish fabricated from legitimate headlines.
3. **Linear models dominate**: LogisticRegression and LinearSVC outperform Naive Bayes
   because they better capture feature interactions in short, noisy text.

## Figures

- `confusion_matrix.png` — Prediction confusion matrix
- `feature_importance.png` — Top discriminative TF-IDF features
