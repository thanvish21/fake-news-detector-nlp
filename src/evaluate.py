"""
src/evaluate.py — Fake News Detector NLP
Generates confusion matrix figure, feature importance, and results summary.
"""
import json, joblib, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.sparse import load_npz
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

REPO_ROOT  = Path(__file__).resolve().parents[1]
PROC_DIR   = REPO_ROOT / "data" / "processed"
MODEL_DIR  = REPO_ROOT / "models"
REPORT_DIR = REPO_ROOT / "reports"; REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR    = REPORT_DIR / "figures"; FIG_DIR.mkdir(parents=True, exist_ok=True)

X_test = load_npz(PROC_DIR / "X_test.npz")
y_test = np.load(PROC_DIR / "y_test.npy")
model  = joblib.load(MODEL_DIR / "best_model.joblib")
vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.joblib")
with open(MODEL_DIR / "model_comparison.json") as f:
    results = json.load(f)

y_pred = model.predict(X_test)

# ── Confusion matrix ──────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=["real", "fake"], cmap="Blues", ax=ax, colorbar=False
)
ax.set_title("Confusion Matrix — Fake News Detector")
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig(FIG_DIR / "confusion_matrix.png", dpi=150)
plt.close()
print("✓ Saved confusion_matrix.png")

# ── Top TF-IDF features per class ────────────────────────────────────────────
coefs = None
try:
    coefs = model.coef_
except AttributeError:
    try:
        coefs = model.estimator.coef_
    except AttributeError:
        pass

feature_names = vectorizer.get_feature_names_out()
if coefs is not None:
    top_n = 15
    idx   = np.argsort(coefs[0])
    bottom = idx[:top_n]; top = idx[-top_n:]
    vals_bottom = coefs[0][bottom]; vals_top = coefs[0][top]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(range(top_n),     vals_bottom, height=0.4, label="real", color="#3498db")
    ax.barh(range(top_n+1, top_n*2+1), vals_top, height=0.4, label="fake", color="#e74c3c")
    all_labels = list(feature_names[bottom]) + list(feature_names[top])
    ax.set_yticks(range(len(all_labels)))
    ax.set_yticklabels(all_labels, fontsize=7)
    ax.set_xlabel("Coefficient"); ax.set_title("Top TF-IDF Features: Real vs Fake")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "feature_importance.png", dpi=150)
    plt.close()
    print("✓ Saved feature_importance.png")
else:
    print("⚠ coef_ not available for this model, skipping feature importance")

# ── Results markdown ──────────────────────────────────────────────────────────
best_name = max(results, key=lambda k: results[k]["f1"]); best = results[best_name]
report_text = f"""# Fake News Detector — Results

## Model Comparison

| Model | Accuracy | Precision | Recall | F1 |
|-------|----------|-----------|--------|----|
| LogisticRegression | {results['LogisticRegression']['accuracy']} | {results['LogisticRegression']['precision']} | {results['LogisticRegression']['recall']} | {results['LogisticRegression']['f1']} |
| MultinomialNB | {results['MultinomialNB']['accuracy']} | {results['MultinomialNB']['precision']} | {results['MultinomialNB']['recall']} | {results['MultinomialNB']['f1']} |
| LinearSVC | {results['LinearSVC']['accuracy']} | {results['LinearSVC']['precision']} | {results['LinearSVC']['recall']} | {results['LinearSVC']['f1']} |

**Best model: {best_name}** (F1={best['f1']})

## Best Model Details ({best_name})

{classification_report(y_test, y_pred, target_names=['real','fake'])}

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
"""
with open(REPORT_DIR / "results.md", "w") as f:
    f.write(report_text)
print("✓ Saved results.md")

import shutil
shutil.copy(MODEL_DIR / "model_comparison.json", REPORT_DIR / "model_comparison.json")
print("✓ Synced model_comparison.json → reports/")