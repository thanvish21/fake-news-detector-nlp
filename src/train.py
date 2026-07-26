"""
src/train.py — Fake News Detector NLP
Loads stratified TF-IDF artifacts and trains 3 classifiers.
"""
import json, joblib, numpy as np
from pathlib import Path
from scipy.sparse import load_npz
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix
)
import pandas as pd

REPO_ROOT  = Path(__file__).resolve().parents[1]
PROC_DIR   = REPO_ROOT / "data" / "processed"
MODEL_DIR  = REPO_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ── Load stratified artifacts ─────────────────────────────────────────────────
print("Loading stratified train/test split...")
X_train = load_npz(PROC_DIR / "X_train.npz")
X_test  = load_npz(PROC_DIR / "X_test.npz")
y_train = np.load(PROC_DIR / "y_train.npy")
y_test  = np.load(PROC_DIR / "y_test.npy")
vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.joblib")

print(f"  Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")
print(f"  Train: real={np.sum(y_train==0)} fake={np.sum(y_train==1)}")
print(f"  Test:  real={np.sum(y_test==0)}  fake={np.sum(y_test==1)}")

# ── Train 3 models ─────────────────────────────────────────────────────────────
models = {
    "LogisticRegression": LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=42, solver="lbfgs"
    ),
    "MultinomialNB": MultinomialNB(alpha=0.1),
    "LinearSVC": CalibratedClassifierCV(
        LinearSVC(class_weight="balanced", max_iter=2000, random_state=42), cv=3
    ),
}

results   = {}
best_name = None; best_f1 = -1; best_model = None

for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)
    results[name] = {"accuracy": round(acc,4), "precision": round(prec,4),
                     "recall": round(rec,4), "f1": round(f1,4)}
    print(f"  Acc={acc:.4f} Prec={prec:.4f} Rec={rec:.4f} F1={f1:.4f}")
    if f1 > best_f1:
        best_f1 = f1; best_name = name; best_model = model

# ── Save ───────────────────────────────────────────────────────────────────────
joblib.dump(best_model, MODEL_DIR / "best_model.joblib")
with open(MODEL_DIR / "model_comparison.json", "w") as f:
    json.dump(results, f, indent=2)

print(f"\n✓ Best: {best_name} F1={best_f1:.4f}")
print("  → models/best_model.joblib + models/model_comparison.json")

y_pred_best = best_model.predict(X_test)
cm = confusion_matrix(y_test, y_pred_best)
print(f"\nConfusion matrix ({best_name}):")
print(f"  TN={cm[0,0]:4d}  FP={cm[0,1]:4d}")
print(f"  FN={cm[1,0]:4d}  TP={cm[1,1]:4d}")
print("\n" + classification_report(y_test, y_pred_best, target_names=["real","fake"]))