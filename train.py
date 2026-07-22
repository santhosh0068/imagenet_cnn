"""
Train Sentiment Model -> model.joblib
========================================
Trains a TF-IDF + classifier pipeline on dataset.csv (text -> label),
picks the best of a few candidate models by test accuracy, and saves
the WHOLE pipeline (vectorizer + classifier bundled together) as a
single model.joblib file -- so app.py only needs one load call, with
no risk of vectorizer/classifier mismatch at inference time.

Run: pip install pandas scikit-learn joblib
"""

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score


# ============================================================
# 1. LOAD DATA
# ============================================================
df = pd.read_csv("dataset.csv")
print(f"Dataset shape: {df.shape}")
print(f"Label distribution:\n{df['label'].value_counts()}\n")


# ============================================================
# 2. TRAIN / TEST SPLIT (stratified -- important given how small this is)
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label'],
    test_size=0.2,
    random_state=42,
    stratify=df['label']
)
print(f"Train size: {len(X_train)}, Test size: {len(X_test)}\n")


# ============================================================
# 3. BUILD CANDIDATE PIPELINES (vectorizer + classifier bundled)
# ============================================================
# Bundling into a Pipeline means model.joblib contains BOTH the
# TF-IDF vectorizer and the classifier as one object -- app.py just
# calls .predict() on raw text, no separate vectorizer step needed.
candidates = {
    'Multinomial Naive Bayes': Pipeline([
        ('tfidf', TfidfVectorizer(lowercase=True, stop_words='english', ngram_range=(1, 2))),
        ('clf', MultinomialNB())
    ]),
    'Logistic Regression': Pipeline([
        ('tfidf', TfidfVectorizer(lowercase=True, stop_words='english', ngram_range=(1, 2))),
        ('clf', LogisticRegression(max_iter=1000))
    ]),
    'Linear SVM (calibrated for probabilities)': Pipeline([
        ('tfidf', TfidfVectorizer(lowercase=True, stop_words='english', ngram_range=(1, 2))),
        ('clf', CalibratedClassifierCV(LinearSVC(), cv=3))
    ]),
}


# ============================================================
# 4. TRAIN + EVALUATE EACH, KEEP THE BEST
# ============================================================
best_pipeline = None
best_score = 0
best_name = None

for name, pipeline in candidates.items():
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    acc = accuracy_score(y_test, preds)

    print(f"{name} -- Test Accuracy: {acc:.2%}")
    print(classification_report(y_test, preds, zero_division=0))
    print("-" * 60)

    if acc > best_score:
        best_score = acc
        best_pipeline = pipeline
        best_name = name

print(f"\n>>> Best model: {best_name} ({best_score:.2%} accuracy)")


# ============================================================
# 5. RETRAIN THE BEST MODEL ON THE FULL DATASET
# ============================================================
# Once you've picked the best model via train/test comparison, it's
# standard practice to retrain it on ALL available data before saving
# for production use -- you've already validated it generalizes
# reasonably, so no need to withhold 20% from the final saved model.
print("\nRetraining best model on full dataset before saving...")
best_pipeline.fit(df['text'], df['label'])


# ============================================================
# 6. SAVE AS model.joblib
# ============================================================
joblib.dump(best_pipeline, "model.joblib")
print("Saved trained pipeline to model.joblib")

# Quick sanity check: reload it and confirm it works
reloaded = joblib.load("model.joblib")
test_text = "This is absolutely amazing, thank you so much!"
print(f"\nSanity check -- predicting on: '{test_text}'")
print(f"Prediction: {reloaded.predict([test_text])[0]}")
if hasattr(reloaded, 'predict_proba'):
    proba = reloaded.predict_proba([test_text])[0]
    print(f"Probabilities: {dict(zip(reloaded.classes_, proba))}")
