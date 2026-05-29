"""
train.py — Step 2: Train your machine learning model

This script takes the prepared data and teaches a model to predict genres.
Run this after prepare.py. It may take a few minutes.
"""

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import os

# ── Load the prepared data ────────────────────────────────────────────────────
print("📂 Loading prepared data...")

for f in ["X.pkl", "y.pkl", "label_encoder.pkl"]:
    if not os.path.exists(f):
        print(f"❌ ERROR: Could not find {f}")
        print("   Please run 'python prepare.py' first.")
        exit(1)

X = joblib.load("X.pkl")
y = joblib.load("y.pkl")
encoder = joblib.load("label_encoder.pkl")
print(f"   {len(X):,} songs, {len(encoder.classes_)} genres")

# ── Split into training and test sets ─────────────────────────────────────────
# We hide 20% of the data from the model while training.
# Then we test the model on that hidden data to see how accurate it really is.
# (If we tested on training data, the model would just "memorize" and fake 100%.)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,        # 20% for testing
    random_state=42,      # fixed seed so results are reproducible
    stratify=y            # make sure each genre is represented evenly
)

print(f"   Training on {len(X_train):,} songs, testing on {len(X_test):,} songs")

# ── Train the Random Forest model ─────────────────────────────────────────────
# A Random Forest is a collection of many decision trees.
# Each tree asks questions like: "Is danceability > 0.7? Is tempo > 120?"
# The trees vote and the majority wins. More trees = more accurate but slower.

print("\n🌲 Training Random Forest (this may take 1-5 minutes)...")

model = RandomForestClassifier(
    n_estimators=150,    # number of trees — more = better accuracy, slower training
    max_depth=20,        # how deep each tree can grow
    n_jobs=-1,           # use all CPU cores to speed up training
    random_state=42,
    verbose=1            # print progress
)

model.fit(X_train, y_train)

# ── Evaluate the model ────────────────────────────────────────────────────────
print("\n📊 Evaluating model...")

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print(f"\n✅ Model trained! Overall Accuracy: {accuracy * 100:.1f}%")
print("\nAccuracy by genre:")
print(classification_report(
    y_test,
    predictions,
    target_names=encoder.classes_,
    zero_division=0
))

# ── Feature importance ────────────────────────────────────────────────────────
# Which audio features matter most for predicting genre?
feature_names = ["danceability", "energy", "tempo", "valence",
                 "acousticness", "instrumentalness", "loudness", "speechiness"]
importances = model.feature_importances_
sorted_idx = np.argsort(importances)[::-1]

print("🔍 Most important features for genre prediction:")
for i in sorted_idx:
    bar = "█" * int(importances[i] * 40)
    print(f"   {feature_names[i]:<20} {bar} {importances[i]*100:.1f}%")

# ── Save the model ────────────────────────────────────────────────────────────
joblib.dump(model, "genre_model.pkl")
print("\n💾 Model saved to genre_model.pkl")
print("Run 'python app.py' to start the server.")
