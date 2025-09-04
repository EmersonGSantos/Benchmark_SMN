import pandas as pd
import numpy as np
import time
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import LabelEncoder

# === 1. Load dataset ===
df = pd.read_csv("labeled_traffic_binary.csv")

# Check binary column (assume "binary_label" already exists)
if "binary_label" not in df.columns:
    raise ValueError("⚠️ Dataset must contain a 'binary_label' column (0=Normal, 1=Attack).")

X = df.drop(columns=["binary_label"])
y = df["binary_label"]

# Encode categorical columns
for col in X.columns:
    if X[col].dtype == "object":
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# === 2. Train Random Forest ===
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# === 3. Measure processing speed ===
for size in [100, 500, 1000, 5000, len(X_test)]:
    batch = X_test.sample(n=min(size, len(X_test)), random_state=42)

    start = time.time()
    y_pred = rf.predict(batch)
    end = time.time()

    elapsed = end - start
    speed = len(batch) / elapsed

    print(f"Batch size: {len(batch)} | Time: {elapsed:.4f}s | Speed: {speed:.2f} packets/sec")
