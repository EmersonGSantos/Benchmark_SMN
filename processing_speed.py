import pandas as pd
import numpy as np
import time
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("labeled_traffic_binary.csv")

X = df.drop(columns=["binary_label"])
y = df["binary_label"]
X = pd.get_dummies(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train models
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

iso = IsolationForest(contamination=0.1, random_state=42)
iso.fit(X_train)

# Sizes to test
sizes = [100, 500, 1000, 5000, 10000, len(X_test)]

rf_times, iso_times, ens_times = [], [], []

for size in sizes:
    subset = X_test[:size]

    # Random Forest
    start = time.time()
    rf_pred = rf.predict(subset)
    end = time.time()
    rf_times.append((end - start) / size)

    # Isolation Forest
    start = time.time()
    iso_pred = iso.predict(subset)
    iso_pred = np.where(iso_pred == 1, 0, 1)  # map IF predictions
    end = time.time()
    iso_times.append((end - start) / size)

    # Ensemble (RF OR IF)
    start = time.time()
    ensemble_pred = np.where((rf_pred == 1) | (iso_pred == 1), 1, 0)
    end = time.time()
    ens_times.append((end - start) / size)

# Plot results
plt.figure(figsize=(8,6))
plt.plot(sizes, rf_times, marker='o', label="Random Forest")
plt.plot(sizes, iso_times, marker='s', label="Isolation Forest")
plt.plot(sizes, ens_times, marker='^', label="Ensemble (RF+IF)")

plt.xlabel("Dataset size (packets)")
plt.ylabel("Processing time per packet (seconds)")
plt.title("Processing Speed Comparison of RF, IF, and Ensemble")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
