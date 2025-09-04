import pandas as pd
import numpy as np
import time
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix
)

# 1. Load dataset
df = pd.read_csv("labeled_traffic_binary.csv")

# ✅ Make sure binary_label exists
if "binary_label" not in df.columns:
    raise ValueError("binary_label column missing!")

X = df.drop(columns=["binary_label"])
y = df["binary_label"]

# Convert categorical features to numeric if needed
X = pd.get_dummies(X)

# 2. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Scale features


scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ---------------------------
# 3. Random Forest
# ---------------------------
rf = RandomForestClassifier(n_estimators=100, random_state=42)

start = time.time()
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
end = time.time()
rf_speed = len(X_test) / (end - start)

rf_acc = accuracy_score(y_test, rf_pred)
rf_prec = precision_score(y_test, rf_pred)
rf_rec = recall_score(y_test, rf_pred)
rf_f1 = f1_score(y_test, rf_pred)
tn, fp, fn, tp = confusion_matrix(y_test, rf_pred).ravel()
rf_fpr = fp / (fp + tn)
rf_fnr = fn / (fn + tp)

# ---------------------------
# 4. Isolation Forest
# ---------------------------
iso = IsolationForest(contamination=0.1, random_state=42)

start = time.time()
iso.fit(X_train)
iso_pred = iso.predict(X_test)
end = time.time()
iso_speed = len(X_test) / (end - start)

# Convert: 1=normal → 0, -1=anomaly → 1
iso_pred = np.where(iso_pred == 1, 0, 1)

iso_acc = accuracy_score(y_test, iso_pred)
iso_prec = precision_score(y_test, iso_pred)
iso_rec = recall_score(y_test, iso_pred)
iso_f1 = f1_score(y_test, iso_pred)
tn, fp, fn, tp = confusion_matrix(y_test, iso_pred).ravel()
iso_fpr = fp / (fp + tn)
iso_fnr = fn / (fn + tp)

# ---------------------------
# 5. Ensemble (RF OR IF)
# ---------------------------
ensemble_pred = np.where((rf_pred == 1) | (iso_pred == 1), 1, 0)

ens_acc = accuracy_score(y_test, ensemble_pred)
ens_prec = precision_score(y_test, ensemble_pred)
ens_rec = recall_score(y_test, ensemble_pred)
ens_f1 = f1_score(y_test, ensemble_pred)
tn, fp, fn, tp = confusion_matrix(y_test, ensemble_pred).ravel()
ens_fpr = fp / (fp + tn)
ens_fnr = fn / (fn + tp)

# ---------------------------
# 6. Print Results
# ---------------------------
print("Random Forest:")
print(f" Accuracy={rf_acc:.3f}, Precision={rf_prec:.3f}, Recall={rf_rec:.3f}, F1={rf_f1:.3f}, FPR={rf_fpr:.3f}, FNR={rf_fnr:.3f}, Speed={rf_speed:.2f} pkt/s")

print("\nIsolation Forest:")
print(f" Accuracy={iso_acc:.3f}, Precision={iso_prec:.3f}, Recall={iso_rec:.3f}, F1={iso_f1:.3f}, FPR={iso_fpr:.3f}, FNR={iso_fnr:.3f}, Speed={iso_speed:.2f} pkt/s")

print("\nEnsemble (RF+IF):")
print(f" Accuracy={ens_acc:.3f}, Precision={ens_prec:.3f}, Recall={ens_rec:.3f}, F1={ens_f1:.3f}, FPR={ens_fpr:.3f}, FNR={ens_fnr:.3f}")

# ---------------------------
# 7. Confusion Matrices
# ---------------------------
print("\nConfusion Matrix - Random Forest")
print(confusion_matrix(y_test, rf_pred))

print("\nConfusion Matrix - Isolation Forest")
print(confusion_matrix(y_test, iso_pred))

print("\nConfusion Matrix - Ensemble")
print(confusion_matrix(y_test, ensemble_pred))

