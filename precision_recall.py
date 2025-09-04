import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)
from sklearn.preprocessing import LabelEncoder

# === 1. Load dataset ===
df = pd.read_csv("labeled_traffic_binary.csv")

X = df.drop(columns=["binary_label"])
y = df["binary_label"]

# Encode categorical string columns
for col in X.columns:
    if X[col].dtype == "object":
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# === 2. Train models ===
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

iso = IsolationForest(contamination=0.1, random_state=42)
iso.fit(X_train)
iso_pred = np.where(iso.predict(X_test) == -1, 1, 0)

ensemble_pred = np.where((rf_pred == 1) | (iso_pred == 1), 1, 0)

# === 3. Evaluation function ===
def evaluate_model(name, y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)  # TPR
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    return {
        "Model": name,
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "Accuracy": acc, "Precision": prec,
        "Recall": rec, "F1 Score": f1
    }

# Evaluate all models
rf_metrics = evaluate_model("Random Forest", y_test, rf_pred)
iso_metrics = evaluate_model("Isolation Forest", y_test, iso_pred)
ens_metrics = evaluate_model("Ensemble", y_test, ensemble_pred)

results = [rf_metrics, iso_metrics, ens_metrics]

# === 4. Table 5.1 (Confusion Matrices) ===
confusion_df = pd.DataFrame(results, columns=["Model", "TN", "FP", "FN", "TP"])
confusion_df.to_csv("confusion_matrices.csv", index=False)
print("\nTable 5.1 saved as 'confusion_matrices.csv'")

# === 5. Figure 5.2 (Precision vs Recall) ===
pr_df = pd.DataFrame(results, columns=["Model", "Precision", "Recall"])
plt.figure(figsize=(8,5))
x = np.arange(len(pr_df["Model"]))
width = 0.35

plt.bar(x - width/2, pr_df["Precision"], width, label="Precision")
plt.bar(x + width/2, pr_df["Recall"], width, label="Recall")

plt.xticks(x, pr_df["Model"])
plt.ylabel("Score")
plt.ylim(0, 1)
plt.title("Precision and Recall Comparison (Figure 5.2)")
plt.legend()
plt.tight_layout()
plt.savefig("precision_recall_comparison.png")
plt.show()
print("Figure 5.2 saved as 'precision_recall_comparison.png'")

# === 6. Full metrics summary ===
summary_df = pd.DataFrame(results)
summary_df.to_csv("model_performance_summary.csv", index=False)
print("Performance summary saved as 'model_performance_summary.csv'")
