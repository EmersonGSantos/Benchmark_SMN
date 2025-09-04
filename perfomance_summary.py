import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder

# 1. Load dataset
df = pd.read_csv("labeled_traffic_binary.csv")

# Features and target
X = df.drop(columns=["binary_label"])
y = df["binary_label"]

# Encode categorical features
for col in X.columns:
    if X[col].dtype == "object":
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Train models
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

iso = IsolationForest(contamination=0.1, random_state=42)
iso.fit(X_train)
iso_pred = np.where(iso.predict(X_test) == -1, 1, 0)

ensemble_pred = np.where((rf_pred == 1) | (iso_pred == 1), 1, 0)

# Function to compute all metrics
def evaluate_model(name, y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)  # TPR
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    # Rates
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0
    tpr = rec
    
    print(f"\n{name} Results:")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall / TPR: {rec:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"False Positive Rate (FPR): {fpr:.4f}")
    print(f"False Negative Rate (FNR): {fnr:.4f}")
    print(f"True Negative Rate (TNR / Specificity): {tnr:.4f}")
    print(f"True Positive Rate (TPR / Recall): {tpr:.4f}")
    print(f"Confusion Matrix: \n{cm}")
    print(f"TP: {tp}, TN: {tn}, FP: {fp}, FN: {fn}")
    
    return {
        "Model": name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall (TPR)": rec,
        "F1 Score": f1,
        "FPR": fpr,
        "FNR": fnr,
        "TNR": tnr,
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn
    }

# Evaluate all
rf_metrics = evaluate_model("Random Forest", y_test, rf_pred)
iso_metrics = evaluate_model("Isolation Forest", y_test, iso_pred)
ens_metrics = evaluate_model("Ensemble", y_test, ensemble_pred)

# Save summary table
summary = pd.DataFrame([rf_metrics, iso_metrics, ens_metrics])
print("\n=== Full Performance Summary ===")
print(summary)
summary.to_csv("model_performance_summary.csv", index=False)
