import pandas as pd
import numpy as np
import time
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# === 1. Load dataset ===
df = pd.read_csv("labeled_traffic_binary.csv")

X = df.drop(columns=["binary_label"])
y = df["binary_label"]

# Encode categorical (string) columns
for col in X.columns:
    if X[col].dtype == "object":
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Train baseline Random Forest model (for detection step)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# === 2. Simulate batch processing + alert latency ===
batch_sizes = [100, 500, 1000, 2000, 5000]  # simulate streaming packet sizes
results = []

for size in batch_sizes:
    # Take a sample batch from X_test
    batch = X_test.sample(n=min(size, len(X_test)), random_state=42)
    
    start = time.time()
    
    # Detection step
    y_pred = model.predict(batch)
    
    # Simulate alerting (placeholder for email sending)
    time.sleep(0.1)  # simulate ~100ms email overhead
    
    end = time.time()
    
    latency = end - start
    
    results.append({"Batch Size": size, "Latency (s)": latency})

# === 3. Save results as Table (CSV) ===
latency_df = pd.DataFrame(results)
latency_df.to_csv("alert_latency_summary.csv", index=False)
print("✅ Table saved as 'alert_latency_summary.csv'")

# === 4. Plot Latency Graph ===
plt.figure(figsize=(8,5))
plt.plot(latency_df["Batch Size"], latency_df["Latency (s)"], marker="o")
plt.xlabel("Batch Size (Packets)")
plt.ylabel("Alert Latency (s)")
plt.title("Figure 5.x: Alert Latency vs Batch Size")
plt.grid(True)
plt.tight_layout()
plt.savefig("alert_latency_plot.png")
plt.show()
print("✅ Figure saved as 'alert_latency_plot.png'")

