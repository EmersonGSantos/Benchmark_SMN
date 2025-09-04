import pandas as pd

# Load my own dataset
df = pd.read_csv("labeled_traffic.csv")


def map_labels(x):
    if str(x).lower() in ["normal", "benign"]:
        return 0   # Zero for Normal packets
    else:
        return 1   # One for Suspicious | Malicious packets


df["binary_label"] = df["label"].apply(map_labels)

print(df[["label", "binary_label"]].head())


df.to_csv("labeled_traffic_binary.csv", index=False)
