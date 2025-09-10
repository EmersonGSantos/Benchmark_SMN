import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Confusion matrices
conf_matrices = {
    "Random Forest": np.array([[11, 0],
                               [0, 439]]),
    "Isolation Forest": np.array([[0, 11],
                                  [399, 40]]),
    "Ensemble (RF+IF)": np.array([[0, 11],
                                  [0, 439]])
}

# Metrics for each model (from your output)
metrics = {
    "Random Forest": {
        "Accuracy": 1.000, "Precision": 1.000, "Recall": 1.000,
        "F1": 1.000, "Speed": "2408.84 pkt/s"
    },
    "Isolation Forest": {
        "Accuracy": 0.089, "Precision": 0.784, "Recall": 0.091,
        "F1": 0.163, "Speed": "2288.88 pkt/s"
    },
    "Ensemble (RF+IF)": {
        "Accuracy": 0.976, "Precision": 0.976, "Recall": 1.000,
        "F1": 0.988, "Speed": "—"   # replace with value if available
    }
}

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

for ax, (model, cm) in zip(axes, conf_matrices.items()):
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Predicted Negative", "Predicted Positive"],
                yticklabels=["Actual Negative", "Actual Positive"])
    ax.set_title(model, fontsize=14, fontweight="bold")
    
    # Build metrics text
    m = metrics[model]
    text = (f"Accuracy : {m['Accuracy']:.3f}\n"
            f"Precision: {m['Precision']:.3f}\n"
            f"Recall   : {m['Recall']:.3f}\n"
            f"F1 Score : {m['F1']:.3f}\n"
            f"Speed    : {m['Speed']}")
    
    ax.text(0.5, -0.35, text,
            ha="center", va="top", transform=ax.transAxes,
            fontsize=10, family="monospace")

plt.tight_layout()

# Save the figure
plt.savefig("evaluation_summary.png", dpi=300, bbox_inches="tight")
plt.show()
