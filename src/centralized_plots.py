
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = BASE_DIR / "results"
PLOTS_DIR = BASE_DIR / "plots"

PLOTS_DIR.mkdir(exist_ok=True)

# Egitim ve test sonuclarinin okunmasi
history = pd.read_csv(
    RESULTS_DIR / "centralized_history.csv"
)

results = pd.read_csv(
    RESULTS_DIR / "centralized_test_results.csv"
)

epochs = history["epoch"]

# 1. Training and Validation Loss
plt.figure(figsize=(10, 6))

plt.plot(
    epochs,
    history["train_loss"],
    marker="o",
    color="steelblue",
    label="Training Loss"
)

plt.plot(
    epochs,
    history["val_loss"],
    marker="s",
    color="orange",
    label="Validation Loss"
)

plt.title("Centralized Learning - Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.xticks(epochs)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "centralized_loss.png",
    dpi=300
)

plt.close()


# 2. Training and Validation Accuracy
plt.figure(figsize=(10, 6))

plt.plot(
    epochs,
    history["train_accuracy"] * 100,
    marker="o",
    color="steelblue",
    label="Training Accuracy"
)

plt.plot(
    epochs,
    history["val_accuracy"] * 100,
    marker="s",
    color="orange",
    label="Validation Accuracy"
)

plt.title("Centralized Learning - Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.xticks(epochs)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "centralized_accuracy.png",
    dpi=300
)

plt.close()


# 3. Validation Metrics
plt.figure(figsize=(10, 6))

plt.plot(
    epochs,
    history["val_precision"] * 100,
    marker="o",
    label="Macro Precision"
)

plt.plot(
    epochs,
    history["val_recall"] * 100,
    marker="s",
    label="Macro Recall"
)

plt.plot(
    epochs,
    history["val_f1"] * 100,
    marker="^",
    label="Macro F1-Score"
)

plt.title("Centralized Learning - Validation Metrics")
plt.xlabel("Epoch")
plt.ylabel("Score (%)")
plt.xticks(epochs)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "centralized_validation_metrics.png",
    dpi=300
)

plt.close()


# 4. Epoch Duration
plt.figure(figsize=(10, 6))

bars = plt.bar(
    epochs,
    history["epoch_time"],
    color="steelblue"
)

plt.bar_label(
    bars,
    fmt="%.1f",
    fontsize=8,
    padding=3
)

plt.axhline(
    history["epoch_time"].mean(),
    color="red",
    linestyle="--",
    label="Average Duration"
)

plt.title("Centralized Learning - Epoch Duration")
plt.xlabel("Epoch")
plt.ylabel("Time (seconds)")
plt.xticks(epochs)

plt.ylim(
    0,
    history["epoch_time"].max() * 1.2
)

plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "centralized_epoch_duration.png",
    dpi=300
)

plt.close()


# 5. Final Test Performance
metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "Macro F1"
]

values = [
    results.loc[0, "accuracy"] * 100,
    results.loc[0, "precision"] * 100,
    results.loc[0, "recall"] * 100,
    results.loc[0, "macro_f1"] * 100
]

plt.figure(figsize=(9, 6))

bars = plt.bar(
    metrics,
    values,
    color=[
        "steelblue",
        "orange",
        "seagreen",
        "mediumpurple"
    ]
)

plt.bar_label(
    bars,
    fmt="%.4f%%",
    padding=5
)

plt.title("Centralized Learning - Test Performance")
plt.ylabel("Score (%)")
plt.ylim(0, 110)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "centralized_test_performance.png",
    dpi=300
)

plt.close()

print("=" * 50)
print("CENTRALIZED LEARNING GRAPHS")
print("=" * 50)

for file in sorted(
    PLOTS_DIR.glob("centralized_*.png")
):
    print(file.name)

print("\nTum performans grafikleri kaydedildi.")
