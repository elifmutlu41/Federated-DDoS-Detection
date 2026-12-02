
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = BASE_DIR / "results"
PLOTS_DIR = BASE_DIR / "plots"

PLOTS_DIR.mkdir(exist_ok=True)

# Deney sonuclarinin okunmasi
original = pd.read_csv(
    RESULTS_DIR / "centralized_test_results.csv"
)

ablation = pd.read_csv(
    RESULTS_DIR / "ablation_test_results.csv"
)

original_history = pd.read_csv(
    RESULTS_DIR / "centralized_history.csv"
)

ablation_history = pd.read_csv(
    RESULTS_DIR / "ablation_history.csv"
)

# Sonuclarin birlestirilmesi
comparison = pd.concat(
    [original, ablation],
    ignore_index=True
)

comparison["feature_count"] = [37, 36]
comparison["parameter_count"] = [15266, 15138]

comparison.to_csv(
    RESULTS_DIR / "ablation_comparison.csv",
    index=False
)

# 1. Performans metriklerinin karsilastirilmasi

metrics = [
    "accuracy",
    "precision",
    "recall",
    "macro_f1"
]

labels = [
    "Accuracy",
    "Precision",
    "Recall",
    "Macro F1"
]

original_values = [
    original.loc[0, m] * 100
    for m in metrics
]

ablation_values = [
    ablation.loc[0, m] * 100
    for m in metrics
]

x = np.arange(len(metrics))
width = 0.35

plt.figure(figsize=(11, 6))

bars1 = plt.bar(
    x - width / 2,
    original_values,
    width,
    color="steelblue",
    label="With Number"
)

bars2 = plt.bar(
    x + width / 2,
    ablation_values,
    width,
    color="orange",
    label="Without Number"
)

plt.bar_label(
    bars1,
    fmt="%.4f%%",
    fontsize=8,
    padding=3
)

plt.bar_label(
    bars2,
    fmt="%.4f%%",
    fontsize=8,
    padding=3
)

plt.xticks(x, labels)
plt.ylabel("Score (%)")
plt.title("Ablation Study - Performance Comparison")
plt.ylim(0, 115)
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "ablation_performance_comparison.png",
    dpi=300
)

plt.close()


# 2. Egitim suresi karsilastirmasi

time_labels = [
    "Training Time",
    "Total Time"
]

original_times = [
    original.loc[0, "training_time_seconds"],
    original.loc[0, "total_time_seconds"]
]

ablation_times = [
    ablation.loc[0, "training_time_seconds"],
    ablation.loc[0, "total_time_seconds"]
]

x = np.arange(len(time_labels))

plt.figure(figsize=(9, 6))

bars1 = plt.bar(
    x - width / 2,
    original_times,
    width,
    color="steelblue",
    label="With Number"
)

bars2 = plt.bar(
    x + width / 2,
    ablation_times,
    width,
    color="orange",
    label="Without Number"
)

plt.bar_label(
    bars1,
    fmt="%.2f s",
    padding=3
)

plt.bar_label(
    bars2,
    fmt="%.2f s",
    padding=3
)

plt.xticks(x, time_labels)
plt.ylabel("Time (seconds)")
plt.title("Ablation Study - Training Time Comparison")

plt.ylim(
    0,
    max(original_times + ablation_times) * 1.2
)

plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "ablation_time_comparison.png",
    dpi=300
)

plt.close()


# 3. Egitim kaybi karsilastirmasi

plt.figure(figsize=(10, 6))

plt.plot(
    original_history["epoch"],
    original_history["train_loss"],
    marker="o",
    color="steelblue",
    label="With Number"
)

plt.plot(
    ablation_history["epoch"],
    ablation_history["train_loss"],
    marker="s",
    color="orange",
    label="Without Number"
)

plt.title("Ablation Study - Training Loss Comparison")
plt.xlabel("Epoch")
plt.ylabel("Training Loss")

plt.xticks(original_history["epoch"])

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "ablation_loss_comparison.png",
    dpi=300
)

plt.close()


# 4. Model parametre sayisi karsilastirmasi

plt.figure(figsize=(8, 6))

bars = plt.bar(
    ["With Number", "Without Number"],
    [15266, 15138],
    color=["steelblue", "orange"]
)

plt.bar_label(
    bars,
    fmt="%d",
    padding=5
)

plt.title("Ablation Study - Model Parameters")
plt.ylabel("Number of Parameters")
plt.ylim(0, 18000)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "ablation_parameter_comparison.png",
    dpi=300
)

plt.close()


# Terminal sonuclari

print("=" * 60)
print("ABLATION STUDY COMPARISON")
print("=" * 60)

print(
    comparison[[
        "method",
        "feature_count",
        "parameter_count",
        "accuracy",
        "macro_f1",
        "training_time_seconds"
    ]].to_string(index=False)
)

reduction = (
    (
        original_times[0] - ablation_times[0]
    ) / original_times[0]
) * 100

print(
    f"\nTraining time reduction: {reduction:.2f}%"
)

print("\nGenerated graphs:")

for file in sorted(
    PLOTS_DIR.glob("ablation_*comparison.png")
):
    print(file.name)

print("\nABLATION COMPARISON COMPLETED.")
