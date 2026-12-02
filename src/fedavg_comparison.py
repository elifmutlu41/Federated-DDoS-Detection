
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
PLOTS_DIR = BASE_DIR / "plots"

PLOTS_DIR.mkdir(exist_ok=True)


# Deney sonuclarinin okunmasi

iid_history = pd.read_csv(
    RESULTS_DIR / "fedavg_iid_history.csv"
)

noniid_history = pd.read_csv(
    RESULTS_DIR / "fedavg_noniid_history.csv"
)

iid = pd.read_csv(
    RESULTS_DIR / "fedavg_iid_test_results.csv"
).iloc[0]

noniid = pd.read_csv(
    RESULTS_DIR / "fedavg_noniid_test_results.csv"
).iloc[0]


def save_plot(filename):

    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / filename,
        dpi=300
    )

    plt.close()

    print("Saved:", filename)


# 1. Validation Loss Comparison

plt.figure(figsize=(9, 6))

plt.plot(
    iid_history["round"],
    iid_history["val_loss"],
    marker="o",
    color="steelblue",
    label="FedAvg IID"
)

plt.plot(
    noniid_history["round"],
    noniid_history["val_loss"],
    marker="s",
    color="darkorange",
    label="FedAvg Non-IID"
)

plt.xlabel("Global Round")
plt.ylabel("Validation Loss")
plt.title("FedAvg - Validation Loss Comparison")
plt.xticks(range(1, 17))
plt.legend()
plt.grid(alpha=0.3)

save_plot("fedavg_loss_comparison.png")


# 2. Macro F1 Comparison

plt.figure(figsize=(9, 6))

plt.plot(
    iid_history["round"],
    iid_history["val_f1"] * 100,
    marker="o",
    color="steelblue",
    label="FedAvg IID"
)

plt.plot(
    noniid_history["round"],
    noniid_history["val_f1"] * 100,
    marker="s",
    color="darkorange",
    label="FedAvg Non-IID"
)

plt.xlabel("Global Round")
plt.ylabel("Validation Macro F1 (%)")
plt.title("FedAvg - Macro F1 Comparison")
plt.xticks(range(1, 17))
plt.legend()
plt.grid(alpha=0.3)

plt.ticklabel_format(
    axis="y",
    style="plain",
    useOffset=False
)

save_plot("fedavg_f1_comparison.png")


# 3. Test Performance Comparison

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

x = np.arange(len(metrics))
width = 0.35

plt.figure(figsize=(11, 6))

bars1 = plt.bar(
    x - width / 2,
    [iid[m] * 100 for m in metrics],
    width,
    label="FedAvg IID",
    color="steelblue"
)

bars2 = plt.bar(
    x + width / 2,
    [noniid[m] * 100 for m in metrics],
    width,
    label="FedAvg Non-IID",
    color="darkorange"
)

plt.bar_label(bars1, fmt="%.4f", padding=4)
plt.bar_label(bars2, fmt="%.4f", padding=4)

plt.xticks(x, labels)
plt.ylabel("Score (%)")
plt.title("FedAvg - Test Performance Comparison")
plt.ylim(0, 112)
plt.legend()
plt.grid(axis="y", alpha=0.3)

save_plot("fedavg_test_comparison.png")


# 4. Classification Error Comparison

error_labels = [
    "False Positive",
    "False Negative",
    "Total Errors"
]

iid_errors = [
    iid["false_positive"],
    iid["false_negative"],
    iid["false_positive"] + iid["false_negative"]
]

noniid_errors = [
    noniid["false_positive"],
    noniid["false_negative"],
    noniid["false_positive"] + noniid["false_negative"]
]

x = np.arange(len(error_labels))

plt.figure(figsize=(9, 6))

bars1 = plt.bar(
    x - width / 2,
    iid_errors,
    width,
    color="steelblue",
    label="FedAvg IID"
)

bars2 = plt.bar(
    x + width / 2,
    noniid_errors,
    width,
    color="darkorange",
    label="FedAvg Non-IID"
)

plt.bar_label(bars1, fmt="%d", padding=4)
plt.bar_label(bars2, fmt="%d", padding=4)

plt.xticks(x, error_labels)
plt.ylabel("Number of Errors")
plt.title("FedAvg - Classification Error Comparison")
plt.ylim(0, max(iid_errors + noniid_errors) + 2)
plt.legend()
plt.grid(axis="y", alpha=0.3)

save_plot("fedavg_error_comparison.png")


# 5. Training Time Comparison

plt.figure(figsize=(8, 6))

bars = plt.bar(
    ["FedAvg IID", "FedAvg Non-IID"],
    [
        iid["training_time_seconds"],
        noniid["training_time_seconds"]
    ],
    color=["steelblue", "darkorange"]
)

plt.bar_label(
    bars,
    fmt="%.2f s",
    padding=5
)

plt.ylabel("Training Time (seconds)")
plt.title("FedAvg - Observed Training Time")

plt.ylim(
    0,
    max(
        iid["training_time_seconds"],
        noniid["training_time_seconds"]
    ) * 1.2
)

plt.figtext(
    0.5,
    0.01,
    "Note: CPU thread settings differ between experiments.",
    ha="center",
    fontsize=9
)

plt.grid(axis="y", alpha=0.3)

save_plot("fedavg_time_comparison.png")


# 6. Communication Cost Comparison

plt.figure(figsize=(9, 6))

plt.plot(
    iid_history["round"],
    iid_history["cumulative_communication_bytes"]
    / (1024 ** 2),
    marker="o",
    linewidth=3,
    color="steelblue",
    label="FedAvg IID"
)

plt.plot(
    noniid_history["round"],
    noniid_history["cumulative_communication_bytes"]
    / (1024 ** 2),
    linestyle="--",
    marker="x",
    color="darkorange",
    label="FedAvg Non-IID"
)

plt.xlabel("Global Round")
plt.ylabel("Communication Cost (MiB)")
plt.title("FedAvg - Communication Cost Comparison")
plt.xticks(range(1, 17))
plt.legend()
plt.grid(alpha=0.3)

save_plot("fedavg_communication_comparison.png")


# Karsilastirma tablosunun kaydedilmesi

comparison = pd.DataFrame([iid, noniid])

comparison.to_csv(
    RESULTS_DIR / "fedavg_comparison.csv",
    index=False
)

print("\nComparison results saved.")
print("ALL FEDAVG COMPARISON GRAPHS CREATED.")
