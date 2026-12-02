
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
PLOTS_DIR = BASE_DIR / "plots"

PLOTS_DIR.mkdir(exist_ok=True)

history = pd.read_csv(
    RESULTS_DIR / "fedavg_noniid_history.csv"
)

test = pd.read_csv(
    RESULTS_DIR / "fedavg_noniid_test_results.csv"
).iloc[0]

initial = pd.read_csv(
    RESULTS_DIR / "fedavg_noniid_initial_metrics.csv"
).iloc[0]

rounds = history["round"]

best_round = int(test["best_round"])


def save_plot(filename):

    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / filename,
        dpi=300
    )

    plt.close()

    print("Saved:", filename)


# 1. Training and Validation Loss

plt.figure(figsize=(9, 6))

plt.plot(
    rounds,
    history["train_loss"],
    marker="o",
    color="steelblue",
    label="Training Loss"
)

plt.plot(
    rounds,
    history["val_loss"],
    marker="s",
    color="darkorange",
    label="Validation Loss"
)

plt.xlabel("Global Round")
plt.ylabel("Loss")
plt.title("FedAvg Non-IID - Training and Validation Loss")
plt.xticks(rounds)
plt.legend()
plt.grid(alpha=0.3)

save_plot("fedavg_noniid_loss.png")


# 2. Training and Validation Accuracy

plt.figure(figsize=(9, 6))

plt.plot(
    rounds,
    history["train_accuracy"] * 100,
    marker="o",
    color="steelblue",
    label="Local Training Accuracy"
)

plt.plot(
    rounds,
    history["val_accuracy"] * 100,
    marker="s",
    color="seagreen",
    label="Global Validation Accuracy"
)

plt.xlabel("Global Round")
plt.ylabel("Accuracy (%)")
plt.title("FedAvg Non-IID - Accuracy per Round")
plt.xticks(rounds)
plt.legend()
plt.grid(alpha=0.3)

save_plot("fedavg_noniid_accuracy.png")


# 3. Validation Metrics

plt.figure(figsize=(9, 6))

metrics = {
    "val_precision": "Macro Precision",
    "val_recall": "Macro Recall",
    "val_f1": "Macro F1"
}

for column, label in metrics.items():

    plt.plot(
        rounds,
        history[column] * 100,
        marker="o",
        label=label
    )

plt.axvline(
    best_round,
    color="red",
    linestyle="--",
    label=f"Best Round: {best_round}"
)

plt.xlabel("Global Round")
plt.ylabel("Score (%)")
plt.title("FedAvg Non-IID - Validation Metrics")
plt.xticks(rounds)
plt.legend()
plt.grid(alpha=0.3)

save_plot("fedavg_noniid_validation_metrics.png")


# 4. Convergence Analysis

convergence_rounds = np.concatenate(
    ([0], rounds.to_numpy())
)

convergence_f1 = np.concatenate(
    ([initial["f1"]], history["val_f1"].to_numpy())
)

plt.figure(figsize=(9, 6))

plt.plot(
    convergence_rounds,
    convergence_f1 * 100,
    marker="o",
    color="seagreen",
    label="Validation Macro F1"
)

plt.axhline(
    99,
    color="red",
    linestyle="--",
    label="Target F1: 99%"
)

plt.xlabel("Global Round")
plt.ylabel("Macro F1 (%)")
plt.title("FedAvg Non-IID - Convergence Analysis")
plt.xticks(convergence_rounds)
plt.ylim(0, 105)
plt.legend()
plt.grid(alpha=0.3)

save_plot("fedavg_noniid_convergence.png")


# 5. Communication Cost

communication_mib = (
    history["cumulative_communication_bytes"]
    / (1024 ** 2)
)

plt.figure(figsize=(9, 6))

plt.plot(
    rounds,
    communication_mib,
    marker="o",
    color="darkorange"
)

plt.xlabel("Global Round")
plt.ylabel("Communication Cost (MiB)")
plt.title("FedAvg Non-IID - Cumulative Communication Cost")
plt.xticks(rounds)
plt.grid(alpha=0.3)

plt.annotate(
    f"{communication_mib.iloc[-1]:.4f} MiB",
    xy=(rounds.iloc[-1], communication_mib.iloc[-1]),
    xytext=(-85, 15),
    textcoords="offset points"
)

save_plot("fedavg_noniid_communication.png")


# 6. Round Duration

plt.figure(figsize=(10, 6))

plt.bar(
    rounds,
    history["round_time"],
    color="steelblue",
    label="Total Round Time"
)

plt.plot(
    rounds,
    history["training_time"],
    color="darkorange",
    marker="o",
    label="Local Training Time"
)

plt.xlabel("Global Round")
plt.ylabel("Time (seconds)")
plt.title("FedAvg Non-IID - Round Duration")
plt.xticks(rounds)
plt.legend()
plt.grid(axis="y", alpha=0.3)

save_plot("fedavg_noniid_round_duration.png")


# 7. Final Test Performance

metric_names = [
    "Accuracy",
    "Precision",
    "Recall",
    "Macro F1"
]

metric_values = [
    test["accuracy"] * 100,
    test["precision"] * 100,
    test["recall"] * 100,
    test["macro_f1"] * 100
]

plt.figure(figsize=(9, 6))

bars = plt.bar(
    metric_names,
    metric_values,
    color=[
        "steelblue",
        "darkorange",
        "seagreen",
        "mediumpurple"
    ]
)

plt.bar_label(
    bars,
    fmt="%.4f%%",
    padding=5
)

plt.ylabel("Score (%)")
plt.title("FedAvg Non-IID - Final Test Performance")
plt.ylim(0, 110)
plt.grid(axis="y", alpha=0.3)

save_plot("fedavg_noniid_test_performance.png")


print("\nALL FEDAVG NON-IID GRAPHS CREATED.")

