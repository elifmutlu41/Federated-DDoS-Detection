
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
PLOTS_DIR = BASE_DIR / "plots"

PLOTS_DIR.mkdir(exist_ok=True)

results = pd.read_csv(
    RESULTS_DIR / "fedavg_integration_test.csv"
)

# Entegrasyon testindeki baslangic degerleri

initial_accuracy = 0.67915102
initial_f1 = 0.42013681

# Kaydedilen global model sonuclari

final_accuracy = results.loc[0, "val_accuracy"]
final_f1 = results.loc[0, "val_f1"]

metrics = ["Accuracy", "Macro F1"]

before = [
    initial_accuracy * 100,
    initial_f1 * 100
]

after = [
    final_accuracy * 100,
    final_f1 * 100
]

x = np.arange(len(metrics))
width = 0.35

fig, ax = plt.subplots(figsize=(9, 6))

bars1 = ax.bar(
    x - width / 2,
    before,
    width,
    label="Before Training",
    color="steelblue"
)

bars2 = ax.bar(
    x + width / 2,
    after,
    width,
    label="After First Round",
    color="seagreen"
)

ax.bar_label(bars1, fmt="%.4f%%", padding=4)
ax.bar_label(bars2, fmt="%.4f%%", padding=4)

ax.set_title("FedAvg - First Global Round Performance")
ax.set_ylabel("Score (%)")
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.set_ylim(0, 115)
ax.legend()
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "fedavg_first_round_performance.png",
    dpi=300
)

plt.close()

print("FedAvg integration graph saved.")
