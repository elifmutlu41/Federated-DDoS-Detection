
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time

from pathlib import Path

from torch.utils.data import TensorDataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from model import DDoSClassifier


# CPU is parcacigi sinirlandirmasi

torch.set_num_threads(2)


# Proje klasorleri

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed" / "federated"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
PLOTS_DIR = BASE_DIR / "plots"

RESULTS_DIR.mkdir(exist_ok=True)
PLOTS_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cpu")
BATCH_SIZE = 64
TARGET_F1 = 0.99


# Tamamlanan egitim turlarinin okunmasi

history = pd.read_csv(
    RESULTS_DIR / "fedavg_noniid_history.csv"
)

completed_rounds = len(history)

best_index = history["val_f1"].idxmax()

best_round = int(
    history.loc[best_index, "round"]
)

best_val_f1 = history.loc[best_index, "val_f1"]

training_time = history["training_time"].sum()

total_time = history["round_time"].sum()

communication_bytes = int(
    history["communication_bytes"].sum()
)

communication_mib = communication_bytes / (1024 ** 2)

local_epochs = int(history.iloc[0]["local_epochs"])


# Hedef F1 degerine ulasilan tur

target_rows = history[
    history["val_f1"] >= TARGET_F1
]

target_round = None
target_communication_bytes = None

if not target_rows.empty:

    target_round = int(
        target_rows.iloc[0]["round"]
    )

    target_communication_bytes = int(
        target_rows.iloc[0]["cumulative_communication_bytes"]
    )


# Test verilerinin yuklenmesi

X_test = np.load(DATA_DIR / "X_test.npy")
y_test = np.load(DATA_DIR / "y_test.npy")

test_dataset = TensorDataset(
    torch.from_numpy(X_test).float(),
    torch.from_numpy(y_test).long()
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# En basarili global modelin yuklenmesi

model = DDoSClassifier(
    input_size=X_test.shape[1]
).to(DEVICE)

model.load_state_dict(
    torch.load(
        MODELS_DIR / "fedavg_noniid_best.pt",
        map_location=DEVICE,
        weights_only=True
    )
)

model.eval()

criterion = nn.CrossEntropyLoss()

parameter_count = sum(
    p.numel() for p in model.parameters()
)


print("=" * 65)
print("FEDAVG - NON-IID TEST EVALUATION")
print("=" * 65)

print("Device:", DEVICE)
print("Completed rounds:", completed_rounds)
print("Best round:", best_round)
print("Test samples:", len(X_test))
print("Feature count:", X_test.shape[1])
print("Model parameters:", parameter_count)


# Modelin test edilmesi

all_labels = []
all_predictions = []

total_loss = 0.0

test_start = time.perf_counter()

with torch.no_grad():

    for features, labels in test_loader:

        features = features.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(features)

        loss = criterion(outputs, labels)

        predictions = outputs.argmax(dim=1)

        total_loss += loss.item() * labels.size(0)

        all_labels.extend(labels.cpu().tolist())

        all_predictions.extend(
            predictions.cpu().tolist()
        )

test_time = time.perf_counter() - test_start

test_loss = total_loss / len(y_test)


# Performans metrikleri

accuracy = accuracy_score(
    all_labels, all_predictions
)

precision = precision_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

recall = recall_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)


# Confusion matrix

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()


# Siniflandirma raporu

report = classification_report(
    all_labels,
    all_predictions,
    labels=[0, 1],
    target_names=["Benign", "DDoS"],
    digits=6,
    zero_division=0
)


# Test sonuclarinin kaydedilmesi

results = pd.DataFrame([{

    "method": "FedAvg",
    "partition": "noniid",

    "feature_count": X_test.shape[1],
    "parameter_count": parameter_count,

    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "macro_f1": macro_f1,
    "test_loss": test_loss,

    "global_rounds": completed_rounds,
    "planned_rounds": 16,
    "local_epochs": local_epochs,
    "num_clients": 5,

    "best_round": best_round,
    "best_val_f1": best_val_f1,

    "target_f1": TARGET_F1,
    "target_round": target_round,

    "target_communication_bytes":
        target_communication_bytes,

    "training_time_seconds": training_time,
    "total_time_seconds": total_time,
    "test_time_seconds": test_time,

    "communication_bytes": communication_bytes,
    "communication_mib": communication_mib,

    "true_negative": int(tn),
    "false_positive": int(fp),
    "false_negative": int(fn),
    "true_positive": int(tp),

    "training_interrupted": False

}])

results.to_csv(
    RESULTS_DIR / "fedavg_noniid_test_results.csv",
    index=False
)

with open(
    RESULTS_DIR / "fedavg_noniid_classification_report.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(report)


# Confusion matrix grafigi

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Benign", "DDoS"],
    yticklabels=["Benign", "DDoS"]
)

plt.title("FedAvg Non-IID - Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")

plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "fedavg_noniid_confusion_matrix.png",
    dpi=300
)

plt.close()


# Terminal sonuclari

print("\n" + "=" * 65)
print("TEST PERFORMANCE")
print("=" * 65)

print(f"Test Loss: {test_loss:.8f}")
print(f"Accuracy: {accuracy:.8f}")
print(f"Precision: {precision:.8f}")
print(f"Recall: {recall:.8f}")
print(f"Macro F1: {macro_f1:.8f}")

print("\nCONFUSION MATRIX")
print(cm)

print("\nCLASSIFICATION REPORT")
print(report)

print("\n" + "=" * 65)
print("TRAINING AND COMMUNICATION SUMMARY")
print("=" * 65)

print("Completed rounds:", completed_rounds)
print("Local epochs:", local_epochs)
print("Best round:", best_round)
print(f"Best validation F1: {best_val_f1:.8f}")

print("Target F1 reached at round:", target_round)

print(
    "Communication to target:",
    target_communication_bytes,
    "bytes"
)

print(f"Local training time: {training_time:.2f}s")

print(f"Completed rounds time: {total_time:.2f}s")

print(f"Completed rounds time: {total_time / 60:.2f} min")

print(f"Test time: {test_time:.4f}s")

print("Communication bytes:", communication_bytes)

print(f"Communication MiB: {communication_mib:.4f}")

print("\nTest results saved.")
print("Classification report saved.")
print("Confusion matrix saved.")

print("\nFEDAVG NON-IID EVALUATION COMPLETED.")

