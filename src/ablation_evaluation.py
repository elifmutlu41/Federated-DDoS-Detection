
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

# Proje klasorleri
BASE_DIR = Path(__file__).resolve().parent.parent

MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
PLOTS_DIR = BASE_DIR / "plots"

ABLATION_DIR = BASE_DIR / "data" / "processed" / "ablation"

RESULTS_DIR.mkdir(exist_ok=True)
PLOTS_DIR.mkdir(exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# 36 ozellikli test verilerinin yuklenmesi
X_test = np.load(ABLATION_DIR / "X_test.npy")
y_test = np.load(ABLATION_DIR / "y_test.npy")

test_dataset = TensorDataset(
    torch.from_numpy(X_test).float(),
    torch.from_numpy(y_test).long()
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False,
    num_workers=0
)

# Number ozelligi olmayan model
model = DDoSClassifier(input_size=36).to(device)

# En iyi model agirliklarinin yuklenmesi
model.load_state_dict(
    torch.load(
        MODELS_DIR / "ablation_best.pt",
        map_location=device,
        weights_only=True
    )
)

model.eval()

criterion = nn.CrossEntropyLoss()

all_labels = []
all_predictions = []

total_loss = 0.0
total_samples = 0

print("=" * 65)
print("CENTRALIZED WITHOUT NUMBER - TEST EVALUATION")
print("=" * 65)

print("Device:", device)
print("Feature count:", X_test.shape[1])
print("Test samples:", len(test_loader.dataset))

# Test islemi
start_time = time.perf_counter()

with torch.no_grad():

    for features, labels in test_loader:

        features = features.to(device)
        labels = labels.to(device)

        outputs = model(features)

        loss = criterion(outputs, labels)

        predictions = outputs.argmax(dim=1)

        total_loss += loss.item() * labels.size(0)
        total_samples += labels.size(0)

        all_labels.extend(labels.cpu().tolist())

        all_predictions.extend(
            predictions.cpu().tolist()
        )

test_time = time.perf_counter() - start_time

# Performans metriklerinin hesaplanmasi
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

f1 = f1_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

test_loss = total_loss / total_samples

# Confusion Matrix
cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()

# Terminal sonuclari
print("\nTEST PERFORMANCE")

print(f"Test Loss: {test_loss:.8f}")
print(f"Accuracy: {accuracy:.8f}")
print(f"Macro Precision: {precision:.8f}")
print(f"Macro Recall: {recall:.8f}")
print(f"Macro F1-Score: {f1:.8f}")
print(f"Test Time: {test_time:.4f} seconds")

print("\nCONFUSION MATRIX")
print(cm)

print("\nTrue Negative:", tn)
print("False Positive:", fp)
print("False Negative:", fn)
print("True Positive:", tp)

# Siniflandirma raporu
print("\nCLASSIFICATION REPORT")

report = classification_report(
    all_labels,
    all_predictions,
    labels=[0, 1],
    target_names=["Benign", "DDoS"],
    digits=6,
    zero_division=0
)

print(report)

# Egitim ozetinin okunmasi
training_summary = pd.read_csv(
    RESULTS_DIR / "ablation_training_summary.csv"
)

# Test sonuclarinin kaydedilmesi
results = pd.DataFrame([{

    "method": "Centralized Without Number",
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "macro_f1": f1,
    "test_loss": test_loss,

    "training_time_seconds":
        training_summary.loc[
            0, "training_time_seconds"
        ],

    "total_time_seconds":
        training_summary.loc[
            0, "total_time_seconds"
        ],

    "test_time_seconds": test_time,

    "epochs":
        training_summary.loc[0, "epochs"],

    "best_epoch":
        training_summary.loc[0, "best_epoch"],

    "true_negative": tn,
    "false_positive": fp,
    "false_negative": fn,
    "true_positive": tp,

    "communication_bytes": 0

}])

results.to_csv(
    RESULTS_DIR / "ablation_test_results.csv",
    index=False
)

# Classification Report kaydi
with open(
    RESULTS_DIR / "ablation_classification_report.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(report)

# Confusion Matrix grafigi
plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Benign", "DDoS"],
    yticklabels=["Benign", "DDoS"]
)

plt.title(
    "Centralized Without Number - Confusion Matrix"
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")

plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "ablation_confusion_matrix.png",
    dpi=300
)

plt.close()

print("\nTest sonuclari kaydedildi.")
print("Confusion Matrix grafigi kaydedildi.")
print("ABLATION MODEL EVALUATION COMPLETED.")
