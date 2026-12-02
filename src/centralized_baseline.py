
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import random
import time

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader

from model import DDoSClassifier
from training_utils import train_one_epoch, evaluate_model

# Proje klasorleri

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed" / "federated"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# Deney parametreleri

SEED = 42
EPOCHS = 20
BATCH_SIZE = 64
LEARNING_RATE = 0.001

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cpu")


# Veri yukleme fonksiyonu

def load_data(split, shuffle=False):

    X = np.load(DATA_DIR / f"X_{split}.npy")
    y = np.load(DATA_DIR / f"y_{split}.npy")

    dataset = TensorDataset(
        torch.from_numpy(X).float(),
        torch.from_numpy(y).long()
    )

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0,
        generator=torch.Generator().manual_seed(SEED)
        if shuffle else None
    )


train_loader = load_data("train", shuffle=True)
val_loader = load_data("val")

# Modelin olusturulmasi

model = DDoSClassifier(input_size=36).to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

history = []

best_f1 = -1.0
best_epoch = 0

total_training_time = 0.0

print("=" * 65)
print("CENTRALIZED BASELINE - FEDERATED DATASET")
print("=" * 65)

print("Device:", device)
print("Feature count:", 36)
print("Epochs:", EPOCHS)
print("Batch size:", BATCH_SIZE)
print("Learning rate:", LEARNING_RATE)

print("Training samples:", len(train_loader.dataset))
print("Validation samples:", len(val_loader.dataset))

print("\nMODEL TRAINING STARTED...\n")

total_start = time.perf_counter()

# Model egitimi

for epoch in range(1, EPOCHS + 1):

    epoch_start = time.perf_counter()

    train_start = time.perf_counter()

    train_metrics = train_one_epoch(
        model,
        train_loader,
        criterion,
        optimizer,
        device
    )

    training_time = time.perf_counter() - train_start

    total_training_time += training_time

    val_metrics = evaluate_model(
        model,
        val_loader,
        criterion,
        device
    )

    # En iyi modelin kaydedilmesi

    if val_metrics["f1"] > best_f1:

        best_f1 = val_metrics["f1"]
        best_epoch = epoch

        torch.save(
            model.state_dict(),
            MODELS_DIR / "baseline_best.pt"
        )

    epoch_time = time.perf_counter() - epoch_start

    history.append({

        "epoch": epoch,

        "train_loss": train_metrics["loss"],
        "train_accuracy": train_metrics["accuracy"],

        "val_loss": val_metrics["loss"],
        "val_accuracy": val_metrics["accuracy"],
        "val_precision": val_metrics["precision"],
        "val_recall": val_metrics["recall"],
        "val_f1": val_metrics["f1"],

        "training_time": training_time,
        "epoch_time": epoch_time

    })

    pd.DataFrame(history).to_csv(
        RESULTS_DIR / "baseline_history.csv",
        index=False
    )

    print(
        f"Epoch [{epoch:02d}/{EPOCHS}] | "
        f"Train Loss: {train_metrics['loss']:.4f} | "
        f"Train Acc: {train_metrics['accuracy']:.4f} | "
        f"Val Loss: {val_metrics['loss']:.4f} | "
        f"Val Acc: {val_metrics['accuracy']:.4f} | "
        f"Val F1: {val_metrics['f1']:.4f} | "
        f"Time: {epoch_time:.2f}s"
    )

total_time = time.perf_counter() - total_start

# Son modelin kaydedilmesi

torch.save(
    model.state_dict(),
    MODELS_DIR / "baseline_final.pt"
)

# Egitim ozetinin kaydedilmesi

summary = pd.DataFrame([{

    "method": "Centralized Baseline",
    "feature_count": 36,
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,

    "best_epoch": best_epoch,
    "best_val_f1": best_f1,

    "training_time_seconds": total_training_time,
    "total_time_seconds": total_time

}])

summary.to_csv(
    RESULTS_DIR / "baseline_training_summary.csv",
    index=False
)

print("\n" + "=" * 65)
print("CENTRALIZED BASELINE TRAINING SUMMARY")
print("=" * 65)

print("Best epoch:", best_epoch)

print(
    f"Best validation F1: {best_f1:.8f}"
)

print(
    f"Training time: {total_training_time:.2f} seconds"
)

print(
    f"Total time: {total_time:.2f} seconds"
)

print(
    f"Total time: {total_time / 60:.2f} minutes"
)

print("\nModel and training results saved.")
print("CENTRALIZED BASELINE TRAINING COMPLETED.")
