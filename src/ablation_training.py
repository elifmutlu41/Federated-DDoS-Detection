
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import random
import time

from pathlib import Path

from model import DDoSClassifier
from torch.utils.data import TensorDataset, DataLoader
from training_utils import (
    train_one_epoch,
    evaluate_model
)

# Proje klasorleri
BASE_DIR = Path(__file__).resolve().parent.parent

MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# Tekrarlanabilirlik
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Egitim parametreleri
EPOCHS = 20
BATCH_SIZE = 64
LEARNING_RATE = 0.001

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Verilerin yuklenmesi
ABLATION_DIR = BASE_DIR / "data" / "processed" / "ablation"

def load_ablation_data(split, shuffle=False):

    X = np.load(ABLATION_DIR / f"X_{split}.npy")
    y = np.load(ABLATION_DIR / f"y_{split}.npy")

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

train_loader = load_ablation_data("train", shuffle=True)
val_loader = load_ablation_data("val")

# Modelin olusturulmasi
model = DDoSClassifier(input_size=36).to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

print("=" * 65)
print("CENTRALIZED LEARNING - DDOS DETECTION")
print("=" * 65)

print("Device:", device)
print("Epochs:", EPOCHS)
print("Batch size:", BATCH_SIZE)
print("Learning rate:", LEARNING_RATE)

print("Training samples:",
      len(train_loader.dataset))

print("Validation samples:",
      len(val_loader.dataset))

# Egitim gecmisi
history = []

best_f1 = -1.0
best_epoch = 0

training_time = 0.0

total_start = time.perf_counter()

print("\nMODEL EGITIMI BASLIYOR...\n")

for epoch in range(1, EPOCHS + 1):

    epoch_start = time.perf_counter()

    # Model egitimi
    train_start = time.perf_counter()

    train_metrics = train_one_epoch(
        model,
        train_loader,
        criterion,
        optimizer,
        device
    )

    train_duration = (
        time.perf_counter() - train_start
    )

    training_time += train_duration

    # Model dogrulama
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
            MODELS_DIR / "ablation_best.pt"
        )

    epoch_duration = (
        time.perf_counter() - epoch_start
    )

    # Sonuclarin saklanmasi
    history.append({

        "epoch": epoch,

        "train_loss":
            train_metrics["loss"],

        "train_accuracy":
            train_metrics["accuracy"],

        "val_loss":
            val_metrics["loss"],

        "val_accuracy":
            val_metrics["accuracy"],

        "val_precision":
            val_metrics["precision"],

        "val_recall":
            val_metrics["recall"],

        "val_f1":
            val_metrics["f1"],

        "training_time":
            train_duration,

        "epoch_time":
            epoch_duration
    })

    print(
        f"Epoch [{epoch:02d}/{EPOCHS}] | "
        f"Train Loss: {train_metrics['loss']:.4f} | "
        f"Train Acc: {train_metrics['accuracy']:.4f} | "
        f"Val Loss: {val_metrics['loss']:.4f} | "
        f"Val Acc: {val_metrics['accuracy']:.4f} | "
        f"Val F1: {val_metrics['f1']:.4f} | "
        f"Time: {epoch_duration:.2f}s",
        flush=True
    )

    # Her epoch sonunda CSV dosyasini guncelle
    pd.DataFrame(history).to_csv(
        RESULTS_DIR / "ablation_history.csv",
        index=False
    )

total_time = time.perf_counter() - total_start

# Son epoch modelinin kaydedilmesi
torch.save(
    model.state_dict(),
    MODELS_DIR / "ablation_final.pt"
)

# Egitim ozeti
print("\n" + "=" * 65)
print("MERKEZI OGRENME EGITIM OZETI")
print("=" * 65)

print(f"Best epoch: {best_epoch}")
print(f"Best validation F1: {best_f1:.4f}")

print(
    f"Training time: {training_time:.2f} seconds"
)

print(
    f"Total time: {total_time:.2f} seconds"
)

print(
    f"Total time: {total_time / 60:.2f} minutes"
)

# Egitim ozetinin kaydedilmesi
summary = pd.DataFrame([{

    "method": "Centralized Without Number",
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,
    "best_epoch": best_epoch,
    "best_val_f1": best_f1,
    "training_time_seconds": training_time,
    "total_time_seconds": total_time

}])

summary.to_csv(
    RESULTS_DIR / "ablation_training_summary.csv",
    index=False
)

print("\nModel ve egitim sonuclari kaydedildi.")
print("MERKEZI OGRENME EGITIMI TAMAMLANDI.")
