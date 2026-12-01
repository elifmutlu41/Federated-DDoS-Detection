
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, Subset

from model import DDoSClassifier
from data_loader import load_data
from training_utils import train_one_epoch, evaluate_model

torch.manual_seed(42)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

train_loader, val_loader, _ = load_data()

# Kucuk veri kumeleri ile teknik test
train_subset = Subset(
    train_loader.dataset,
    range(1024)
)

val_subset = Subset(
    val_loader.dataset,
    range(1024)
)

small_train_loader = DataLoader(
    train_subset,
    batch_size=64,
    shuffle=True
)

small_val_loader = DataLoader(
    val_subset,
    batch_size=64,
    shuffle=False
)

# Modelin olusturulmasi
model = DDoSClassifier().to(device)

# Kayip fonksiyonu
criterion = nn.CrossEntropyLoss()

# Optimizasyon algoritmasi
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

print("=" * 50)
print("MODEL EGITIM FONKSIYONLARI TESTI")
print("=" * 50)

print("Device:", device)
print("Optimizer: Adam")
print("Learning rate: 0.001")
print("Loss function: CrossEntropyLoss")

# Bir epoch egitim
train_metrics = train_one_epoch(
    model,
    small_train_loader,
    criterion,
    optimizer,
    device
)

# Dogrulama
val_metrics = evaluate_model(
    model,
    small_val_loader,
    criterion,
    device
)

print("\nEGITIM SONUCLARI")

for name, value in train_metrics.items():
    print(f"{name}: {value:.4f}")

print("\nDOGRULAMA SONUCLARI")

for name, value in val_metrics.items():
    print(f"{name}: {value:.4f}")

print("\nEGITIM FONKSIYONLARI BASARIYLA TEST EDILDI.")
