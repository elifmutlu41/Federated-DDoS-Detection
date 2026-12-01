
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"

# Onceki gun hazirlanan verilerin okunmasi
X_train = np.load(PROCESSED_DIR / "X_train.npy")
X_test = np.load(PROCESSED_DIR / "X_test.npy")

y_train = np.load(PROCESSED_DIR / "y_train.npy")
y_test = np.load(PROCESSED_DIR / "y_test.npy")

# Onceki standardizasyonun geri alinmasi
old_scaler = joblib.load(
    PROCESSED_DIR / "scaler.pkl"
)

X_train = old_scaler.inverse_transform(
    X_train.astype(np.float64)
)

X_test = old_scaler.inverse_transform(
    X_test.astype(np.float64)
)

# Egitim ve dogrulama ayrimi
X_train, X_val, y_train, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

# Yeni standardizasyon
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

# Yeni veri klasoru
TRAINING_DIR = PROCESSED_DIR / "training"
TRAINING_DIR.mkdir(exist_ok=True)

# Verilerin kaydedilmesi
datasets = {
    "X_train": X_train.astype(np.float32),
    "X_val": X_val.astype(np.float32),
    "X_test": X_test.astype(np.float32),
    "y_train": y_train.astype(np.int64),
    "y_val": y_val.astype(np.int64),
    "y_test": y_test.astype(np.int64)
}

for name, array in datasets.items():
    assert np.isfinite(array).all()
    np.save(TRAINING_DIR / f"{name}.npy", array)

joblib.dump(
    scaler,
    TRAINING_DIR / "scaler.pkl"
)

print("=" * 50)
print("EGITIM VERILERININ HAZIRLANMASI")
print("=" * 50)

for name, array in datasets.items():
    print(f"{name}: {array.shape}")

print("\nSINIF DAGILIMLARI")

print("Egitim:", np.bincount(y_train))
print("Dogrulama:", np.bincount(y_val))
print("Test:", np.bincount(y_test))

print("\nEgitim verisi ilk 5 ozellik ortalamasi:")
print(np.round(X_train.mean(axis=0)[:5], 6))

print("\nEgitim verisi ilk 5 ozellik standart sapmasi:")
print(np.round(X_train.std(axis=0)[:5], 6))

print("\nVeriler basariyla kaydedildi.")
