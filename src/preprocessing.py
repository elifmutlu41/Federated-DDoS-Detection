
import pandas as pd
import numpy as np
from pathlib import Path

# Klasor yollarinin tanimlanmasi
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Birlesik veri setinin okunmasi
df = pd.read_csv(
    DATA_DIR / "combined_ddos_dataset.csv"
)

print("=" * 50)
print("VERI ON ISLEME")
print("=" * 50)

print("Baslangic veri boyutu:", df.shape)

# Baslangic kayit sayisi
initial_count = len(df)

# Eksik deger kontrolu
print("\nEksik deger sayisi:")
print(df.isnull().sum().sum())

# Sonsuz deger kontrolu
print("\nSonsuz deger sayisi:")
print(np.isinf(df).sum().sum())

# Sonsuz degerleri NaN degerine donusturme
df.replace(
    [np.inf, -np.inf],
    np.nan,
    inplace=True
)

# Eksik deger iceren satirlari silme
df.dropna(inplace=True)

removed_count = initial_count - len(df)

print("\nTEMIZLEME SONUCLARI")
print("-" * 50)

print("Silinen kayit sayisi:", removed_count)
print("Kalan kayit sayisi:", len(df))
print("Yeni veri boyutu:", df.shape)

print("\nKalan eksik deger:")
print(df.isnull().sum().sum())

print("\nKalan sonsuz deger:")
print(np.isinf(df).sum().sum())


# Tekrar eden kayitlarin temizlenmesi
print("\n" + "=" * 50)
print("TEKRAR EDEN KAYITLARIN TEMIZLENMESI")
print("=" * 50)

before_duplicates = len(df)

duplicate_count = df.duplicated().sum()

print("Temizleme oncesi kayit:", before_duplicates)
print("Tekrar eden kayit sayisi:", duplicate_count)

# Tekrar eden satirlarin silinmesi
df.drop_duplicates(inplace=True)

after_duplicates = len(df)

print("Silinen kayit sayisi:",
      before_duplicates - after_duplicates)

print("Kalan kayit sayisi:", after_duplicates)
print("Kalan tekrar sayisi:", df.duplicated().sum())

# Farkli etiketlere sahip ozdes kayitlar
print("\n" + "=" * 50)
print("CELISKILI ETIKET KONTROLU")
print("=" * 50)

feature_columns = [
    col for col in df.columns
    if col != "label"
]

conflict_mask = df.duplicated(
    subset=feature_columns,
    keep=False
)

conflict_count = conflict_mask.sum()

print("Celiskili etikete sahip kayit sayisi:",
      conflict_count)

# Sabit sutunlarin belirlenmesi
print("\n" + "=" * 50)
print("SABIT SUTUN ANALIZI")
print("=" * 50)

constant_columns = df.columns[
    df.nunique() == 1
].tolist()

print("Sabit sutunlar:", constant_columns)

# Guncel sinif dagilimi
print("\n" + "=" * 50)
print("GUNCEL SINIF DAGILIMI")
print("=" * 50)

print(df["label"].value_counts())

print("\nYuzdesel dagilim:")

print(
    df["label"].value_counts(normalize=True) * 100
)

print("\nGuncel veri boyutu:", df.shape)


# Sabit sutunlarin cikarilmasi
print("\n" + "=" * 50)
print("SABIT SUTUNLARIN CIKARILMASI")
print("=" * 50)

columns_to_drop = ["Telnet", "SMTP"]

df.drop(
    columns=columns_to_drop,
    inplace=True
)

print("Silinen sutunlar:", columns_to_drop)
print("Yeni veri boyutu:", df.shape)

# Satir indekslerinin duzenlenmesi
df.reset_index(drop=True, inplace=True)

# Bagimsiz ve bagimli degiskenlerin ayrilmasi
X = df.drop(columns=["label"])
y = df["label"]

print("\nOZELLIK VE ETIKET AYRIMI")
print("-" * 50)

print("X boyutu:", X.shape)
print("y boyutu:", y.shape)
print("Ozellik sayisi:", X.shape[1])
print("Siniflar:", sorted(y.unique()))


from sklearn.model_selection import train_test_split

print("\n" + "=" * 50)
print("EGITIM VE TEST VERI AYRIMI")
print("=" * 50)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("X_train boyutu:", X_train.shape)
print("X_test boyutu:", X_test.shape)
print("y_train boyutu:", y_train.shape)
print("y_test boyutu:", y_test.shape)

print("\nEgitim sinif dagilimi:")
print(y_train.value_counts())

print("\nEgitim yuzdesel sinif dagilimi:")
print(y_train.value_counts(normalize=True) * 100)

print("\nTest sinif dagilimi:")
print(y_test.value_counts())

print("\nTest yuzdesel sinif dagilimi:")
print(y_test.value_counts(normalize=True) * 100)


from sklearn.preprocessing import StandardScaler

print("\n" + "=" * 50)
print("STANDARDIZASYON ISLEMI")
print("=" * 50)

# StandardScaler nesnesinin olusturulmasi
scaler = StandardScaler()

# Sadece egitim verisinden parametrelerin ogrenilmesi
X_train_scaled = scaler.fit_transform(X_train)

# Test verisine ayni donusumun uygulanmasi
X_test_scaled = scaler.transform(X_test)

print("Standardizasyon tamamlandi.")

print("\nStandardizasyon sonrasi boyutlar:")
print("X_train:", X_train_scaled.shape)
print("X_test:", X_test_scaled.shape)

# Egitim verisinin ortalama ve standart sapmasi
print("\nIlk 5 ozelligin ortalamalari:")
print(np.round(X_train_scaled.mean(axis=0)[:5], 6))

print("\nIlk 5 ozelligin standart sapmalari:")
print(np.round(X_train_scaled.std(axis=0)[:5], 6))

# Sayisal deger kontrolu
print("\nEgitim verisi sonlu mu?",
      np.isfinite(X_train_scaled).all())

print("Test verisi sonlu mu?",
      np.isfinite(X_test_scaled).all())


import joblib
import json

print("\n" + "=" * 50)
print("VERILERIN KAYDEDILMESI")
print("=" * 50)

PROCESSED_DIR = DATA_DIR / "processed"
PROCESSED_DIR.mkdir(exist_ok=True)

# PyTorch icin uygun veri tiplerine donusturme
X_train_scaled = X_train_scaled.astype(np.float32)
X_test_scaled = X_test_scaled.astype(np.float32)

y_train_array = y_train.to_numpy(dtype=np.int64)
y_test_array = y_test.to_numpy(dtype=np.int64)

# Sonlu deger kontrolu
assert np.isfinite(X_train_scaled).all()
assert np.isfinite(X_test_scaled).all()

# Egitim ve test verilerinin kaydedilmesi
np.save(
    PROCESSED_DIR / "X_train.npy",
    X_train_scaled
)

np.save(
    PROCESSED_DIR / "X_test.npy",
    X_test_scaled
)

np.save(
    PROCESSED_DIR / "y_train.npy",
    y_train_array
)

np.save(
    PROCESSED_DIR / "y_test.npy",
    y_test_array
)

# Standardizasyon nesnesinin kaydedilmesi
joblib.dump(
    scaler,
    PROCESSED_DIR / "scaler.pkl"
)

# Ozellik isimlerinin kaydedilmesi
with open(
    PROCESSED_DIR / "feature_names.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(X.columns.tolist(), file, indent=4)

print("\nKaydedilen dosyalar:")

for file in sorted(PROCESSED_DIR.iterdir()):
    size_mb = file.stat().st_size / (1024 * 1024)
    print(f"{file.name}: {size_mb:.2f} MB")

print("\nVERI ON ISLEME BASARIYLA TAMAMLANDI.")


import matplotlib.pyplot as plt

PLOTS_DIR = BASE_DIR / "plots"
PLOTS_DIR.mkdir(exist_ok=True)

# Grafik 1: Veri temizleme asamalari
stages = [
    "Original Dataset",
    "After NaN/Inf Removal",
    "After Duplicate Removal"
]

counts = [
    initial_count,
    before_duplicates,
    after_duplicates
]

plt.figure(figsize=(10, 6))

bars = plt.bar(
    stages,
    counts,
    color=["steelblue", "orange", "seagreen"]
)

plt.bar_label(bars, fmt="%d", padding=3)
plt.ylim(0, max(counts) * 1.15)

plt.title("Dataset Cleaning Stages")
plt.ylabel("Number of Records")
plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "data_cleaning_stages.png",
    dpi=300
)

plt.close()

# Grafik 2: Sinif dagilimi karsilastirmasi
original_labels = pd.read_csv(
    DATA_DIR / "combined_ddos_dataset.csv",
    usecols=["label"]
)["label"].value_counts()

cleaned_labels = y.value_counts()

positions = np.arange(2)
width = 0.35

plt.figure(figsize=(9, 6))

bars1 = plt.bar(
    positions - width / 2,
    [original_labels[0], original_labels[1]],
    width,
    label="Before Cleaning",
    color="steelblue"
)

bars2 = plt.bar(
    positions + width / 2,
    [cleaned_labels[0], cleaned_labels[1]],
    width,
    label="After Cleaning",
    color="seagreen"
)

plt.bar_label(bars1, padding=3)
plt.bar_label(bars2, padding=3)

plt.xticks(positions, ["Benign", "DDoS"])
plt.ylim(0, original_labels.max() * 1.15)
plt.title("Class Distribution Before and After Cleaning")
plt.ylabel("Number of Records")
plt.legend()
plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "class_distribution_comparison.png",
    dpi=300
)

plt.close()

# Grafik 3: Egitim ve test veri dagilimi
train_counts = y_train.value_counts()
test_counts = y_test.value_counts()

plt.figure(figsize=(9, 6))

bars1 = plt.bar(
    positions - width / 2,
    [train_counts[0], train_counts[1]],
    width,
    label="Training",
    color="steelblue"
)

bars2 = plt.bar(
    positions + width / 2,
    [test_counts[0], test_counts[1]],
    width,
    label="Testing",
    color="orange"
)

plt.bar_label(bars1, padding=3)
plt.bar_label(bars2, padding=3)

plt.xticks(positions, ["Benign", "DDoS"])
plt.ylim(0, train_counts.max() * 1.15)
plt.title("Training and Testing Class Distribution")
plt.ylabel("Number of Records")
plt.legend()
plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "train_test_distribution.png",
    dpi=300
)

plt.close()

print("\nTum veri on isleme grafikleri kaydedildi.")
