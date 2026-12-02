
import pandas as pd
import numpy as np
import joblib
import json

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

FEDERATED_DIR = DATA_DIR / "processed" / "federated"
FEDERATED_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42

print("=" * 65)
print("FEDERATED LEARNING DATA PREPARATION")
print("=" * 65)

# 1. Veri setinin yuklenmesi

df = pd.read_csv(
    DATA_DIR / "combined_ddos_dataset.csv"
)

initial_count = len(df)

print("\nOriginal dataset shape:", df.shape)

# 2. Eksik ve sonsuz degerlerin temizlenmesi

df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.dropna(inplace=True)

print("After missing value removal:", len(df))

# 3. Kullanilmayacak ozelliklerin cikarilmasi

columns_to_drop = ["Number", "Telnet", "SMTP"]

df.drop(columns=columns_to_drop, inplace=True)

feature_names = [
    col for col in df.columns
    if col != "label"
]

print("\nRemoved features:", columns_to_drop)
print("Remaining features:", len(feature_names))

# 4. Float32 donusumu

df[feature_names] = df[feature_names].astype(
    np.float32
)

df["label"] = df["label"].astype(np.int64)

# 5. Tekrar eden kayitlarin temizlenmesi

before_duplicates = len(df)

df.drop_duplicates(inplace=True)

print(
    "\nRemoved duplicate records:",
    before_duplicates - len(df)
)

# 6. Ayni ozelliklere sahip farkli etiketlerin kontrolu

conflict_mask = df.duplicated(
    subset=feature_names,
    keep=False
)

conflict_count = int(conflict_mask.sum())

df = df.loc[~conflict_mask].copy()

df.reset_index(drop=True, inplace=True)

print("Removed conflicting records:", conflict_count)
print("Cleaned dataset shape:", df.shape)

# 7. Ozellik ve etiket ayrimi

X = df[feature_names].to_numpy(dtype=np.float32)
y = df["label"].to_numpy(dtype=np.int64)

# 8. Egitim, dogrulama ve test ayrimi

X_train_full, X_test, y_train_full, y_test = (
    train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=SEED,
        stratify=y
    )
)

X_train, X_val, y_train, y_val = (
    train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.20,
        random_state=SEED,
        stratify=y_train_full
    )
)

# 9. Standardizasyon

scaler = StandardScaler()

X_train = scaler.fit_transform(
    X_train.astype(np.float64)
).astype(np.float32)

X_val = scaler.transform(
    X_val.astype(np.float64)
).astype(np.float32)

X_test = scaler.transform(
    X_test.astype(np.float64)
).astype(np.float32)

# 10. Veri ortusmesi kontrolu

def row_hashes(array):

    return pd.util.hash_pandas_object(
        pd.DataFrame(array),
        index=False
    ).to_numpy()


train_hash = row_hashes(X_train)
val_hash = row_hashes(X_val)
test_hash = row_hashes(X_test)

print("\nOVERLAP BEFORE FINAL CLEANING")

print(
    "Train - Validation:",
    len(np.intersect1d(train_hash, val_hash))
)

print(
    "Train - Test:",
    len(np.intersect1d(train_hash, test_hash))
)

print(
    "Validation - Test:",
    len(np.intersect1d(val_hash, test_hash))
)

# 11. Standardizasyon sonrasi olusan ortusmelerin
# giderilmesi

all_hashes = np.concatenate([
    train_hash, val_hash, test_hash
])

all_labels = np.concatenate([
    y_train, y_val, y_test
])

hash_df = pd.DataFrame({
    "hash": all_hashes,
    "label": all_labels
})

label_counts = hash_df.groupby("hash")["label"].nunique()

conflicting_hashes = label_counts[
    label_counts > 1
].index.to_numpy()

def clean_split(X, y, hashes, excluded):

    mask = ~np.isin(hashes, excluded)

    X = X[mask]
    y = y[mask]
    hashes = hashes[mask]

    _, indices = np.unique(
        hashes,
        return_index=True
    )

    indices = np.sort(indices)

    return X[indices], y[indices], hashes[indices]


X_train, y_train, train_hash = clean_split(
    X_train,
    y_train,
    train_hash,
    conflicting_hashes
)

X_val, y_val, val_hash = clean_split(
    X_val,
    y_val,
    val_hash,
    np.union1d(conflicting_hashes, train_hash)
)

X_test, y_test, test_hash = clean_split(
    X_test,
    y_test,
    test_hash,
    np.union1d(
        conflicting_hashes,
        np.union1d(train_hash, val_hash)
    )
)

# 12. Son kontroller

train_val_overlap = len(
    np.intersect1d(train_hash, val_hash)
)

train_test_overlap = len(
    np.intersect1d(train_hash, test_hash)
)

val_test_overlap = len(
    np.intersect1d(val_hash, test_hash)
)

print("\nFINAL OVERLAP CHECK")

print("Train - Validation:", train_val_overlap)
print("Train - Test:", train_test_overlap)
print("Validation - Test:", val_test_overlap)

assert train_val_overlap == 0
assert train_test_overlap == 0
assert val_test_overlap == 0

# 13. Nihai veri kumelerinin kaydedilmesi

datasets = {
    "X_train": X_train,
    "X_val": X_val,
    "X_test": X_test,
    "y_train": y_train,
    "y_val": y_val,
    "y_test": y_test
}

print("\nFINAL DATASET SHAPES")

for name, array in datasets.items():

    assert np.isfinite(array).all()

    np.save(
        FEDERATED_DIR / f"{name}.npy",
        array
    )

    print(f"{name}: {array.shape}")

joblib.dump(
    scaler,
    FEDERATED_DIR / "scaler.pkl"
)

with open(
    FEDERATED_DIR / "feature_names.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(feature_names, file, indent=4)

# 14. Sinif dagilimlari

print("\nCLASS DISTRIBUTIONS")

for name, labels in [
    ("Train", y_train),
    ("Validation", y_val),
    ("Test", y_test)
]:

    counts = np.bincount(labels, minlength=2)

    print(f"\n{name}")
    print("Benign:", counts[0])
    print("DDoS:", counts[1])
    print("Total:", len(labels))

    print(
        f"Benign ratio: "
        f"{counts[0] / len(labels) * 100:.2f}%"
    )

    print(
        f"DDoS ratio: "
        f"{counts[1] / len(labels) * 100:.2f}%"
    )

final_count = (
    len(y_train) +
    len(y_val) +
    len(y_test)
)

print("\nDATA PREPARATION SUMMARY")

print("Original records:", initial_count)
print("Final records:", final_count)
print("Removed records:", initial_count - final_count)
print("Feature count:", len(feature_names))

print("\nSaved directory:", FEDERATED_DIR)

print("\nFEDERATED DATA PREPARATION COMPLETED.")
