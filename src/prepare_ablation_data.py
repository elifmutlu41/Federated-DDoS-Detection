
import numpy as np
import json

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"
TRAINING_DIR = PROCESSED_DIR / "training"

ABLATION_DIR = PROCESSED_DIR / "ablation"
ABLATION_DIR.mkdir(exist_ok=True)

# Ozellik isimlerinin okunmasi
with open(
    PROCESSED_DIR / "feature_names.json",
    encoding="utf-8"
) as file:
    feature_names = json.load(file)

# Number ozelliginin indeksinin bulunmasi
number_index = feature_names.index("Number")

print("=" * 60)
print("ABLATION DATA PREPARATION")
print("=" * 60)

print("Removed feature: Number")
print("Feature index:", number_index)

# Number ozelliginin cikarilmasi
for split in ["train", "val", "test"]:

    X = np.load(
        TRAINING_DIR / f"X_{split}.npy"
    )

    y = np.load(
        TRAINING_DIR / f"y_{split}.npy"
    )

    X_new = np.delete(
        X,
        number_index,
        axis=1
    )

    np.save(
        ABLATION_DIR / f"X_{split}.npy",
        X_new
    )

    np.save(
        ABLATION_DIR / f"y_{split}.npy",
        y
    )

    print(f"\n{split.upper()}")
    print("Original shape:", X.shape)
    print("New shape:", X_new.shape)
    print("Labels:", y.shape)

    assert np.isfinite(X_new).all()

# Yeni ozellik listesinin kaydedilmesi
new_features = [
    name for name in feature_names
    if name != "Number"
]

with open(
    ABLATION_DIR / "feature_names.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        new_features,
        file,
        indent=4
    )

print("\nOriginal feature count:", len(feature_names))
print("New feature count:", len(new_features))

print("\nABLATION DATA PREPARATION COMPLETED.")
