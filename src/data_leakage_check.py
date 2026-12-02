
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json

from pathlib import Path
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score

BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"
TRAINING_DIR = PROCESSED_DIR / "training"

RESULTS_DIR = BASE_DIR / "results"
PLOTS_DIR = BASE_DIR / "plots"

RESULTS_DIR.mkdir(exist_ok=True)
PLOTS_DIR.mkdir(exist_ok=True)

# Veri kumelerinin yuklenmesi
X_train = np.load(TRAINING_DIR / "X_train.npy")
X_val = np.load(TRAINING_DIR / "X_val.npy")
X_test = np.load(TRAINING_DIR / "X_test.npy")

y_train = np.load(TRAINING_DIR / "y_train.npy")
y_val = np.load(TRAINING_DIR / "y_val.npy")

with open(
    PROCESSED_DIR / "feature_names.json",
    encoding="utf-8"
) as file:
    feature_names = json.load(file)

print("=" * 60)
print("DATA LEAKAGE CHECK")
print("=" * 60)

# 1. Veri kumeleri arasindaki ayni kayitlar
def row_hashes(X):

    df = pd.DataFrame(X)

    return pd.util.hash_pandas_object(
        df,
        index=False
    ).to_numpy()


train_hashes = row_hashes(X_train)
val_hashes = row_hashes(X_val)
test_hashes = row_hashes(X_test)

train_val_overlap = np.intersect1d(
    train_hashes, val_hashes
).size

train_test_overlap = np.intersect1d(
    train_hashes, test_hashes
).size

val_test_overlap = np.intersect1d(
    val_hashes, test_hashes
).size

print("\n1. DATASET OVERLAP")

print("Train - Validation:", train_val_overlap)
print("Train - Test:", train_test_overlap)
print("Validation - Test:", val_test_overlap)

# 2. Ozelliklerin etiket ile korelasyonu
train_df = pd.DataFrame(
    X_train,
    columns=feature_names
)

train_df["label"] = y_train

correlations = (
    train_df.corr()["label"]
    .drop("label")
    .abs()
    .sort_values(ascending=False)
)

print("\n2. TOP 10 FEATURE CORRELATIONS")
print(correlations.head(10))

correlations.to_csv(
    RESULTS_DIR / "feature_correlations.csv",
    header=["absolute_correlation"]
)

# Korelasyon grafigi
top_features = correlations.head(10)

plt.figure(figsize=(10, 6))

top_features.sort_values().plot(
    kind="barh",
    color="steelblue"
)

plt.title("Top 10 Feature Correlations with Label")
plt.xlabel("Absolute Correlation")
plt.ylabel("Feature")
plt.xlim(0, 1)
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "feature_label_correlation.png",
    dpi=300
)

plt.close()

# 3. Tek ozellik ile siniflandirma
print("\n3. SINGLE FEATURE CLASSIFICATION")

feature_results = []

for i, name in enumerate(feature_names):

    classifier = DecisionTreeClassifier(
        max_depth=1,
        random_state=42
    )

    classifier.fit(
        X_train[:, i:i+1],
        y_train
    )

    predictions = classifier.predict(
        X_val[:, i:i+1]
    )

    accuracy = accuracy_score(
        y_val,
        predictions
    )

    f1 = f1_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    feature_results.append({
        "feature": name,
        "accuracy": accuracy,
        "macro_f1": f1
    })

feature_results = pd.DataFrame(
    feature_results
).sort_values(
    "macro_f1",
    ascending=False
)

print(
    feature_results.head(10).to_string(
        index=False
    )
)

feature_results.to_csv(
    RESULTS_DIR / "single_feature_results.csv",
    index=False
)

# Tek ozellik performans grafigi
top_results = feature_results.head(10)

plt.figure(figsize=(10, 6))

plt.barh(
    top_results["feature"],
    top_results["macro_f1"] * 100,
    color="seagreen"
)

plt.gca().invert_yaxis()

plt.title("Single Feature Classification Performance")
plt.xlabel("Macro F1-Score (%)")
plt.xlim(0, 100)
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "single_feature_performance.png",
    dpi=300
)

plt.close()

# Ortusme sonuclarinin kaydedilmesi
pd.DataFrame([{
    "train_val_overlap": train_val_overlap,
    "train_test_overlap": train_test_overlap,
    "val_test_overlap": val_test_overlap
}]).to_csv(
    RESULTS_DIR / "data_leakage_results.csv",
    index=False
)

print("\nTum kontrol sonuclari kaydedildi.")
print("DATA LEAKAGE CHECK COMPLETED.")
