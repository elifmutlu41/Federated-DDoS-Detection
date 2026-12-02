
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
PLOTS_DIR = BASE_DIR / "plots"

files = {
    "Benign": "BenignTraffic3.pcap.csv",
    "DDoS ICMP": "DDoS-ICMP_Flood3.pcap.csv",
    "DDoS UDP": "DDoS-UDP_Flood18.pcap.csv"
}

print("=" * 60)
print("NUMBER FEATURE ANALYSIS")
print("=" * 60)

plt.figure(figsize=(10, 6))

for name, filename in files.items():

    df = pd.read_csv(
        DATA_DIR / filename,
        usecols=["Number"]
    )

    values = df["Number"].dropna()

    print(f"\n{name}")
    print("-" * 40)

    print(values.describe())

    print("\nUnique values:", values.nunique())

    print("\nMost frequent values:")
    print(values.value_counts().head(10))

    plt.hist(
        values,
        bins=50,
        alpha=0.5,
        density=True,
        label=name
    )

plt.title("Number Feature Distribution by Traffic Type")
plt.xlabel("Number")
plt.ylabel("Density")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "number_feature_distribution.png",
    dpi=300
)

plt.close()

print("\nFeature analysis completed.")
