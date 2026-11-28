
import pandas as pd
from pathlib import Path

# Veri klasorunun konumu
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Veri setlerinin okunmasi
benign = pd.read_csv(DATA_DIR / "BenignTraffic3.pcap.csv")
ddos_icmp = pd.read_csv(DATA_DIR / "DDoS-ICMP_Flood3.pcap.csv")
ddos_udp = pd.read_csv(DATA_DIR / "DDoS-UDP_Flood18.pcap.csv")

# Veri setlerinin boyutlari
print("VERI SETI ANALIZI")
print("-" * 50)

print("Benign Traffic:", benign.shape)
print("DDoS ICMP Flood:", ddos_icmp.shape)
print("DDoS UDP Flood:", ddos_udp.shape)

# Toplam kayit sayisi
total = len(benign) + len(ddos_icmp) + len(ddos_udp)

print("-" * 50)
print("Toplam kayit sayisi:", total)

# Sutun isimlerinin incelenmesi
print("\nSUTUN ISIMLERI:")

for i, column in enumerate(benign.columns, start=1):
    print(i, column)

# Sutun yapilarinin karsilastirilmasi
print("\nSUTUN UYUMLULUGU:")

print("Benign - ICMP:", benign.columns.equals(ddos_icmp.columns))
print("Benign - UDP:", benign.columns.equals(ddos_udp.columns))


import numpy as np

datasets = {
    "Benign": benign,
    "DDoS ICMP": ddos_icmp,
    "DDoS UDP": ddos_udp
}

print("\n" + "=" * 50)
print("VERI KALITESI ANALIZI")
print("=" * 50)

for name, df in datasets.items():

    print("\nVeri seti:", name)
    print("-" * 40)

    # Eksik deger kontrolu
    missing = df.isnull().sum().sum()
    print("Eksik deger sayisi:", missing)

    # Sonsuz deger kontrolu
    numeric_df = df.select_dtypes(include=[np.number])
    infinite = np.isinf(numeric_df).sum().sum()
    print("Sonsuz deger sayisi:", infinite)

    # Tekrar eden kayitlar
    duplicates = df.duplicated().sum()
    print("Tekrar eden kayit sayisi:", duplicates)

    # Tekrar eden kayit orani
    duplicate_ratio = duplicates / len(df) * 100
    print(f"Tekrar eden kayit orani: %{duplicate_ratio:.2f}")

    # Sabit degerli sutunlar
    constant_columns = df.columns[
        df.nunique(dropna=False) == 1
    ].tolist()

    print("Sabit sutun sayisi:", len(constant_columns))
    print("Sabit sutunlar:", constant_columns)

    # Veri tipleri
    print("\nVeri tipleri:")
    print(df.dtypes.value_counts())

print("\n" + "=" * 50)
print("SINIF DAGILIMI")
print("=" * 50)

benign_count = len(benign)
ddos_count = len(ddos_icmp) + len(ddos_udp)

print("Benign kayit sayisi:", benign_count)
print("DDoS kayit sayisi:", ddos_count)

print(f"Benign orani: %{benign_count / total * 100:.2f}")
print(f"DDoS orani: %{ddos_count / total * 100:.2f}")
print(f"Dengesizlik orani: {ddos_count / benign_count:.2f}")



# Veri setlerinin etiketlenmesi
benign["label"] = 0
ddos_icmp["label"] = 1
ddos_udp["label"] = 1

# Veri setlerinin birlestirilmesi
combined_df = pd.concat(
    [benign, ddos_icmp, ddos_udp],
    ignore_index=True
)

print("\n" + "=" * 50)
print("BIRLESTIRILMIS VERI SETI")
print("=" * 50)

print("Veri seti boyutu:", combined_df.shape)

print("\nEtiket dagilimi:")
print(combined_df["label"].value_counts())

# Birlesik veri setinde sabit sutun kontrolu
constant_columns = combined_df.columns[
    combined_df.nunique(dropna=False) == 1
].tolist()

print("\nGenel sabit sutunlar:", constant_columns)

# Birlesik veri setinde tekrar kontrolu
print(
    "Toplam tekrar eden kayit:",
    combined_df.duplicated().sum()
)

# Birlesik veri setinin kaydedilmesi
output_path = DATA_DIR / "combined_ddos_dataset.csv"

combined_df.to_csv(output_path, index=False)

print("\nVeri seti kaydedildi:")
print(output_path)



import matplotlib.pyplot as plt

PLOTS_DIR = BASE_DIR / "plots"
PLOTS_DIR.mkdir(exist_ok=True)

# GRAFIK 1: Trafik turlerinin dagilimi
names = ["Benign", "DDoS ICMP", "DDoS UDP"]

counts = [
    len(benign),
    len(ddos_icmp),
    len(ddos_udp)
]

plt.figure(figsize=(9, 6))

bars = plt.bar(
    names,
    counts,
    color=["seagreen", "orange", "tomato"]
)

plt.bar_label(bars, padding=3)

plt.title("CICIoT2023 Traffic Distribution")
plt.xlabel("Traffic Type")
plt.ylabel("Number of Records")
plt.ylim(0, max(counts) * 1.15)

plt.tight_layout()
plt.savefig(
    PLOTS_DIR / "traffic_distribution.png",
    dpi=300
)
plt.close()


# GRAFIK 2: Ikili sinif dagilimi
plt.figure(figsize=(8, 6))

plt.pie(
    [benign_count, ddos_count],
    labels=["Benign", "DDoS"],
    autopct="%1.2f%%",
    colors=["seagreen", "tomato"],
    startangle=90,
    explode=[0.03, 0.03]
)

plt.title("Binary Class Distribution")

plt.tight_layout()
plt.savefig(
    PLOTS_DIR / "binary_class_distribution.png",
    dpi=300
)
plt.close()


# GRAFIK 3: Tekrar eden kayit oranlari
duplicate_ratios = [
    df.drop(columns="label").duplicated().mean() * 100
    for df in datasets.values()
]

plt.figure(figsize=(9, 6))

bars = plt.bar(
    names,
    duplicate_ratios,
    color=["seagreen", "orange", "tomato"]
)

plt.bar_label(
    bars,
    fmt="%.2f%%",
    padding=3
)

plt.title("Duplicate Record Ratios")
plt.xlabel("Traffic Type")
plt.ylabel("Duplicate Ratio (%)")
plt.ylim(0, 60)

plt.tight_layout()
plt.savefig(
    PLOTS_DIR / "duplicate_ratios.png",
    dpi=300
)
plt.close()

print("\nTum analiz grafikleri kaydedildi.")
