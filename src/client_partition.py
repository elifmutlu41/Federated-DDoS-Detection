
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

FEDERATED_DIR = (
    BASE_DIR / "data" / "processed" / "federated"
)

CLIENTS_DIR = FEDERATED_DIR / "clients"
RESULTS_DIR = BASE_DIR / "results"
PLOTS_DIR = BASE_DIR / "plots"

CLIENTS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)
PLOTS_DIR.mkdir(exist_ok=True)

# Deney parametreleri

NUM_CLIENTS = 5
SEED = 42
ALPHA = 0.5

# Egitim verilerinin yuklenmesi

X_train = np.load(FEDERATED_DIR / "X_train.npy")
y_train = np.load(FEDERATED_DIR / "y_train.npy")

print("=" * 65)
print("FEDERATED LEARNING CLIENT PARTITION")
print("=" * 65)

print("Number of clients:", NUM_CLIENTS)
print("Training samples:", len(y_train))
print("Feature count:", X_train.shape[1])
print("Dirichlet alpha:", ALPHA)


# 1. IID veri dagilimi

def create_iid_partition(labels, num_clients):

    rng = np.random.default_rng(SEED)

    clients = [[] for _ in range(num_clients)]

    for label in np.unique(labels):

        indices = np.where(labels == label)[0]

        rng.shuffle(indices)

        splits = np.array_split(
            indices,
            num_clients
        )

        for i, split in enumerate(splits):

            clients[i].extend(split.tolist())

    for client in clients:

        rng.shuffle(client)

    return [
        np.array(client, dtype=np.int64)
        for client in clients
    ]


# 2. Non-IID veri dagilimi

def create_noniid_partition(
    labels,
    num_clients,
    alpha,
    min_size=1000
):

    rng = np.random.default_rng(SEED)

    for attempt in range(1000):

        clients = [
            [] for _ in range(num_clients)
        ]

        for label in np.unique(labels):

            indices = np.where(
                labels == label
            )[0]

            rng.shuffle(indices)

            proportions = rng.dirichlet(
                np.full(num_clients, alpha)
            )

            counts = rng.multinomial(
                len(indices),
                proportions
            )

            split_points = np.cumsum(counts)[:-1]

            splits = np.split(
                indices,
                split_points
            )

            for i, split in enumerate(splits):

                clients[i].extend(
                    split.tolist()
                )

        if min(map(len, clients)) >= min_size:

            for client in clients:

                rng.shuffle(client)

            return [
                np.array(client, dtype=np.int64)
                for client in clients
            ]

    raise RuntimeError(
        "Suitable Non-IID partition not found."
    )


iid_clients = create_iid_partition(
    y_train,
    NUM_CLIENTS
)

noniid_clients = create_noniid_partition(
    y_train,
    NUM_CLIENTS,
    ALPHA
)


# 3. Veri dagiliminin kontrol edilmesi

def validate_partition(clients):

    all_indices = np.concatenate(clients)

    assert len(all_indices) == len(y_train)

    assert len(np.unique(all_indices)) == len(y_train)

    assert np.array_equal(
        np.sort(all_indices),
        np.arange(len(y_train))
    )

    print("Partition validation: PASSED")


print("\nIID VALIDATION")
validate_partition(iid_clients)

print("\nNON-IID VALIDATION")
validate_partition(noniid_clients)


# 4. Istemci verilerinin kaydedilmesi

def save_clients(clients, partition_type):

    partition_dir = CLIENTS_DIR / partition_type

    partition_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    records = []

    print("\n" + "=" * 60)
    print(partition_type.upper())
    print("=" * 60)

    for i, indices in enumerate(clients):

        labels = y_train[indices]

        counts = np.bincount(
            labels,
            minlength=2
        )

        total = len(indices)

        np.save(
            partition_dir / f"client_{i+1}_indices.npy",
            indices
        )

        record = {
            "partition": partition_type,
            "client": i + 1,
            "benign": int(counts[0]),
            "ddos": int(counts[1]),
            "total": total,
            "benign_ratio": counts[0] / total * 100,
            "ddos_ratio": counts[1] / total * 100
        }

        records.append(record)

        print(f"\nClient {i+1}")
        print("Total samples:", total)
        print("Benign:", counts[0])
        print("DDoS:", counts[1])

        print(
            f"Benign ratio: "
            f"{record['benign_ratio']:.2f}%"
        )

        print(
            f"DDoS ratio: "
            f"{record['ddos_ratio']:.2f}%"
        )

    return pd.DataFrame(records)


iid_df = save_clients(
    iid_clients,
    "iid"
)

noniid_df = save_clients(
    noniid_clients,
    "noniid"
)

summary = pd.concat(
    [iid_df, noniid_df],
    ignore_index=True
)

summary.to_csv(
    RESULTS_DIR / "client_distribution.csv",
    index=False
)


# 5. Sinif dagilimi grafiklerinin olusturulmasi

def plot_distribution(df, title, filename):

    clients = [
        f"Client {i}"
        for i in df["client"]
    ]

    plt.figure(figsize=(10, 6))

    plt.bar(
        clients,
        df["benign"],
        color="steelblue",
        label="Benign"
    )

    plt.bar(
        clients,
        df["ddos"],
        bottom=df["benign"],
        color="orange",
        label="DDoS"
    )

    for i, total in enumerate(df["total"]):

        plt.text(
            i,
            total,
            str(total),
            ha="center",
            va="bottom"
        )

    plt.title(title)
    plt.xlabel("Federated Clients")
    plt.ylabel("Number of Samples")

    plt.ylim(
        0,
        df["total"].max() * 1.15
    )

    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / filename,
        dpi=300
    )

    plt.close()


plot_distribution(
    iid_df,
    "IID Client Data Distribution",
    "iid_client_distribution.png"
)

plot_distribution(
    noniid_df,
    "Non-IID Client Data Distribution",
    "noniid_client_distribution.png"
)


# 6. Yuzdesel dagilim karsilastirmasi

fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 6),
    sharey=True
)

for ax, df, title in [
    (axes[0], iid_df, "IID Distribution"),
    (axes[1], noniid_df, "Non-IID Distribution")
]:

    clients = [
        f"C{i}"
        for i in df["client"]
    ]

    ax.bar(
        clients,
        df["benign_ratio"],
        color="steelblue",
        label="Benign"
    )

    ax.bar(
        clients,
        df["ddos_ratio"],
        bottom=df["benign_ratio"],
        color="orange",
        label="DDoS"
    )

    ax.set_title(title)
    ax.set_xlabel("Clients")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

axes[0].set_ylabel("Class Ratio (%)")

fig.suptitle(
    "IID vs Non-IID Client Distribution"
)

plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "iid_noniid_comparison.png",
    dpi=300
)

plt.close()

print("\n" + "=" * 60)
print("PARTITION SUMMARY")
print("=" * 60)

print(summary.to_string(index=False))

print("\nClient indices saved.")
print("Distribution results saved.")
print("Distribution graphs saved.")

print("\nCLIENT PARTITION COMPLETED.")
