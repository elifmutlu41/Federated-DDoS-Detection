
import torch
import numpy as np
import pandas as pd
import random
import time

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader

from federated_client import FederatedClient
from federated_server import FederatedServer


# Proje klasorleri

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed" / "federated"

MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


# Deney parametreleri

SEED = 42
NUM_CLIENTS = 5
GLOBAL_ROUNDS = 30
LOCAL_EPOCHS = 3
BATCH_SIZE = 64
LEARNING_RATE = 0.001

PARTITION = "iid"

TARGET_F1 = 0.99

device = "cpu"

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# Egitim ve dogrulama verileri

X_train = np.load(DATA_DIR / "X_train.npy")
y_train = np.load(DATA_DIR / "y_train.npy")

X_val = np.load(DATA_DIR / "X_val.npy")
y_val = np.load(DATA_DIR / "y_val.npy")


val_dataset = TensorDataset(
    torch.from_numpy(X_val).float(),
    torch.from_numpy(y_val).long()
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


print("=" * 65)
print("FEDAVG - IID TRAINING")
print("=" * 65)

print("Device:", device)
print("Partition:", PARTITION)
print("Number of clients:", NUM_CLIENTS)
print("Global rounds:", GLOBAL_ROUNDS)
print("Local epochs:", LOCAL_EPOCHS)
print("Batch size:", BATCH_SIZE)
print("Learning rate:", LEARNING_RATE)
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Feature count:", X_train.shape[1])


# Istemcilerin olusturulmasi

clients = []

for client_id in range(1, NUM_CLIENTS + 1):

    indices = np.load(
        DATA_DIR
        / "clients"
        / PARTITION
        / f"client_{client_id}_indices.npy"
    )

    client = FederatedClient(
        client_id=client_id,
        X_train=X_train,
        y_train=y_train,
        indices=indices,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        device=device,
        seed=SEED
    )

    clients.append(client)

    info = client.get_client_info()

    print(f"\nClient {client_id}")
    print("Total samples:", info["total_samples"])
    print("Benign:", info["benign"])
    print("DDoS:", info["ddos"])


assert sum(
    client.num_samples
    for client in clients
) == len(X_train)


# Merkezi sunucunun olusturulmasi

server = FederatedServer(
    clients=clients,
    val_loader=val_loader,
    input_size=X_train.shape[1],
    device=device,
    seed=SEED,
    checkpoint_path=MODELS_DIR / "fedavg_iid_best.pt"
)


# Egitim oncesi global model

initial_metrics = server.evaluate_global_model()

print("\nINITIAL GLOBAL MODEL")

print(
    f"Initial Accuracy: "
    f"{initial_metrics['accuracy']:.8f}"
)

print(
    f"Initial Macro F1: "
    f"{initial_metrics['f1']:.8f}"
)

pd.DataFrame([initial_metrics]).to_csv(
    RESULTS_DIR / "fedavg_iid_initial_metrics.csv",
    index=False
)


# Hedef performansa ulasilan tur

target_round = None
target_communication_bytes = None

print("\nFEDERATED TRAINING STARTED...")

total_start = time.perf_counter()


# Global egitim dongusu

for round_number in range(1, GLOBAL_ROUNDS + 1):

    round_metrics = server.run_round(
        round_number=round_number,
        local_epochs=LOCAL_EPOCHS
    )

    # Hedef Macro F1 degerine ilk ulasilan tur

    if (
        target_round is None
        and round_metrics["val_f1"] >= TARGET_F1
    ):

        target_round = round_number

        target_communication_bytes = (
            server.total_communication_bytes
        )

        print(
            f"\nTarget F1 reached at round "
            f"{target_round}"
        )

    # Her tur sonunda sonuclari kaydet

    pd.DataFrame(server.history).to_csv(
        RESULTS_DIR / "fedavg_iid_history.csv",
        index=False
    )

    elapsed_time = time.perf_counter() - total_start

    print(
        f"\nProgress: "
        f"{round_number}/{GLOBAL_ROUNDS}"
    )

    print(
        f"Elapsed time: "
        f"{elapsed_time / 60:.2f} minutes"
    )


total_time = time.perf_counter() - total_start


# Son global modelin kaydedilmesi

torch.save(
    server.get_global_weights(),
    MODELS_DIR / "fedavg_iid_final.pt"
)


# Model parametre sayisi

parameter_count = sum(
    parameter.numel()
    for parameter in server.global_model.parameters()
)


# Iletisim maliyeti

communication_bytes = (
    server.total_communication_bytes
)

communication_mib = (
    communication_bytes / (1024 ** 2)
)


# Deney ozeti

summary = pd.DataFrame([{

    "method": "FedAvg",
    "partition": PARTITION,

    "seed": SEED,
    "num_clients": NUM_CLIENTS,
    "feature_count": X_train.shape[1],
    "parameter_count": parameter_count,

    "global_rounds": GLOBAL_ROUNDS,
    "local_epochs": LOCAL_EPOCHS,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,

    "initial_accuracy": initial_metrics["accuracy"],
    "initial_f1": initial_metrics["f1"],

    "best_round": server.best_round,
    "best_val_f1": server.best_f1,

    "final_val_accuracy":
        server.history[-1]["val_accuracy"],

    "final_val_f1":
        server.history[-1]["val_f1"],

    "target_f1": TARGET_F1,
    "target_round": target_round,

    "target_communication_bytes":
        target_communication_bytes,

    "training_time_seconds":
        server.total_training_time,

    "total_time_seconds": total_time,

    "communication_bytes": communication_bytes,
    "communication_mib": communication_mib,

    "total_sample_visits":
        len(X_train) * GLOBAL_ROUNDS * LOCAL_EPOCHS

}])


summary.to_csv(
    RESULTS_DIR / "fedavg_iid_training_summary.csv",
    index=False
)


# Terminal deney sonuclari

print("\n" + "=" * 65)
print("FEDAVG IID TRAINING SUMMARY")
print("=" * 65)

print("Global rounds:", GLOBAL_ROUNDS)
print("Local epochs:", LOCAL_EPOCHS)
print("Number of clients:", NUM_CLIENTS)

print("Best round:", server.best_round)

print(
    f"Best validation F1: "
    f"{server.best_f1:.8f}"
)

print(
    f"Final validation Accuracy: "
    f"{server.history[-1]['val_accuracy']:.8f}"
)

print(
    f"Final validation F1: "
    f"{server.history[-1]['val_f1']:.8f}"
)

print("Target F1:", TARGET_F1)
print("Target reached at round:", target_round)

print(
    "Communication to target:",
    target_communication_bytes,
    "bytes"
)

print(
    f"Local training time: "
    f"{server.total_training_time:.2f} seconds"
)

print(
    f"Total training process time: "
    f"{total_time:.2f} seconds"
)

print(
    f"Total time: "
    f"{total_time / 60:.2f} minutes"
)

print(
    "Total communication:",
    communication_bytes,
    "bytes"
)

print(
    f"Total communication: "
    f"{communication_mib:.4f} MiB"
)

print("Model parameter count:", parameter_count)

print("\nBest and final models saved.")
print("Training history saved.")
print("Training summary saved.")

print("\nFEDAVG IID TRAINING COMPLETED.")
