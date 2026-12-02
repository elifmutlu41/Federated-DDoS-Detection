
import time
import random
import torch
import numpy as np
import pandas as pd

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader

from federated_client import FederatedClient
from federated_server import FederatedServer


# CPU kullanimini sinirlandirma

torch.set_num_threads(2)
torch.set_num_interop_threads(1)


# Egitim parametreleri

SEED = 42
NUM_CLIENTS = 5
GLOBAL_ROUNDS = 16
LOCAL_EPOCHS = 3
BATCH_SIZE = 64
LEARNING_RATE = 0.001

PARTITION = "noniid"
TARGET_F1 = 0.99
COOLDOWN_SECONDS = 10

DEVICE = "cpu"


# Tekrarlanabilirlik

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# Proje klasorleri

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed" / "federated"

CLIENTS_DIR = DATA_DIR / "clients" / PARTITION

MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


# Egitim ve dogrulama verilerinin yuklenmesi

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
print("FEDAVG NON-IID TRAINING")
print("=" * 65)

print("Device:", DEVICE)
print("CPU threads:", torch.get_num_threads())
print("Partition:", PARTITION)
print("Number of clients:", NUM_CLIENTS)
print("Global rounds:", GLOBAL_ROUNDS)
print("Local epochs:", LOCAL_EPOCHS)
print("Batch size:", BATCH_SIZE)
print("Learning rate:", LEARNING_RATE)

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Feature count:", X_train.shape[1])


# Non-IID istemcilerin olusturulmasi

clients = []

print("\nCLIENT DISTRIBUTION")
print("-" * 65)

for client_id in range(1, NUM_CLIENTS + 1):

    indices = np.load(
        CLIENTS_DIR / f"client_{client_id}_indices.npy"
    )

    client = FederatedClient(
        client_id=client_id,
        X_train=X_train,
        y_train=y_train,
        indices=indices,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        device=DEVICE,
        seed=SEED
    )

    clients.append(client)

    info = client.get_client_info()

    print(
        f"Client {client_id} | "
        f"Total: {info['total_samples']} | "
        f"Benign: {info['benign']} | "
        f"DDoS: {info['ddos']}"
    )


# Sunucunun olusturulmasi

server = FederatedServer(
    clients=clients,
    val_loader=val_loader,
    input_size=X_train.shape[1],
    device=DEVICE,
    seed=SEED,
    checkpoint_path=MODELS_DIR / "fedavg_noniid_best.pt"
)


# Baslangic modelinin degerlendirilmesi

initial_metrics = server.evaluate_global_model()

pd.DataFrame([initial_metrics]).to_csv(
    RESULTS_DIR / "fedavg_noniid_initial_metrics.csv",
    index=False
)

print("\nINITIAL GLOBAL MODEL")

print(
    f"Initial Accuracy: "
    f"{initial_metrics['accuracy']:.8f}"
)

print(
    f"Initial Macro F1: "
    f"{initial_metrics['f1']:.8f}"
)


# Hedef performans takibi

target_round = None
target_communication_bytes = None

cooldown_time = 0.0

start_time = time.perf_counter()


# Global egitim dongusu

try:

    for round_number in range(1, GLOBAL_ROUNDS + 1):

        metrics = server.run_round(
            round_number=round_number,
            local_epochs=LOCAL_EPOCHS
        )

        # Her turdan sonra sonuclari kaydet

        pd.DataFrame(server.history).to_csv(
            RESULTS_DIR / "fedavg_noniid_history.csv",
            index=False
        )

        # Hedef F1 degerinin kontrol edilmesi

        if (
            target_round is None
            and metrics["val_f1"] >= TARGET_F1
        ):

            target_round = round_number

            target_communication_bytes = int(
                metrics["cumulative_communication_bytes"]
            )

            print(
                f"\nTarget F1 reached at round "
                f"{target_round}"
            )

        print(
            f"\nProgress: "
            f"{round_number}/{GLOBAL_ROUNDS}"
        )

        # Bilgisayarin sogumasi icin bekleme

        if round_number < GLOBAL_ROUNDS:

            print(
                f"Cooling break: "
                f"{COOLDOWN_SECONDS} seconds..."
            )

            cooldown_start = time.perf_counter()

            time.sleep(COOLDOWN_SECONDS)

            cooldown_time += (
                time.perf_counter() - cooldown_start
            )

except KeyboardInterrupt:

    print("\nTraining interrupted by user.")
    print("Completed round history is preserved.")


# Tamamlanan turlarin kontrol edilmesi

history = pd.DataFrame(server.history)

if history.empty:

    print("No completed rounds.")
    raise SystemExit(0)


completed_rounds = len(history)

training_time = history["training_time"].sum()

total_round_time = history["round_time"].sum()

wall_time = time.perf_counter() - start_time

communication_bytes = int(
    history["communication_bytes"].sum()
)

communication_mib = (
    communication_bytes / (1024 ** 2)
)

parameter_count = sum(
    p.numel() for p in server.global_model.parameters()
)


# Son modelin kaydedilmesi

if completed_rounds == GLOBAL_ROUNDS:

    torch.save(
        server.get_global_weights(),
        MODELS_DIR / "fedavg_noniid_final.pt"
    )


# Egitim ozetinin kaydedilmesi

summary = pd.DataFrame([{

    "method": "FedAvg",
    "partition": PARTITION,
    "seed": SEED,

    "num_clients": NUM_CLIENTS,
    "feature_count": X_train.shape[1],
    "parameter_count": parameter_count,

    "planned_rounds": GLOBAL_ROUNDS,
    "global_rounds": completed_rounds,

    "local_epochs": LOCAL_EPOCHS,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,

    "initial_accuracy": initial_metrics["accuracy"],
    "initial_f1": initial_metrics["f1"],

    "best_round": server.best_round,
    "best_val_f1": server.best_f1,

    "final_val_accuracy": history.iloc[-1]["val_accuracy"],
    "final_val_f1": history.iloc[-1]["val_f1"],

    "target_f1": TARGET_F1,
    "target_round": target_round,

    "target_communication_bytes":
        target_communication_bytes,

    "training_time_seconds": training_time,
    "total_time_seconds": total_round_time,

    "wall_time_seconds": wall_time,
    "cooldown_time_seconds": cooldown_time,

    "communication_bytes": communication_bytes,
    "communication_mib": communication_mib,

    "total_sample_visits":
        len(X_train) * LOCAL_EPOCHS * completed_rounds,

    "cpu_threads": torch.get_num_threads(),

    "training_interrupted":
        completed_rounds < GLOBAL_ROUNDS

}])

summary.to_csv(
    RESULTS_DIR / "fedavg_noniid_training_summary.csv",
    index=False
)


# Terminal egitim ozeti

print("\n" + "=" * 65)
print("FEDAVG NON-IID TRAINING SUMMARY")
print("=" * 65)

print("Completed rounds:", completed_rounds)
print("Best round:", server.best_round)
print(f"Best validation F1: {server.best_f1:.8f}")

print("Target F1 reached at round:", target_round)

print(f"Training time: {training_time:.2f}s")

print(f"Completed rounds time: {total_round_time:.2f}s")

print(f"Cooling time: {cooldown_time:.2f}s")

print(f"Wall time: {wall_time:.2f}s")

print("Communication bytes:", communication_bytes)

print(f"Communication MiB: {communication_mib:.4f}")

print("\nTraining history saved.")
print("Training summary saved.")
print("Best global model saved.")

if completed_rounds == GLOBAL_ROUNDS:

    print("\nFEDAVG NON-IID TRAINING COMPLETED.")

else:

    print("\nFEDAVG NON-IID TRAINING STOPPED EARLY.")
