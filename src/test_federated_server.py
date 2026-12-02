
import torch
import numpy as np
import pandas as pd

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader

from federated_client import FederatedClient
from federated_server import FederatedServer


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = (
    BASE_DIR / "data" / "processed" / "federated"
)

RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

SEED = 42
NUM_CLIENTS = 5
BATCH_SIZE = 64
LEARNING_RATE = 0.001
LOCAL_EPOCHS = 1

torch.manual_seed(SEED)
np.random.seed(SEED)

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
print("FEDERATED SERVER INTEGRATION TEST")
print("=" * 65)

print("Partition: IID")
print("Number of clients:", NUM_CLIENTS)
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Local epochs:", LOCAL_EPOCHS)

# Istemcilerin olusturulmasi

clients = []

for client_id in range(1, NUM_CLIENTS + 1):

    indices = np.load(
        DATA_DIR
        / "clients"
        / "iid"
        / f"client_{client_id}_indices.npy"
    )

    client = FederatedClient(
        client_id=client_id,
        X_train=X_train,
        y_train=y_train,
        indices=indices,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        device="cpu",
        seed=SEED
    )

    clients.append(client)

assert sum(
    client.num_samples
    for client in clients
) == len(X_train)

# Merkezi sunucu

server = FederatedServer(
    clients=clients,
    val_loader=val_loader,
    input_size=36,
    device="cpu",
    seed=SEED
)

# Egitim oncesi global model

initial_weights = server.get_global_weights()

initial_metrics = server.evaluate_global_model()

print("\nINITIAL GLOBAL MODEL")

print(
    f"Initial Accuracy: "
    f"{initial_metrics['accuracy']:.8f}"
)

print(
    f"Initial F1: "
    f"{initial_metrics['f1']:.8f}"
)

# Ilk global tur

result = server.run_round(
    round_number=1,
    local_epochs=LOCAL_EPOCHS
)

# Global model agirliklarinin kontrolu

final_weights = server.get_global_weights()

weights_changed = any(
    not torch.equal(
        initial_weights[key],
        final_weights[key]
    )
    for key in initial_weights
)

assert weights_changed

assert all(
    torch.isfinite(tensor).all().item()
    for tensor in final_weights.values()
)

assert result["communication_bytes"] == 605520

assert len(server.history) == 1

assert server.best_round == 1

assert server.best_weights is not None

# Test sonuclarinin kaydedilmesi

pd.DataFrame(server.history).to_csv(
    RESULTS_DIR / "fedavg_integration_test.csv",
    index=False
)

print("\n" + "=" * 65)
print("INTEGRATION TEST SUMMARY")
print("=" * 65)

print("Client training: PASSED")
print("FedAvg aggregation: PASSED")
print("Global model evaluation: PASSED")
print("Global weights updated:", weights_changed)
print("Communication validation: PASSED")

print(
    f"Initial F1: "
    f"{initial_metrics['f1']:.8f}"
)

print(
    f"Final F1: "
    f"{result['val_f1']:.8f}"
)

print(
    f"F1 improvement: "
    f"{result['val_f1'] - initial_metrics['f1']:.8f}"
)

print(
    "Total communication:",
    server.total_communication_bytes,
    "bytes"
)

print("\nIntegration test results saved.")

print("FEDERATED SERVER TEST COMPLETED.")
