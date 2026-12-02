
import torch
import numpy as np

from pathlib import Path

from model import DDoSClassifier
from federated_client import FederatedClient


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = (
    BASE_DIR / "data" / "processed" / "federated"
)

torch.manual_seed(42)

# Egitim verilerinin yuklenmesi

X_train = np.load(DATA_DIR / "X_train.npy")
y_train = np.load(DATA_DIR / "y_train.npy")

# Global modelin olusturulmasi

global_model = DDoSClassifier(input_size=36)

global_weights = global_model.state_dict()

print("=" * 65)
print("FEDERATED CLIENT TEST")
print("=" * 65)

clients = []

# Bes IID istemcinin olusturulmasi

for client_id in range(1, 6):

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
        batch_size=64,
        learning_rate=0.001,
        device="cpu"
    )

    clients.append(client)

    info = client.get_client_info()

    print(f"\nClient {client_id}")

    print("Total samples:", info["total_samples"])
    print("Benign:", info["benign"])
    print("DDoS:", info["ddos"])
    print("Features:", info["feature_count"])

# Toplam kayit sayisinin kontrolu

total_samples = sum(
    client.num_samples for client in clients
)

assert total_samples == len(X_train)

print("\nTotal client samples:", total_samples)

# Birinci istemcide yerel egitim testi

print("\n" + "=" * 65)
print("CLIENT 1 - LOCAL TRAINING TEST")
print("=" * 65)

result = clients[0].local_train(
    global_weights=global_weights,
    local_epochs=1,
    round_number=1
)

print("Client ID:", result["client_id"])

print("Training samples:", result["num_samples"])

print(f"Training loss: {result['train_loss']:.8f}")

print(
    f"Training accuracy: "
    f"{result['train_accuracy']:.8f}"
)

print(
    f"Training time: "
    f"{result['training_time']:.4f} seconds"
)

# Model agirliklarinin kontrolu

local_weights = result["weights"]

assert local_weights.keys() == global_weights.keys()

for key in global_weights:

    assert (
        local_weights[key].shape
        == global_weights[key].shape
    )

    assert torch.isfinite(
        local_weights[key]
    ).all()

weights_changed = any(
    not torch.equal(
        global_weights[key],
        local_weights[key]
    )
    for key in global_weights
)

assert weights_changed

print("\nModel weight validation: PASSED")

print("Model weights updated:", weights_changed)

print("Number of weight tensors:", len(local_weights))

parameter_count = sum(
    value.numel()
    for value in local_weights.values()
)

model_size = sum(
    value.numel() * value.element_size()
    for value in local_weights.values()
)

print("Model parameter count:", parameter_count)
print("Model size:", model_size, "bytes")

print("\nFEDERATED CLIENT TEST COMPLETED.")
