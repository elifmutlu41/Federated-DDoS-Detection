
import torch

from model import DDoSClassifier

from fedavg import (
    federated_averaging,
    calculate_client_contributions,
    calculate_communication_cost
)


print("=" * 65)
print("FEDAVG AGGREGATION TEST")
print("=" * 65)

# Ornek istemci sonuclari

client_results = [

    {
        "client_id": 1,
        "num_samples": 100,
        "weights": {
            "weight": torch.tensor([2.0, 4.0])
        }
    },

    {
        "client_id": 2,
        "num_samples": 300,
        "weights": {
            "weight": torch.tensor([6.0, 8.0])
        }
    }

]

# Agirlikli ortalama

global_weights = federated_averaging(
    client_results
)

expected_weights = torch.tensor([5.0, 7.0])

print("\nAGGREGATION RESULTS")

print("Client 1 weights: [2.0, 4.0]")
print("Client 2 weights: [6.0, 8.0]")

print("Client 1 samples: 100")
print("Client 2 samples: 300")

print("Expected weights:", expected_weights)

print("Calculated weights:", global_weights["weight"])

assert torch.allclose(
    global_weights["weight"],
    expected_weights
)

print("\nAggregation validation: PASSED")

# Istemci katki oranlari

print("\nCLIENT CONTRIBUTIONS")

contributions = calculate_client_contributions(
    client_results
)

for contribution in contributions:

    print(
        f"Client {contribution['client_id']}: "
        f"{contribution['percentage']:.2f}%"
    )

# Gercek MLP modeli

model = DDoSClassifier(input_size=36)

communication = calculate_communication_cost(
    global_weights=model.state_dict(),
    num_clients=5,
    num_rounds=30
)

print("\n" + "=" * 65)
print("COMMUNICATION COST ESTIMATION")
print("=" * 65)

print(
    "Model size:",
    communication["model_size_bytes"],
    "bytes"
)

print(
    "Download per round:",
    communication["download_bytes_per_round"],
    "bytes"
)

print(
    "Upload per round:",
    communication["upload_bytes_per_round"],
    "bytes"
)

print(
    "Communication per round:",
    communication["communication_bytes_per_round"],
    "bytes"
)

print(
    "Total communication for 30 rounds:",
    communication["total_communication_bytes"],
    "bytes"
)

print(
    f"Total communication: "
    f"{communication['total_communication_mib']:.4f} MiB"
)

print("\nFEDAVG AGGREGATION TEST COMPLETED.")
