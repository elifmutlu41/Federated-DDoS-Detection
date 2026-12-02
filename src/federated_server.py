
import torch
import torch.nn as nn
import time

from pathlib import Path

from model import DDoSClassifier
from training_utils import evaluate_model

from fedavg import (
    federated_averaging,
    calculate_client_contributions,
    calculate_communication_cost
)


class FederatedServer:

    def __init__(
        self,
        clients,
        val_loader,
        input_size=36,
        device="cpu",
        seed=42,
        checkpoint_path=None
    ):

        self.clients = clients
        self.val_loader = val_loader
        self.device = torch.device(device)

        torch.manual_seed(seed)

        # Global model

        self.global_model = DDoSClassifier(
            input_size=input_size
        ).to(self.device)

        self.criterion = nn.CrossEntropyLoss()

        self.history = []

        self.best_f1 = -1.0
        self.best_round = 0
        self.best_weights = None

        self.total_training_time = 0.0
        self.total_communication_bytes = 0

        self.checkpoint_path = (
            Path(checkpoint_path)
            if checkpoint_path is not None
            else None
        )

    # Global model agirliklari

    def get_global_weights(self):

        return {
            key: value.detach().cpu().clone()
            for key, value in
            self.global_model.state_dict().items()
        }

    # Global modelin degerlendirilmesi

    def evaluate_global_model(self):

        return evaluate_model(
            self.global_model,
            self.val_loader,
            self.criterion,
            self.device
        )

    # Tek global egitim turu

    def run_round(
        self,
        round_number,
        local_epochs=3
    ):

        round_start = time.perf_counter()

        global_weights = self.get_global_weights()

        client_results = []

        print("\n" + "=" * 65)

        print(f"GLOBAL ROUND {round_number}")

        print("=" * 65)

        # Istemcilerde yerel egitim

        for client in self.clients:

            result = client.local_train(
                global_weights=global_weights,
                local_epochs=local_epochs,
                round_number=round_number
            )

            client_results.append(result)

            print(
                f"Client {result['client_id']} | "
                f"Samples: {result['num_samples']} | "
                f"Loss: {result['train_loss']:.6f} | "
                f"Accuracy: "
                f"{result['train_accuracy']:.6f} | "
                f"Time: "
                f"{result['training_time']:.2f}s"
            )

        # FedAvg agirlikli ortalama

        aggregation_start = time.perf_counter()

        aggregated_weights = federated_averaging(
            client_results
        )

        self.global_model.load_state_dict(
            aggregated_weights
        )

        aggregation_time = (
            time.perf_counter() - aggregation_start
        )

        # Istemci katki oranlari

        contributions = (
            calculate_client_contributions(
                client_results
            )
        )

        print("\nCLIENT CONTRIBUTIONS")

        for contribution in contributions:

            print(
                f"Client "
                f"{contribution['client_id']}: "
                f"{contribution['percentage']:.4f}%"
            )

        # Agirlikli egitim metrikleri

        total_samples = sum(
            result["num_samples"]
            for result in client_results
        )

        train_loss = sum(
            result["train_loss"]
            * result["num_samples"]
            for result in client_results
        ) / total_samples

        train_accuracy = sum(
            result["train_accuracy"]
            * result["num_samples"]
            for result in client_results
        ) / total_samples

        training_time = sum(
            result["training_time"]
            for result in client_results
        )

        self.total_training_time += training_time

        # Iletisim maliyeti

        communication = calculate_communication_cost(
            global_weights=aggregated_weights,
            num_clients=len(self.clients),
            num_rounds=1
        )

        round_bytes = communication[
            "communication_bytes_per_round"
        ]

        self.total_communication_bytes += round_bytes

        # Global model dogrulama sonuclari

        val_metrics = self.evaluate_global_model()

        # En iyi global modelin kaydedilmesi

        if val_metrics["f1"] > self.best_f1:

            self.best_f1 = val_metrics["f1"]
            self.best_round = round_number

            self.best_weights = (
                self.get_global_weights()
            )

            if self.checkpoint_path is not None:

                self.checkpoint_path.parent.mkdir(
                    parents=True,
                    exist_ok=True
                )

                torch.save(
                    self.best_weights,
                    self.checkpoint_path
                )

        round_time = (
            time.perf_counter() - round_start
        )

        # Global tur sonuclari

        round_metrics = {

            "round": round_number,

            "local_epochs": local_epochs,

            "train_loss": train_loss,

            "train_accuracy": train_accuracy,

            "val_loss": val_metrics["loss"],

            "val_accuracy": val_metrics["accuracy"],

            "val_precision": val_metrics["precision"],

            "val_recall": val_metrics["recall"],

            "val_f1": val_metrics["f1"],

            "training_time": training_time,

            "aggregation_time": aggregation_time,

            "round_time": round_time,

            "communication_bytes": round_bytes,

            "cumulative_communication_bytes":
                self.total_communication_bytes

        }

        self.history.append(round_metrics)

        print("\nGLOBAL MODEL PERFORMANCE")

        print(f"Train Loss: {train_loss:.8f}")

        print(f"Train Accuracy: {train_accuracy:.8f}")

        print(f"Validation Loss: {val_metrics['loss']:.8f}")

        print(f"Validation Accuracy: {val_metrics['accuracy']:.8f}")

        print(f"Validation Precision: {val_metrics['precision']:.8f}")

        print(f"Validation Recall: {val_metrics['recall']:.8f}")

        print(f"Validation F1: {val_metrics['f1']:.8f}")

        print(f"Local training time: {training_time:.4f}s")

        print(f"Aggregation time: {aggregation_time:.4f}s")

        print(f"Total round time: {round_time:.4f}s")

        print(f"Communication cost: {round_bytes} bytes")

        return round_metrics
