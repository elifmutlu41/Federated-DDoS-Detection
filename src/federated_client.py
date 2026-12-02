
import torch
import torch.nn as nn
import numpy as np
import time

from torch.utils.data import TensorDataset, DataLoader

from model import DDoSClassifier
from training_utils import train_one_epoch


class FederatedClient:

    def __init__(
        self,
        client_id,
        X_train,
        y_train,
        indices,
        batch_size=64,
        learning_rate=0.001,
        device="cpu",
        seed=42
    ):

        self.client_id = client_id
        self.device = torch.device(device)
        self.learning_rate = learning_rate
        self.seed = seed

        # Istemciye ait yerel veriler

        self.X_local = X_train[indices]
        self.y_local = y_train[indices]

        self.num_samples = len(indices)
        self.input_size = self.X_local.shape[1]

        # Yerel veri kumesi

        self.dataset = TensorDataset(
            torch.from_numpy(self.X_local).float(),
            torch.from_numpy(self.y_local).long()
        )

        self.batch_size = batch_size

        # Yerel model

        self.model = DDoSClassifier(
            input_size=self.input_size
        ).to(self.device)

        self.criterion = nn.CrossEntropyLoss()

    # Global modelin alinmasi

    def set_global_model(self, global_weights):

        self.model.load_state_dict(global_weights)

    # Yerel model agirliklarinin alinmasi

    def get_model_weights(self):

        return {
            key: value.detach().cpu().clone()
            for key, value in
            self.model.state_dict().items()
        }

    # Yerel egitim

    def local_train(
        self,
        global_weights,
        local_epochs=3,
        round_number=1
    ):

        # Global model ile basla

        self.set_global_model(global_weights)

        local_seed = (
            self.seed
            + self.client_id * 10000
            + round_number
        )

        torch.manual_seed(local_seed)

        train_loader = DataLoader(
            self.dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0,
            generator=torch.Generator().manual_seed(
                local_seed
            )
        )

        # Her global turda yeni optimizer

        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate
        )

        epoch_losses = []
        epoch_accuracies = []

        start_time = time.perf_counter()

        for epoch in range(local_epochs):

            metrics = train_one_epoch(
                self.model,
                train_loader,
                self.criterion,
                optimizer,
                self.device
            )

            epoch_losses.append(metrics["loss"])

            epoch_accuracies.append(
                metrics["accuracy"]
            )

        training_time = (
            time.perf_counter() - start_time
        )

        # Yerel egitim sonuclari

        return {

            "client_id": self.client_id,

            "num_samples": self.num_samples,

            "weights": self.get_model_weights(),

            "train_loss": float(
                np.mean(epoch_losses)
            ),

            "train_accuracy": float(
                np.mean(epoch_accuracies)
            ),

            "training_time": training_time

        }

    # Istemci veri bilgileri

    def get_client_info(self):

        benign = int(np.sum(self.y_local == 0))
        ddos = int(np.sum(self.y_local == 1))

        return {

            "client_id": self.client_id,

            "total_samples": self.num_samples,

            "benign": benign,

            "ddos": ddos,

            "feature_count": self.input_size

        }
