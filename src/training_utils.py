
import torch

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# Bir epoch boyunca modelin egitilmesi
def train_one_epoch(
    model,
    data_loader,
    criterion,
    optimizer,
    device
):

    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for features, labels in data_loader:

        features = features.to(device)
        labels = labels.to(device)

        # Onceki gradyanlarin temizlenmesi
        optimizer.zero_grad()

        # Forward propagation
        outputs = model(features)

        # Kayip degerinin hesaplanmasi
        loss = criterion(outputs, labels)

        # Backward propagation
        loss.backward()

        # Model parametrelerinin guncellenmesi
        optimizer.step()

        predictions = outputs.argmax(dim=1)

        total_loss += loss.item() * labels.size(0)

        total_correct += (
            predictions == labels
        ).sum().item()

        total_samples += labels.size(0)

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples
    }


# Model performansinin degerlendirilmesi
def evaluate_model(
    model,
    data_loader,
    criterion,
    device
):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_labels = []
    all_predictions = []

    with torch.no_grad():

        for features, labels in data_loader:

            features = features.to(device)
            labels = labels.to(device)

            outputs = model(features)

            loss = criterion(outputs, labels)

            predictions = outputs.argmax(dim=1)

            total_loss += loss.item() * labels.size(0)
            total_samples += labels.size(0)

            all_labels.extend(
                labels.cpu().tolist()
            )

            all_predictions.extend(
                predictions.cpu().tolist()
            )

    return {
        "loss": total_loss / total_samples,

        "accuracy": accuracy_score(
            all_labels, all_predictions
        ),

        "precision": precision_score(
            all_labels,
            all_predictions,
            average="macro",
            zero_division=0
        ),

        "recall": recall_score(
            all_labels,
            all_predictions,
            average="macro",
            zero_division=0
        ),

        "f1": f1_score(
            all_labels,
            all_predictions,
            average="macro",
            zero_division=0
        )
    }
