
import torch


def federated_averaging(client_results):

    if not client_results:
        raise ValueError("No client results found.")

    # Toplam egitim kaydi sayisi

    total_samples = sum(
        result["num_samples"]
        for result in client_results
    )

    if total_samples <= 0:
        raise ValueError("Invalid sample count.")

    reference_weights = client_results[0]["weights"]

    # Istemci modellerinin kontrol edilmesi

    for result in client_results:

        if result["num_samples"] <= 0:
            raise ValueError("Invalid client sample count.")

        weights = result["weights"]

        if weights.keys() != reference_weights.keys():
            raise ValueError("Model keys do not match.")

        for key in reference_weights:

            if weights[key].shape != reference_weights[key].shape:
                raise ValueError("Model shapes do not match.")

            if not torch.isfinite(weights[key]).all():
                raise ValueError("Invalid model weights.")

    # Yeni global model agirliklari

    global_weights = {}

    for key in reference_weights:

        global_weights[key] = torch.zeros_like(
            reference_weights[key]
        )

    # Agirlikli ortalama islemi

    for result in client_results:

        client_weight = (
            result["num_samples"] / total_samples
        )

        for key in global_weights:

            global_weights[key] += (
                result["weights"][key] * client_weight
            )

    return global_weights


def calculate_client_contributions(client_results):

    total_samples = sum(
        result["num_samples"]
        for result in client_results
    )

    contributions = []

    for result in client_results:

        ratio = (
            result["num_samples"] / total_samples
        )

        contributions.append({

            "client_id": result["client_id"],

            "num_samples": result["num_samples"],

            "weight": ratio,

            "percentage": ratio * 100

        })

    return contributions


def calculate_communication_cost(
    global_weights,
    num_clients,
    num_rounds=1
):

    # Tek modelin bayt cinsinden boyutu

    model_size = sum(
        tensor.numel() * tensor.element_size()
        for tensor in global_weights.values()
    )

    # Sunucudan istemcilere model aktarimi

    download_bytes = model_size * num_clients

    # Istemcilerden sunucuya model aktarimi

    upload_bytes = model_size * num_clients

    # Toplam iletisim maliyeti

    round_bytes = download_bytes + upload_bytes

    total_bytes = round_bytes * num_rounds

    return {

        "model_size_bytes": model_size,

        "download_bytes_per_round": download_bytes,

        "upload_bytes_per_round": upload_bytes,

        "communication_bytes_per_round": round_bytes,

        "total_communication_bytes": total_bytes,

        "total_communication_mib":
            total_bytes / (1024 ** 2)

    }
