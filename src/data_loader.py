
import numpy as np
import torch

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader

BASE_DIR = Path(__file__).resolve().parent.parent

TRAINING_DIR = (
    BASE_DIR / "data" / "processed" / "training"
)


def load_data(batch_size=64):

    # Veri dosyalarinin okunmasi
    X_train = np.load(TRAINING_DIR / "X_train.npy")
    X_val = np.load(TRAINING_DIR / "X_val.npy")
    X_test = np.load(TRAINING_DIR / "X_test.npy")

    y_train = np.load(TRAINING_DIR / "y_train.npy")
    y_val = np.load(TRAINING_DIR / "y_val.npy")
    y_test = np.load(TRAINING_DIR / "y_test.npy")

    # Tensor donusumu
    train_dataset = TensorDataset(
        torch.from_numpy(X_train).float(),
        torch.from_numpy(y_train).long()
    )

    val_dataset = TensorDataset(
        torch.from_numpy(X_val).float(),
        torch.from_numpy(y_val).long()
    )

    test_dataset = TensorDataset(
        torch.from_numpy(X_test).float(),
        torch.from_numpy(y_test).long()
    )

    # DataLoader nesnelerinin olusturulmasi
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(42)
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":

    train_loader, val_loader, test_loader = load_data()

    print("=" * 50)
    print("PYTORCH DATA LOADER")
    print("=" * 50)

    print("Batch size:", train_loader.batch_size)

    print("\nEgitim kayit sayisi:",
          len(train_loader.dataset))

    print("Dogrulama kayit sayisi:",
          len(val_loader.dataset))

    print("Test kayit sayisi:",
          len(test_loader.dataset))

    print("\nEgitim batch sayisi:", len(train_loader))
    print("Dogrulama batch sayisi:", len(val_loader))
    print("Test batch sayisi:", len(test_loader))

    # Ilk batch kontrolu
    features, labels = next(iter(train_loader))

    print("\nIlk batch ozellik boyutu:", features.shape)
    print("Ilk batch etiket boyutu:", labels.shape)

    print("\nOzellik veri tipi:", features.dtype)
    print("Etiket veri tipi:", labels.dtype)

    print("\nIlk 10 etiket:")
    print(labels[:10])

    print("\nDATA LOADER BASARIYLA OLUSTURULDU.")
