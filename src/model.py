
import torch
import torch.nn as nn


class DDoSClassifier(nn.Module):

    def __init__(self, input_size=37):
        super().__init__()

        self.network = nn.Sequential(

            # Birinci gizli katman
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.2),

            # Ikinci gizli katman
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),

            # Ucuncu gizli katman
            nn.Linear(64, 32),
            nn.ReLU(),

            # Cikis katmani
            nn.Linear(32, 2)
        )

    def forward(self, x):
        return self.network(x)


# Model mimarisinin test edilmesi
if __name__ == "__main__":

    torch.manual_seed(42)

    model = DDoSClassifier()

    print("=" * 50)
    print("DDOS CLASSIFIER - MLP MODEL")
    print("=" * 50)

    print(model)

    # Parametre sayisinin hesaplanmasi
    total_params = sum(
        p.numel() for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("\nToplam parametre:", total_params)
    print("Egitilebilir parametre:", trainable_params)

    # Rastgele veri ile model testi
    sample_input = torch.randn(5, 37)

    model.eval()

    with torch.no_grad():
        output = model(sample_input)

        probabilities = torch.softmax(
            output, dim=1
        )

        predictions = torch.argmax(
            output, dim=1
        )

    print("\nGirdi boyutu:", sample_input.shape)
    print("Cikti boyutu:", output.shape)

    print("\nSinif olasiliklari:")
    print(probabilities)

    print("\nTahmin edilen siniflar:")
    print(predictions)

    print("\nMODEL TESTI BASARIYLA TAMAMLANDI.")
