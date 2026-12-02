"""Addestra ToyNet sui dati Celsius–Fahrenheit della lezione."""

from pathlib import Path
import sys

import torch

from ToyNet import ToyNet

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from torch_demos import celsius_data


def main():
    torch.manual_seed(42)
    X, y = celsius_data()
    model = ToyNet().to(dtype=X.dtype)
    losses = model.fit(X, y, epochs=2000, lr=0.001)

    with torch.no_grad():
        final_mse = (model(X) - y).square().mean().item()
    w = model.fc1.weight.item()
    b = model.fc1.bias.item()
    print(f"MSE iniziale: {losses[0]:.2f}, MSE finale: {final_mse:.2f}")
    print(f"Fahrenheit = {w:.2f} * Celsius + {b:.2f}")


if __name__ == "__main__":
    main()
