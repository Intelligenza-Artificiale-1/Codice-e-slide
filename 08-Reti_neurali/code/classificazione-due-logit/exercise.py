"""Completa i metodi per classificare AND, OR e XOR con due logit."""

import torch
from torch import nn


def table_dataset(name):
    x = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    targets = {
        "AND": [0, 0, 0, 1],
        "OR": [0, 1, 1, 1],
        "XOR": [0, 1, 1, 0],
    }
    y = torch.tensor(targets[name.upper()], dtype=torch.long)
    return x, y


class LinearClassifier(nn.Module):
    def __init__(self):
        # Chiamare super().__init__() e registrare nn.Linear(2, 2).
        raise NotImplementedError

    def forward(self, x):
        # x ha forma (B, 2). Restituire due logit per campione, forma (B, 2).
        raise NotImplementedError

    def fit(self, x, y, epochs=1000, lr=0.1):
        # Usare CrossEntropyLoss e SGD. Restituire la lista delle loss.
        raise NotImplementedError


if __name__ == "__main__":
    for name in ("AND", "OR", "XOR"):
        x, y = table_dataset(name)
        for seed in range(5):
            torch.manual_seed(seed)
            model = LinearClassifier()
            model.fit(x, y)
        print(name)
