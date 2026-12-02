"""Dalla formula affine alla sintassi model(X) con nn.Module."""

import torch
from torch import nn


class RegolaAffine(nn.Module):
    def __init__(self, w, b):
        super().__init__()
        self.w = w
        self.b = b

    def forward(self, x):
        return self.w * x + self.b


if __name__ == "__main__":
    model = RegolaAffine(w=2., b=3.)
    X = torch.tensor([[0.], [1.]])
    y = model(X)  # nn.Module inoltra X al metodo forward
    print(y)
    print(y.shape)  # (2, 1)
