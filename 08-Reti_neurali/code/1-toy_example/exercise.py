"""Completare i tre metodi usando le specifiche e i controlli in checks.py."""

from torch import nn


class ToyNet(nn.Module):
    def __init__(self):
        # Crea il modulo base e registra il layer lineare in self.fc1.
        raise NotImplementedError("Completa __init__")

    def forward(self, x):
        # x ha shape (N, 1). Restituisci N predizioni in una colonna.
        raise NotImplementedError("Completa forward")

    def fit(self, x, y, epochs=100, lr=0.001):
        # Usa MSE e SGD full batch. Restituisci una lista di float.
        # Registra il valore della loss prima di ogni aggiornamento.
        raise NotImplementedError("Completa fit")
