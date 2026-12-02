"""Verifica quale Python sta eseguendo PyTorch e prova un calcolo su CPU."""

import sys

import torch


if __name__ == "__main__":
    print("Interprete Python:", sys.executable)
    print("Versione PyTorch:", torch.__version__)
    valori = torch.tensor([1., 2., 3.])
    print("Somma del tensore:", valori.sum().item())  # 6.0
