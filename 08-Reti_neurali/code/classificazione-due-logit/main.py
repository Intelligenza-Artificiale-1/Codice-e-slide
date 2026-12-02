"""Esercitazioni con un classificatore lineare a due logit."""

import argparse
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


def overlapping_blobs(seed, separation):
    generator = torch.Generator().manual_seed(seed)
    x0 = torch.randn((250, 2), generator=generator)
    x1 = torch.randn((250, 2), generator=generator)
    x0 = x0 - separation / 2
    x1 = x1 + separation / 2
    x = torch.cat((x0, x1), dim=0)
    y = torch.cat((torch.zeros(250, dtype=torch.long), torch.ones(250, dtype=torch.long)))
    order = torch.randperm(len(x), generator=generator)
    x, y = x[order], y[order]
    return x[:400], y[:400], x[400:], y[400:]


class LinearClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(2, 2)

    def forward(self, x):
        return self.layer(x)

    def fit(self, x, y, epochs=1000, lr=0.1):
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(self.parameters(), lr=lr)
        losses = []
        for _ in range(epochs):
            optimizer.zero_grad()
            logits = self(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        return losses


@torch.no_grad()
def accuracy(model, x, y):
    predictions = model(x).argmax(dim=1)
    return (predictions == y).float().mean().item()


def run_table(name, seeds, epochs):
    x, y = table_dataset(name)
    accuracies = []
    for seed in seeds:
        torch.manual_seed(seed)
        model = LinearClassifier()
        losses = model.fit(x, y, epochs=epochs)
        accuracies.append(accuracy(model, x, y))

        if seed == seeds[0]:
            print(f"{name}: loss iniziale={losses[0]:.4f}, finale={losses[-1]:.4f}")
            print("  pesi:")
            print(model.layer.weight)
            print("  bias:", model.layer.bias)
            print("  accuratezza:", accuracies[-1])
    print(f"  accuratezza su seed {seeds}: " +
          ", ".join(f"{value:.3f}" for value in accuracies))


def run_overlap(separation, seeds, epochs):
    train_accuracy = []
    test_accuracy = []
    for seed in seeds:
        torch.manual_seed(seed)
        train_x, train_y, test_x, test_y = overlapping_blobs(seed, separation)
        model = LinearClassifier()
        model.fit(train_x, train_y, epochs=epochs)
        train_accuracy.append(accuracy(model, train_x, train_y))
        test_accuracy.append(accuracy(model, test_x, test_y))
    print(
        f"separazione={separation:.2f} "
        f"train={sum(train_accuracy) / len(train_accuracy):.3f} "
        f"test={sum(test_accuracy) / len(test_accuracy):.3f}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["AND", "OR", "XOR", "overlap"], nargs="?", default="XOR")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=1000)
    args = parser.parse_args()

    if args.task == "overlap":
        for separation in [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]:
            run_overlap(separation, args.seeds, args.epochs)
    else:
        run_table(args.task, args.seeds, args.epochs)


if __name__ == "__main__":
    main()
