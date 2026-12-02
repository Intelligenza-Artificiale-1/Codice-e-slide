"""Verifica ToyNet.py con --reference, oppure exercise.py per impostazione predefinita."""

import argparse

import torch


def initialize_at(model, w, b):
    with torch.no_grad():
        model.fc1.weight.fill_(w)
        model.fc1.bias.fill_(b)


def check_init(net):
    parameters = dict(net().named_parameters())
    assert set(parameters) == {"fc1.weight", "fc1.bias"}, "Registra peso e bias"
    assert parameters["fc1.weight"].shape == (1, 1), "Controlla la shape del peso"
    assert parameters["fc1.bias"].shape == (1,), "Controlla la shape del bias"
    assert all(p.requires_grad for p in parameters.values()), "I parametri devono essere addestrabili"


def check_forward(net):
    model = net()
    initialize_at(model, w=2, b=3)
    x = torch.tensor([[0.], [1.]])
    torch.testing.assert_close(model(x), torch.tensor([[3.], [5.]]))
    assert model(x[:1]).shape == (1, 1), "Mantieni le dimensioni anche per N=1"


def check_fit(net):
    x = y = torch.tensor([[1.]])
    for epochs, expected_losses, expected_value in [(1, [1.], .2), (2, [1., .36], .32)]:
        model = net()
        initialize_at(model, w=0, b=0)
        losses = model.fit(x, y, epochs=epochs, lr=.1)
        assert isinstance(losses, list) and all(isinstance(loss, float) for loss in losses), (
            "Restituisci una lista di float"
        )
        torch.testing.assert_close(torch.tensor(losses), torch.tensor(expected_losses))
        torch.testing.assert_close(model.fc1.weight, torch.tensor([[expected_value]]))
        torch.testing.assert_close(model.fc1.bias, torch.tensor([expected_value]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="store_true", help="Controlla ToyNet.py")
    args = parser.parse_args()
    if args.reference:
        from ToyNet import ToyNet
    else:
        from exercise import ToyNet

    for check in (check_init, check_forward, check_fit):
        check(ToyNet)
        print(f"{check.__name__}: OK")
