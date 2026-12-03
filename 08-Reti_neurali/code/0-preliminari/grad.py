import torch

x = torch.tensor(3., requires_grad=True)

for _ in range(3):
    y = x**2 +2*x
    y.backward()
    print(x.grad)
    x.grad.zero_()