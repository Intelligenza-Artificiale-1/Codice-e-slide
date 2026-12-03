import torch

a = torch.tensor([[1,2,3],[4,5,6.1]])
b = torch.zeros(2,3)
c = torch.ones_like(b)
e = torch.linspace(1,5,13)
f = torch.randn(4,5)

print(a*2, a+a, a**2, sep='\n')

print(a.sum(), a.mean())