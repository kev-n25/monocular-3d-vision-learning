import torch
x = torch.tensor(5.0, requires_grad=True)
y = 3 * x

y.backward()

print("y:", y)
print("Gradient:", x.grad)