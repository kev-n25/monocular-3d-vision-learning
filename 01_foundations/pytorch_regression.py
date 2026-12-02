import torch

x = torch.tensor([1.,2.,3.,4.,5.])
y_actual = torch.tensor([35.,45.,55.,65.,75.])

w = torch.tensor(1.0, requires_grad = True)
b = torch.tensor(1.0, requires_grad = True)

y_predicted = w*x + b
loss = torch.mean((y_actual-y_predicted)**2)

loss.backward()

print("Loss: ", loss.item())
print("Gradient of w: ", w.grad.item())
print("Gradient of b: ", b.grad.item())

learning_rate = 0.01
with torch.no_grad():
    w -= learning_rate * w.grad
    b -= learning_rate * b.grad

print("Updated weight: ", w.item())
print("updated bias: ", b.item())