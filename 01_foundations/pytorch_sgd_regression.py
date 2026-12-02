import torch


x = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
y_actual = torch.tensor([35.0,45.0,55.0,65.0,75.0])

w = torch.tensor(1.0, requires_grad = True)
b = torch.tensor(1.0, requires_grad = True)

optimizer = torch.optim.SGD([w,b], lr=0.01)

loss_history = []

epochs = 1000
for epoch in range(epochs):
    optimizer.zero_grad()
    y_predicted = w*x + b
    loss = torch.mean((y_actual - y_predicted)**2)

    loss.backward()

    optimizer.step()

    loss_history.append(loss.item())

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch {epoch+1:3d} | Loss: {loss.item():8.4f} | w: {w.item():.4f} | b:"
        f" {b.item():.4f}"
        )
