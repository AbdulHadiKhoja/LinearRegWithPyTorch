import torch

x = torch.tensor([2,3,5,4,1,3,8,6,8,10],dtype=torch.float32)
y = torch.tensor([7,10,16,13,4,10,25,19,25,31],dtype=torch.float32)

w = torch.tensor(0.0,requires_grad=True)
b = torch.tensor(0.0,requires_grad=True)

lr = 0.01

for epoch in range(1000):
    y_pred = x * w + b
    loss = ((y_pred-y)**2).mean()

    loss.backward()

    with torch.no_grad():


        w  -= lr * w.grad
        b -= lr * b.grad
        w.grad.zero_()
        b.grad.zero_()

print(11 * w +b)