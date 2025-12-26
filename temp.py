import torch

# create some tensors and specify which ones require gradients
x = torch.randn(3, requires_grad=True)
y = torch.randn(3, requires_grad=True)

# perform some computation involving the tensors
z = x + y
w = torch.sum(z)

# compute the gradients of the tensors with respect to w
w.backward()  # this works because w is a scalar tensor

# access the gradients of the tensors
print(x.grad)
print(y.grad)

# create a tensor with multiple elements
z = x + y

# try to compute the gradients of the tensors with respect to z
try:
    z.backward()  # this will raise an error because z is not a scalar tensor
except RuntimeError as e:
    print(e)

# compute the gradients of the tensors with respect to z using grad_outputs
grad_outputs = torch.ones_like(z)
z.backward(grad_outputs=grad_outputs)

# access the gradients of the tensors
print(x.grad)
print(y.grad)