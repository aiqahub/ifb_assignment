"""Lesson 7.2: exact small numerical projection example (synthetic token vectors)."""
import torch
from torch import nn


def main():
    # Educational 2D representations of the tokens 'salary' and '50000'.
    x = torch.tensor([[1.,2.],[3.,1.]])
    """x = torch.tensor([
            [1., 2.],  # Pretend representation of "salary"
            [3., 1.]   # Pretend representation of "50000"
    ])
    """
    wq = torch.tensor([[1.,0.],[1.,1.]])
    wk = torch.tensor([[0.,1.],[1.,0.]])
    wv = torch.tensor([[2.,0.],[0.,1.]])
    print("Input X (salary, 50000):\n",x)
    for name,w in (("Q",wq),("K",wk),("V",wv)):
        layer = nn.Linear(2,2,bias=False)
        with torch.no_grad():
            layer.weight.copy_(w.T)
            value = layer(x)
        torch.testing.assert_close(value,x @ w)
        print(f"{name} = X @ W_{name}:\n{value}")


if __name__ == "__main__":
    main()
