import jittor as jt
from jittor import nn


class SliceEnergyAttention(nn.Module):
    def __init__(self, e_lambda=1e-4):
        super().__init__()
        self.e_lambda = e_lambda

    def attention_map(self, x):
        d = x.shape[2]
        n = max(d - 1, 1)
        x_minus_mu_square = (x - x.mean(dims=[2], keepdims=True)) ** 2
        y = x_minus_mu_square / (4 * (x_minus_mu_square.sum(dim=2, keepdims=True) / n + self.e_lambda)) + 0.5
        return jt.sigmoid(y)

    def execute(self, x):
        return x * self.attention_map(x)
