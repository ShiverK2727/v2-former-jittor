import math

import jittor as jt
from jittor import nn


def gelu(x):
    return 0.5 * x * (1.0 + jt.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)))


def instance_norm_3d(x, eps=1e-5):
    mean = x.mean(dims=[2, 3, 4], keepdims=True)
    var = ((x - mean) * (x - mean)).mean(dims=[2, 3, 4], keepdims=True)
    return (x - mean) / jt.sqrt(var + eps)


def l2_normalize(x, dim=-1, eps=1e-6):
    return x / (jt.sqrt((x * x).sum(dim=dim, keepdims=True)) + eps)


class AAM(nn.Module):
    def __init__(self, channels, reduce=4, lam=1e-4):
        super().__init__()
        mid = max(channels // reduce, 1)
        self.lam = lam
        self.f0 = nn.Conv3d(channels, channels, kernel_size=3, padding=1, groups=channels)
        self.down_hw = nn.Conv3d(channels, mid, kernel_size=1)
        self.dw_hw = nn.Conv3d(mid, mid, kernel_size=(1, 3, 3), padding=(0, 1, 1), groups=mid)
        self.up_hw = nn.Conv3d(mid, channels, kernel_size=1)
        self.down_d = nn.Conv3d(channels, mid, kernel_size=1)
        self.dw_d = nn.Conv3d(mid, mid, kernel_size=(3, 1, 1), padding=(1, 0, 0), groups=mid)
        self.up_d = nn.Conv3d(mid, channels, kernel_size=1)
        self.fuse = nn.Conv3d(channels, channels, kernel_size=3, padding=1, groups=channels)
        self.mix = nn.Conv3d(channels, channels, kernel_size=1)

    def slice_attention(self, x):
        mu = x.mean(dims=[2], keepdims=True)
        var = ((x - mu) * (x - mu)).mean(dims=[2], keepdims=True)
        energy_inv = ((x - mu) * (x - mu) + 2.0 * var + 2.0 * self.lam) / (4.0 * (var + self.lam))
        return jt.sigmoid(energy_inv)

    def execute(self, x):
        attn = self.slice_attention(x)
        x_hat = x * attn
        f0 = self.f0(x_hat)
        fhw = self.down_hw(f0)
        fhw = gelu(instance_norm_3d(self.dw_hw(fhw)))
        fhw = self.up_hw(fhw)
        fd = self.down_d(f0)
        fd = gelu(instance_norm_3d(self.dw_d(fd)))
        fd = self.up_d(fd)
        sigma = f0 + fhw + fd
        return self.mix(self.fuse(sigma) + sigma)


class MultiHeadAttention(nn.Module):
    def __init__(self, hidden_dim, num_heads):
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

    def execute(self, q, k, v):
        b, nq, c = q.shape
        nk = k.shape[1]
        q = self.q_proj(q).reshape(b, nq, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_proj(k).reshape(b, nk, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(v).reshape(b, nk, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        scores = jt.matmul(q, k.permute(0, 1, 3, 2)) / math.sqrt(float(self.head_dim))
        attn = nn.softmax(scores, dim=-1)
        out = jt.matmul(attn, v).permute(0, 2, 1, 3).reshape(b, nq, c)
        return self.out_proj(out)
