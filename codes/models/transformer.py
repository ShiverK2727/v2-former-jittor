from jittor import nn

from codes.models.layers import MultiHeadAttention, gelu


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        dims = [input_dim] + [hidden_dim] * (num_layers - 1) + [output_dim]
        self.layers = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(num_layers)])

    def execute(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = gelu(x)
        return x


class SelfAttentionLayer(nn.Module):
    def __init__(self, d_model, nhead):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, nhead)
        self.norm = nn.LayerNorm(d_model)

    def execute(self, tgt, query_pos):
        x = tgt.permute(1, 0, 2)
        x = x + query_pos.permute(1, 0, 2)
        x = x + self.self_attn(self.norm(x), self.norm(x), self.norm(x))
        return x.permute(1, 0, 2)


class CrossAttentionLayer(nn.Module):
    def __init__(self, d_model, nhead):
        super().__init__()
        self.cross_attn = MultiHeadAttention(d_model, nhead)
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_m = nn.LayerNorm(d_model)

    def execute(self, tgt, memory, pos):
        q = tgt.permute(1, 0, 2)
        m = memory.permute(1, 0, 2) + pos.permute(1, 0, 2)
        q = q + self.cross_attn(self.norm_q(q), self.norm_m(m), self.norm_m(m))
        return q.permute(1, 0, 2)


class FFNLayer(nn.Module):
    def __init__(self, d_model, dim_feedforward=384):
        super().__init__()
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm = nn.LayerNorm(d_model)

    def execute(self, tgt):
        x = tgt.permute(1, 0, 2)
        x = x + self.linear2(gelu(self.linear1(self.norm(x))))
        return x.permute(1, 0, 2)
