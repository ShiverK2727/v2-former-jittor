import math

import jittor as jt
import numpy as np
from jittor import nn


class SpatialPositionEncoding(nn.Module):
    def __init__(self, num_total_pos_feats=64, temperature=10000, normalize=True, scale=2 * math.pi):
        super().__init__()
        num_xy = int(np.ceil(np.ceil(num_total_pos_feats / 3) / 2) * 2)
        self.num_pos_feats_xy = num_xy
        self.num_pos_feats_z = int(num_total_pos_feats - num_xy * 2)
        self.temperature = temperature
        self.normalize = normalize
        if normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        self.scale = scale
        self._cache_key = None
        self._pos_cache = None

    def execute(self, x):
        b, _, d, h, w = x.shape
        cache_key = (b, d, h, w, self.num_pos_feats_z, self.num_pos_feats_xy)
        if self._cache_key == cache_key and self._pos_cache is not None:
            return self._pos_cache

        z_embed = np.arange(1, d + 1, dtype=np.float32).reshape(1, d, 1, 1)
        y_embed = np.arange(1, h + 1, dtype=np.float32).reshape(1, 1, h, 1)
        x_embed = np.arange(1, w + 1, dtype=np.float32).reshape(1, 1, 1, w)
        z_embed = np.broadcast_to(z_embed, (b, d, h, w)).copy()
        y_embed = np.broadcast_to(y_embed, (b, d, h, w)).copy()
        x_embed = np.broadcast_to(x_embed, (b, d, h, w)).copy()

        if self.normalize:
            eps = 1e-6
            z_embed = z_embed / (z_embed[:, -1:, :, :] + eps) * self.scale
            y_embed = y_embed / (y_embed[:, :, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, :, -1:] + eps) * self.scale

        pos_z = self._encode_axis(z_embed, self.num_pos_feats_z)
        pos_y = self._encode_axis(y_embed, self.num_pos_feats_xy)
        pos_x = self._encode_axis(x_embed, self.num_pos_feats_xy)
        pos = np.concatenate([pos_z, pos_y, pos_x], axis=4).transpose(0, 4, 1, 2, 3)
        pos = jt.array(pos.astype(np.float32))
        self._cache_key = cache_key
        self._pos_cache = pos
        return pos

    def _encode_axis(self, embed, num_feats):
        if num_feats <= 0:
            return np.zeros((*embed.shape, 0), dtype=np.float32)
        dim_t = np.arange(num_feats, dtype=np.float32)
        dim_t = self.temperature ** (2 * np.floor(dim_t / 2) / num_feats)
        pos = embed[..., None] / dim_t.reshape(1, 1, 1, 1, num_feats)
        sin = np.sin(pos[..., 0::2])
        cos = np.cos(pos[..., 1::2])
        stacked = np.stack([sin, cos], axis=5)
        return stacked.reshape(*embed.shape, num_feats)
