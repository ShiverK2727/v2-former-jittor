from typing import List, Tuple

import jittor as jt
import numpy as np
from jittor import nn

from codes.models.attention import SliceEnergyAttention


def build_depth_window(num_slices: int) -> Tuple[int, int]:
    if num_slices <= 0:
        raise ValueError(f"num_slices must be positive, got {num_slices}")
    left_span = (num_slices - 1) // 2
    right_span = num_slices - left_span - 1
    return left_span, right_span


class DiagnosticPriorQueryGenerator(nn.Module):
    def __init__(
        self,
        num_sample_slices_list=(8, 8, 4),
        hidden_dim=64,
        encoder_channels=(16, 32, 64, 128, 256),
        encoder_feature_indices=(1, 2, 3),
        output_size=(3, 1, 1),
        spatial_size=(8, 8),
    ):
        super().__init__()
        self.num_sample_slices_list = [int(x) for x in num_sample_slices_list]
        self.encoder_feature_indices = [int(x) for x in encoder_feature_indices]
        self.depth_windows = [build_depth_window(k) for k in self.num_sample_slices_list]
        self.spatial_size = tuple(int(x) for x in spatial_size)
        self.output_size = tuple(int(x) for x in output_size)
        self.slice_attention = SliceEnergyAttention()
        self.neighbor_convs = nn.ModuleList()
        self.feature_projections = nn.ModuleList()
        self.prior_query_distill = nn.Sequential(
            nn.Conv3d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim),
            nn.InstanceNorm3d(hidden_dim),
            nn.GELU(),
            nn.Conv3d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim),
            nn.InstanceNorm3d(hidden_dim),
            nn.GELU(),
        )
        self.output_pool = nn.AdaptiveAvgPool3d(self.output_size)

        for local_idx, feat_idx in enumerate(self.encoder_feature_indices):
            channels = int(encoder_channels[feat_idx])
            self.neighbor_convs.append(
                nn.Conv3d(channels, channels, kernel_size=(3, 1, 1), padding=(1, 0, 0))
            )
            self.feature_projections.append(nn.Conv3d(channels, hidden_dim, kernel_size=1, padding=0))

    def execute(self, features: List[jt.Var]):
        prior_queries = []
        for idx, (feat, neighbor_conv, projection) in enumerate(
            zip(features, self.neighbor_convs, self.feature_projections)
        ):
            left_span, right_span = self.depth_windows[idx]
            num_slices = self.num_sample_slices_list[idx]
            attention = self.slice_attention.attention_map(feat)
            depth_scores = attention.mean(dims=[3, 4])
            top_indices = depth_scores.data.argmax(axis=2).astype(np.int64)

            neighbor_feat = neighbor_conv(feat)
            mixed_feat = feat + neighbor_feat
            selected_feat = self._select_depth_window(
                mixed_feat,
                top_indices,
                left_span=left_span,
                right_span=right_span,
                num_slices=num_slices,
            )
            selected_feat = projection(selected_feat)
            selected_feat = nn.AdaptiveAvgPool3d((num_slices, *self.spatial_size))(selected_feat)
            selected_feat = self.prior_query_distill(selected_feat)
            selected_feat = self.output_pool(selected_feat)
            b, c, d, h, w = selected_feat.shape
            selected_feat = selected_feat.reshape(b, c, d * h * w)
            prior_queries.append(selected_feat.permute(2, 0, 1))
        return jt.concat(prior_queries, dim=0)

    @staticmethod
    def _select_depth_window(feat, top_indices, left_span, right_span, num_slices):
        b, c, depth, _, _ = feat.shape
        selection = np.zeros((b, c, num_slices, depth, 1, 1), dtype=np.float32)
        offsets = np.arange(-left_span, right_span + 1, dtype=np.int64)
        if offsets.shape[0] != num_slices:
            raise ValueError(f"expected {num_slices} offsets, got {offsets.shape[0]}")
        for bi in range(b):
            for ci in range(c):
                candidate = np.clip(top_indices[bi, ci] + offsets, 0, depth - 1)
                selection[bi, ci, np.arange(num_slices), candidate, 0, 0] = 1.0
        selection = jt.array(selection).float32()
        return (feat.unsqueeze(2) * selection).sum(dim=3)
