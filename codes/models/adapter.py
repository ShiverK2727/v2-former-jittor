from jittor import nn

from codes.models.layers import gelu, instance_norm_3d


class BottleneckFeatureAdapter(nn.Module):
    def __init__(self, in_channels, reduce_rate=4):
        super().__init__()
        hidden_channels = max(in_channels // int(reduce_rate), 1)
        self.down = nn.Conv3d(in_channels, hidden_channels, kernel_size=1)
        self.dw_hw = nn.Conv3d(hidden_channels, hidden_channels, kernel_size=(1, 3, 3), padding=(0, 1, 1), groups=hidden_channels)
        self.dw_d = nn.Conv3d(hidden_channels, hidden_channels, kernel_size=(3, 1, 1), padding=(1, 0, 0), groups=hidden_channels)
        self.up = nn.Conv3d(hidden_channels, in_channels, kernel_size=1)

    def execute(self, x):
        residual = x
        x = self.down(x)
        x = gelu(instance_norm_3d(self.dw_hw(x) + self.dw_d(x)))
        x = self.up(x)
        return residual + x
