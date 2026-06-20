import jittor as jt
from jittor import nn

from codes.models.layers import AAM, gelu, instance_norm_3d


class ResidualConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.skip = None
        if in_channels != out_channels:
            self.skip = nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)

    def execute(self, x):
        residual = x if self.skip is None else self.skip(x)
        x = gelu(instance_norm_3d(self.conv1(x)))
        x = instance_norm_3d(self.conv2(x))
        return gelu(x + residual)


class AnisotropicVolumetricBlock(nn.Module):
    def __init__(self, channels, expansion=4):
        super().__init__()
        hidden_channels = channels * expansion
        self.depthwise = nn.Conv3d(channels, channels, kernel_size=7, stride=1, padding=3, groups=channels)
        self.pointwise_expand = nn.Conv3d(channels, hidden_channels, kernel_size=1, groups=channels)
        self.pointwise_reduce = nn.Conv3d(hidden_channels, channels, kernel_size=1, groups=channels)

    def execute(self, x):
        residual = x
        x = self.depthwise(x)
        x = instance_norm_3d(x)
        x = gelu(self.pointwise_expand(x))
        x = self.pointwise_reduce(x)
        return residual + x


class VolumetricEncoder(nn.Module):
    def __init__(
        self,
        in_channels=1,
        channels=(16, 32, 64, 128),
        bottleneck_channels=256,
        depths=(2, 2, 2, 2),
    ):
        super().__init__()
        channels = tuple(int(x) for x in channels)
        depths = tuple(int(x) for x in depths)
        c0, c1, c2, c3 = channels[:4]
        self.channels = channels[:4]
        self.bottleneck_channels = int(bottleneck_channels)

        self.stem = nn.Conv3d(in_channels, c0, kernel_size=(3, 7, 7), stride=(1, 2, 2), padding=(1, 3, 3))
        self.down1 = nn.Conv3d(c0, c1, kernel_size=(1, 2, 2), stride=(1, 2, 2), padding=(0, 0, 0))
        self.down2 = nn.Conv3d(c1, c2, kernel_size=2, stride=2, padding=0)
        self.down3 = nn.Conv3d(c2, c3, kernel_size=2, stride=2, padding=0)

        self.stage0 = nn.Sequential(*[AnisotropicVolumetricBlock(c0) for _ in range(int(depths[0]))])
        self.stage1 = nn.Sequential(*[AnisotropicVolumetricBlock(c1) for _ in range(int(depths[1]))])
        self.stage2 = nn.Sequential(*[AnisotropicVolumetricBlock(c2) for _ in range(int(depths[2]))])
        self.stage3 = nn.Sequential(*[AnisotropicVolumetricBlock(c3) for _ in range(int(depths[3]))])

        self.encoder1 = ResidualConvBlock(in_channels, c0)
        self.encoder2 = ResidualConvBlock(c0, c1)
        self.encoder3 = ResidualConvBlock(c1, c2)
        self.encoder4 = ResidualConvBlock(c2, c3)
        self.encoder5 = ResidualConvBlock(c3, self.bottleneck_channels)

        self.aam1 = AAM(c0)
        self.aam2 = AAM(c1)
        self.aam3 = AAM(c2)
        self.aam4 = AAM(c3)

    def execute(self, x):
        enc1 = self.aam1(self.encoder1(x))

        x2 = self.stage0(gelu(instance_norm_3d(self.stem(x))))
        enc2 = self.aam2(self.encoder2(x2))

        x3 = self.stage1(gelu(instance_norm_3d(self.down1(x2))))
        enc3 = self.aam3(self.encoder3(x3))

        x4 = self.stage2(gelu(instance_norm_3d(self.down2(x3))))
        enc4 = self.aam4(self.encoder4(x4))

        x5 = self.stage3(gelu(instance_norm_3d(self.down3(x4))))
        enc_hidden = self.encoder5(x5)
        return [enc1, enc2, enc3, enc4, enc_hidden]


class UpFusionBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels, upsample_kernel_size):
        super().__init__()
        self.up = nn.ConvTranspose3d(
            in_channels,
            out_channels,
            kernel_size=upsample_kernel_size,
            stride=upsample_kernel_size,
            bias=False,
        )
        self.fusion = ResidualConvBlock(out_channels + skip_channels, out_channels)

    def execute(self, x, skip):
        x = self.up(x)
        return self.fusion(jt.concat([x, skip], dim=1))


class VolumetricDecoder(nn.Module):
    def __init__(self, channels=(16, 32, 64, 128), bottleneck_channels=256):
        super().__init__()
        channels = tuple(int(x) for x in channels)
        c0, c1, c2, c3 = channels[:4]
        self.decoder5 = UpFusionBlock(bottleneck_channels, c3, c3, upsample_kernel_size=2)
        self.decoder4 = UpFusionBlock(c3, c2, c2, upsample_kernel_size=2)
        self.decoder3 = UpFusionBlock(c2, c1, c1, upsample_kernel_size=(1, 2, 2))
        self.decoder2 = UpFusionBlock(c1, c0, c0, upsample_kernel_size=(1, 2, 2))
        self.decoder1 = ResidualConvBlock(c0, c0)

    def execute(self, features):
        enc1, enc2, enc3, enc4, enc_hidden = features[:5]
        dec3 = self.decoder5(enc_hidden, enc4)
        dec2 = self.decoder4(dec3, enc3)
        dec1 = self.decoder3(dec2, enc2)
        dec0 = self.decoder2(dec1, enc1)
        out = self.decoder1(dec0)
        return [dec3, dec2, dec1, dec0, out]
