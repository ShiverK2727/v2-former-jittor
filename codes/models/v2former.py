from jittor import nn

from codes.models.diagnostic_prior import DiagnosticPriorQueryGenerator
from codes.models.ventricle_decoder import VentricleInstanceDecoder
from codes.models.volumetric_backbone import VolumetricDecoder, VolumetricEncoder


class V2Former(nn.Module):
    def __init__(
        self,
        in_channels=1,
        encoder_channels=(16, 32, 64, 128),
        mask_dim=64,
        decoder_feature_indices=(-4, -3, -2),
        prior_feature_indices=(1, 2, 3),
        prior_output_size=(3, 1, 1),
        prior_sample_slices=(8, 8, 4),
        object_queries=10,
        num_classes=3,
        hidden_dim=64,
        num_heads=8,
        feedforward_dim=384,
        decoder_layers=3,
        contrast_proj_dim=64,
        bottleneck_channels=256,
        encoder_depths=(2, 2, 2, 2),
        prior_spatial_size=(8, 8),
    ):
        super().__init__()
        encoder_channels = tuple(int(x) for x in encoder_channels)
        decoder_feature_indices = tuple(int(x) for x in decoder_feature_indices)
        prior_feature_indices = tuple(int(x) for x in prior_feature_indices)
        prior_sample_slices = tuple(int(x) for x in prior_sample_slices)
        encoder_depths = tuple(int(x) for x in encoder_depths)

        self.decoder_feature_indices = decoder_feature_indices
        self.prior_feature_indices = prior_feature_indices
        self.encoder = VolumetricEncoder(
            in_channels=in_channels,
            channels=encoder_channels,
            bottleneck_channels=int(bottleneck_channels),
            depths=encoder_depths,
        )
        self.decoder = VolumetricDecoder(channels=encoder_channels, bottleneck_channels=int(bottleneck_channels))
        decoder_feature_channels = [encoder_channels[3], encoder_channels[2], encoder_channels[1], encoder_channels[0], encoder_channels[0]]
        self.mask_feature_projection = nn.Conv3d(decoder_feature_channels[-1], mask_dim, kernel_size=1, stride=1, padding=0)
        self.diagnostic_prior = DiagnosticPriorQueryGenerator(
            num_sample_slices_list=prior_sample_slices,
            hidden_dim=mask_dim,
            encoder_channels=list(encoder_channels) + [int(bottleneck_channels)],
            encoder_feature_indices=prior_feature_indices,
            output_size=prior_output_size,
            spatial_size=prior_spatial_size,
        )
        self.instance_decoder = VentricleInstanceDecoder(
            in_channels=[decoder_feature_channels[i] for i in decoder_feature_indices],
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            num_queries=object_queries,
            nheads=num_heads,
            dim_feedforward=feedforward_dim,
            dec_layers=decoder_layers,
            mask_dim=mask_dim,
            num_feature_levels=len(decoder_feature_indices),
            contrast_proj_dim=contrast_proj_dim,
        )

    def execute(self, x):
        encoder_features = self.encoder(x)
        decoder_features = self.decoder(encoder_features)
        multi_scale_features = [decoder_features[i] for i in self.decoder_feature_indices]
        mask_features = self.mask_feature_projection(decoder_features[-1])
        prior_source_features = [encoder_features[i] for i in self.prior_feature_indices]
        prior_queries = self.diagnostic_prior(prior_source_features)
        return self.instance_decoder(multi_scale_features, mask_features, prior_queries=prior_queries)
