import jittor as jt
from jittor import nn

from codes.models.adapter import BottleneckFeatureAdapter
from codes.models.attention import SliceEnergyAttention
from codes.models.layers import l2_normalize
from codes.models.position_encoding import SpatialPositionEncoding
from codes.models.transformer import CrossAttentionLayer, FFNLayer, MLP, SelfAttentionLayer


class AdapterInputProjection(nn.Module):
    def __init__(self, in_channels, hidden_dim, reduce_rate=4):
        super().__init__()
        self.attention = SliceEnergyAttention()
        self.adapter = BottleneckFeatureAdapter(in_channels, reduce_rate=reduce_rate)
        self.channel_projection = nn.Conv3d(in_channels=in_channels, out_channels=hidden_dim, kernel_size=1)

    def execute(self, x):
        x = self.attention(x)
        x = self.adapter(x)
        return self.channel_projection(x)


class VentricleInstanceDecoder(nn.Module):
    def __init__(
        self,
        in_channels=(64, 32, 16),
        num_classes=3,
        hidden_dim=64,
        num_queries=10,
        nheads=8,
        dim_feedforward=384,
        dec_layers=3,
        mask_dim=64,
        num_feature_levels=3,
        contrast_proj_dim=64,
    ):
        super().__init__()
        in_channels = tuple(int(x) for x in in_channels)
        self.hidden_dim = hidden_dim
        self.mask_dim = mask_dim
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.num_heads = nheads
        self.num_layers = dec_layers
        self.num_queries = num_queries
        self.num_feature_levels = num_feature_levels

        self.position_encoding = SpatialPositionEncoding(hidden_dim, normalize=True)
        self.self_attention_layers = nn.ModuleList()
        self.cross_attention_layers = nn.ModuleList()
        self.ffn_layers = nn.ModuleList()
        for _ in range(self.num_layers):
            self.self_attention_layers.append(SelfAttentionLayer(d_model=hidden_dim, nhead=nheads))
            self.cross_attention_layers.append(CrossAttentionLayer(d_model=hidden_dim, nhead=nheads))
            self.ffn_layers.append(FFNLayer(d_model=hidden_dim, dim_feedforward=dim_feedforward))
        self.decoder_norm = nn.LayerNorm(hidden_dim)
        self.query_feat = nn.Embedding(num_queries, hidden_dim)
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        self.level_embed = nn.Embedding(num_feature_levels, hidden_dim)
        self.input_projection = nn.ModuleList(
            [AdapterInputProjection(in_channels[l], hidden_dim, reduce_rate=4) for l in range(num_feature_levels)]
        )
        self.class_embed = nn.Linear(hidden_dim, num_classes + 1)
        self.mask_embed = MLP(hidden_dim, hidden_dim, mask_dim, 3)
        self.ventricle_contrast_projection = MLP(hidden_dim, hidden_dim, contrast_proj_dim, 2)
        self.prior_contrast_projection = MLP(hidden_dim, hidden_dim, contrast_proj_dim, 2)

    def forward_prediction_heads(self, output, mask_features, seq_len):
        decoder_output = self.decoder_norm(output).transpose(0, 1)
        outputs_class_all = self.class_embed(decoder_output)
        mask_embed_all = self.mask_embed(decoder_output)
        outputs_mask_all = (
            mask_embed_all.reshape(mask_embed_all.shape[0], mask_embed_all.shape[1], mask_embed_all.shape[2], 1, 1, 1)
            * mask_features.reshape(
                mask_features.shape[0],
                1,
                mask_features.shape[1],
                mask_features.shape[2],
                mask_features.shape[3],
                mask_features.shape[4],
            )
        ).sum(dim=2)
        return outputs_class_all[:, :seq_len, :], outputs_mask_all[:, :seq_len, ...]

    def execute(self, multi_scale_features, mask_features, prior_queries):
        if not isinstance(multi_scale_features, (list, tuple)):
            multi_scale_features = [multi_scale_features]
        src = []
        pos = []
        for i in range(self.num_feature_levels):
            pos_i = self.position_encoding(multi_scale_features[i]).flatten(2).permute(2, 0, 1)
            src_i = self.input_projection[i](multi_scale_features[i]).flatten(2)
            src_i = src_i + self.level_embed.weight[i].reshape(1, self.hidden_dim, 1)
            src_i = src_i.permute(2, 0, 1)
            pos.append(pos_i)
            src.append(src_i)

        _, bs, _ = src[0].shape
        query_embed = self.query_embed.weight.unsqueeze(1).repeat(1, bs, 1)
        output = self.query_feat.weight.unsqueeze(1).repeat(1, bs, 1)
        seq_len = output.shape[0]

        predictions_class = []
        predictions_mask = []
        ventricle_features = []
        prior_features = []

        output = jt.concat([output, prior_queries], dim=0)
        outputs_class, outputs_mask = self.forward_prediction_heads(output, mask_features, seq_len=seq_len)
        predictions_class.append(outputs_class)
        predictions_mask.append(outputs_mask)

        for i in range(self.num_layers):
            level_index = i % self.num_feature_levels
            output = self.cross_attention_layers[i](
                output,
                src[level_index],
                pos=pos[level_index],
            )
            prior_part = output[seq_len:]
            output = output[:seq_len]
            output = self.self_attention_layers[i](
                output,
                query_pos=query_embed,
            )
            output = self.ffn_layers[i](output)
            ventricle_features.append(self.ventricle_contrast_projection(output.transpose(0, 1)))
            prior_features.append(self.prior_contrast_projection(prior_part.transpose(0, 1)))
            output = jt.concat([output, prior_queries], dim=0)
            outputs_class, outputs_mask = self.forward_prediction_heads(output, mask_features, seq_len=seq_len)
            predictions_class.append(outputs_class)
            predictions_mask.append(outputs_mask)

        query_features = ventricle_features[-1] if ventricle_features else output[:seq_len].transpose(0, 1)
        prior_out = prior_features[-1]
        query_features = l2_normalize(query_features, dim=-1)
        prior_out = l2_normalize(prior_out, dim=-1)

        return {
            "pred_logits": predictions_class[-1],
            "pred_masks": predictions_mask[-1],
            "aux_outputs": self._set_aux_loss(predictions_class, predictions_mask),
            "ventricle_features": query_features,
            "prior_features": prior_out,
            "contrast_ventricle": query_features,
            "contrast_prior": prior_out,
        }

    def _set_aux_loss(self, outputs_class, outputs_seg_masks):
        return [
            {"pred_logits": a, "pred_masks": b}
            for a, b in zip(outputs_class[:-1], outputs_seg_masks[:-1])
        ]
