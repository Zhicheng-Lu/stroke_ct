"""pretrained 2D ResNet18 encoder, spacing-aware slice attention, U-Net decoder.
Drop-in replacement for model.py; preserves StrokeTransformer's public interface.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_channels), out_channels), nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_channels), out_channels), nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class StrokeTransformer(nn.Module):
    """Input [B,D,3,H,W]; seg [B,2,D,H,W]; cls [B,3]."""
    def __init__(self, dim=256, slice_layers=2, heads=4, pretrained=False,
                 chunk_size=2, **kwargs):
        super().__init__()
        try:
            from torchvision.models import resnet18, ResNet18_Weights
        except ImportError as exc:
            raise ImportError('V2 requires torchvision compatible with torch') from exc
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        encoder = resnet18(weights=weights)
        # Three HU windows use the original pretrained RGB convolution.
        self.stem = nn.Sequential(encoder.conv1, encoder.bn1, encoder.relu)
        self.pool = encoder.maxpool
        self.layer1 = encoder.layer1  # /4, 64
        self.layer2 = encoder.layer2  # /8, 128
        self.layer3 = encoder.layer3  # /16, 256
        self.layer4 = encoder.layer4  # /32, 512
        self.bottleneck = nn.Conv2d(512, dim, 1)
        self.slice = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout=0.1,
                                       batch_first=True, activation='gelu',
                                       norm_first=True),
            num_layers=slice_layers, enable_nested_tensor=False)
        self.pos_proj = nn.Linear(16, dim)
        self.dec4 = ConvBlock(dim + 256, 192)
        self.dec3 = ConvBlock(192 + 128, 128)
        self.dec2 = ConvBlock(128 + 64, 96)
        self.dec1 = ConvBlock(96 + 64, 64)
        self.dec0 = ConvBlock(64 + 3, 32)
        self.seg_head = nn.Conv2d(32, 2, 1)
        self.classifier = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 64),
                                        nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 3))
        self.chunk_size = chunk_size
        self.use_checkpoint = True

    def train(self, mode=True):
        super().train(mode)
        if mode:
            for module in self.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
        return self

    def _positions(self, b, d, device, spacing_z=None, positions=None):
        if positions is None:
            if spacing_z is None:
                spacing_z = torch.ones(b, device=device)
            positions = torch.arange(d, device=device)[None, :].float() * spacing_z[:, None]
        frequencies = torch.exp(torch.linspace(math.log(0.005), math.log(1.0), 8, device=device))
        angles = positions.unsqueeze(-1) * frequencies
        return self.pos_proj(torch.cat((angles.sin(), angles.cos()), dim=-1))

    @staticmethod
    def _up(x, skip, block):
        x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        return block(torch.cat((x, skip), dim=1))

    def _encode(self, x):
        s0 = self.stem(x)
        s1 = self.layer1(self.pool(s0))
        s2 = self.layer2(s1)
        s3 = self.layer3(s2)
        s4 = self.bottleneck(self.layer4(s3))
        return s0, s1, s2, s3, s4

    def _decode(self, x, s0, s1, s2, s3, s4, tokens):
        fused = s4 + tokens[:, :, None, None]
        y = self._up(fused, s3, self.dec4)
        y = self._up(y, s2, self.dec3)
        y = self._up(y, s1, self.dec2)
        y = self._up(y, s0, self.dec1)
        y = self._up(y, x, self.dec0)
        return self.seg_head(y)

    def forward(self, image, spacing_z=None, positions=None, valid=None, return_seg=True):
        from torch.utils.checkpoint import checkpoint
        b, d, c, h, w = image.shape
        if c != 3:
            raise ValueError('V3 expects three CT window channels')
        if valid is None:
            valid = torch.ones((b, d), dtype=torch.bool, device=image.device)
        x = image.reshape(b * d, 3, h, w)
        use_ckpt = self.training and self.use_checkpoint and torch.is_grad_enabled()
        encoded = []
        for chunk in x.split(self.chunk_size):
            if use_ckpt:
                encoded.append(checkpoint(self._encode, chunk, use_reentrant=False))
            else:
                encoded.append(self._encode(chunk))
        features = [torch.cat([part[j] for part in encoded], dim=0) for j in range(5)]
        s0, s1, s2, s3, s4 = features
        tokens = s4.mean(dim=(-2, -1)).reshape(b, d, -1)
        tokens = self.slice(tokens + self._positions(b, d, image.device, spacing_z, positions),
                            src_key_padding_mask=~valid)
        pooled = (tokens * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        output = {'cls_logits': self.classifier(pooled)}
        if return_seg:
            flat_tokens = tokens.reshape(b * d, -1)
            pieces = []
            for i in range(0, b * d, self.chunk_size):
                inputs = (x[i:i+self.chunk_size],
                          s0[i:i+self.chunk_size], s1[i:i+self.chunk_size],
                          s2[i:i+self.chunk_size], s3[i:i+self.chunk_size],
                          s4[i:i+self.chunk_size], flat_tokens[i:i+self.chunk_size])
                if use_ckpt:
                    pieces.append(checkpoint(self._decode, *inputs, use_reentrant=False))
                else:
                    pieces.append(self._decode(*inputs))
            logits = torch.cat(pieces, dim=0).reshape(b, d, 2, h, w)
            output['seg_logits'] = logits.permute(0, 2, 1, 3, 4).contiguous()
        return output


def lesion_volume_ml(mask, spacing_xy_mm, spacing_z_mm):
    return float(mask.sum()) * spacing_xy_mm ** 2 * spacing_z_mm / 1000.0


class StrokeMILClassifier(nn.Module):
    """Segmentation backbone with multi-scale, small-lesion-aware MIL.

    Input [B,P,D,3,H,W]; output cls_logits and patch_attention.
    Classification-specific weights do not alter the segmentation architecture.
    """
    def __init__(self, backbone, dim=256, finetune_layer4=False):
        super().__init__()
        self.backbone = backbone
        # Backbone is permanently frozen; train() below also holds its
        # BatchNorm and Transformer dropout in evaluation mode.
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        self.finetune_layer4 = finetune_layer4
        if finetune_layer4:
            for parameter in self.backbone.layer4.parameters():
                parameter.requires_grad_(True)
        # Local spatial maxima preserve focal signals lost by global averages.
        self.local_fusion = nn.Sequential(
            nn.LayerNorm(dim * 2), nn.Linear(dim * 2, dim),
            nn.GELU(), nn.LayerNorm(dim))
        self.attention = nn.Sequential(
            nn.Linear(dim, 128), nn.Tanh(), nn.Linear(128, 1))
        # Attention, max and mean bag statistics provide complementary signals.
        self.head = nn.Sequential(
            nn.LayerNorm(dim * 3), nn.Linear(dim * 3, 128),
            nn.GELU(), nn.Dropout(0.0), nn.Linear(128, 3))

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def _classification_chunk(self, x):
        # Checkpoint the entire slice encoder and pool inside the checkpoint.
        # Frozen prefix naturally has no graph; trainable stages retain gradients.
        x = self.backbone.layer1(self.backbone.pool(self.backbone.stem(x)))
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.bottleneck(self.backbone.layer4(x))
        return x.mean((-2, -1)), x.amax((-2, -1))

    def forward(self, image, positions, valid):
        b, patches, depth, channels, height, width = image.shape
        embeddings = []
        device = next(self.parameters()).device
        # Enforce eval even if caller forgot to invoke model.eval()/train().
        self.backbone.eval()
        from torch.utils.checkpoint import checkpoint
        spatial_trainable = any(p.requires_grad for name, p in self.backbone.named_parameters()
                                if name.split('.')[0] in ('layer2', 'layer3', 'layer4', 'bottleneck'))
        for patch_id in range(patches):
            x = image[:, patch_id].reshape(b * depth, channels, height, width)
            patch_pos = positions[:, patch_id].to(device)
            patch_valid = valid[:, patch_id].to(device)
            means, maxima = [], []
            # Keep checkpoint inputs on CPU; transfer again during recomputation.
            def encode(chunk):
                return self._classification_chunk(chunk.to(device))
            for chunk in x.split(self.backbone.chunk_size):
                if self.training and spatial_trainable and torch.is_grad_enabled():
                    mean, maximum = checkpoint(encode, chunk, use_reentrant=False)
                else:
                    mean, maximum = encode(chunk)
                means.append(mean)
                maxima.append(maximum)
            spatial_mean = torch.cat(means, dim=0).reshape(b, depth, -1)
            spatial_max = torch.cat(maxima, dim=0).reshape(b, depth, -1)
            tokens = self.backbone.slice(
                spatial_mean + self.backbone._positions(
                    b, depth, device, positions=patch_pos),
                src_key_padding_mask=~patch_valid)
            v = patch_valid.unsqueeze(-1)
            mean_token = (tokens * v).sum(1) / v.sum(1).clamp_min(1)
            local_max = spatial_max.masked_fill(~patch_valid[:, :, None],
                                                torch.finfo(spatial_max.dtype).min).amax(1)
            embeddings.append(torch.cat((mean_token, local_max), dim=-1))
        features = self.local_fusion(torch.stack(embeddings, dim=1))
        weights = self.attention(features).softmax(dim=1)
        attended = (features * weights).sum(1)
        pooled = torch.cat((attended, features.amax(1), features.mean(1)), dim=-1)
        return {'cls_logits': self.head(pooled),
                'patch_attention': weights.squeeze(-1)}
