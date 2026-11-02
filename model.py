"""V3: pretrained 2D ResNet18 encoder, spacing-aware slice attention, U-Net decoder.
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
