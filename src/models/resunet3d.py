"""R0 backbone: 3D residual U-Net following SegGuidedNet Section 3.2.2 (see reports/r0-spec.md)."""
import torch
from torch import nn


class ResConvBlock(nn.Module):
    """Two conv-InstanceNorm layers plus a shortcut: output = activation(change + input)."""

    def __init__(self, c_in, c_out, dropout):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv3d(c_in, c_out, 3, padding=1), nn.InstanceNorm3d(c_out, affine=True),
            nn.LeakyReLU(0.01, inplace=True), nn.Dropout3d(dropout),
            nn.Conv3d(c_out, c_out, 3, padding=1), nn.InstanceNorm3d(c_out, affine=True))
        # The shortcut can only be added if both sides have the same number of channels.
        self.project = nn.Identity() if c_in == c_out else nn.Conv3d(c_in, c_out, 1)
        self.act = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x):
        return self.act(self.body(x) + self.project(x))


class Up(nn.Module):
    """Double the size, join the encoder's features (skip), then refine."""

    def __init__(self, c_in, c_out, dropout):
        super().__init__()
        self.up = nn.ConvTranspose3d(c_in, c_out, 2, stride=2)
        self.block = ResConvBlock(2 * c_out, c_out, dropout)

    def forward(self, x, skip):
        return self.block(torch.cat([self.up(x), skip], dim=1))


class ResUNet3D(nn.Module):
    def __init__(self, in_channels=4, out_channels=4, widths=(32, 64, 128, 256), bottleneck=320, dropout=0.1):
        super().__init__()
        w = list(widths)
        self.encoders = nn.ModuleList(ResConvBlock(i, o, dropout) for i, o in zip([in_channels] + w, w))
        self.pool = nn.MaxPool3d(2)
        self.bottleneck = ResConvBlock(w[-1], bottleneck, dropout)
        self.decoders = nn.ModuleList(Up(i, o, dropout) for i, o in zip([bottleneck] + w[:0:-1], w[::-1]))
        self.head = nn.Conv3d(w[0], out_channels, 1)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d)):
            nn.init.kaiming_normal_(m.weight, a=0.01, nonlinearity='leaky_relu')
            nn.init.zeros_(m.bias)

    def forward(self, x):
        factor = 2 ** len(self.encoders)
        if any(s % factor for s in x.shape[2:]):
            raise ValueError(f'Every side must be divisible by {factor}, got {tuple(x.shape[2:])}')
        skips = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for decoder, skip in zip(self.decoders, reversed(skips)):
            x = decoder(x, skip)
        return self.head(x)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
