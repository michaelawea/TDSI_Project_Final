import torch
import torch.nn as nn
import torch.nn.functional as F
from convkan import ConvKAN

from .utils import dice_coefficient


class KANDoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            ConvKAN(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.1, inplace=True),
            ConvKAN(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class KANUNet(nn.Module):
    """Dynamic-size U-Net style model with KAN encoders and CNN decoders."""

    def __init__(
        self,
        num_in_ch: int = 4,
        num_out_ch: int = 1,
        base_ch: int = 64,
        num_stages: int = 3,
        scale: int = 4,
    ):
        super().__init__()
        if num_stages < 1:
            raise ValueError("num_stages must be >= 1")
        self.scale = scale

        self.enc_blocks = nn.ModuleList()
        self.pools = nn.ModuleList()

        in_ch = num_in_ch
        channels = []
        for i in range(num_stages):
            out_ch = base_ch * (2**i)
            self.enc_blocks.append(KANDoubleConv(in_ch, out_ch))
            channels.append(out_ch)
            if i < num_stages - 1:
                self.pools.append(nn.MaxPool2d(2))
            in_ch = out_ch

        bottleneck_ch = channels[-1] * 2
        self.bottleneck = KANDoubleConv(channels[-1], bottleneck_ch)

        self.upconvs = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        dec_in_ch = bottleneck_ch
        for ch in reversed(channels[:-1]):
            self.upconvs.append(nn.ConvTranspose2d(dec_in_ch, ch, kernel_size=2, stride=2))
            self.dec_blocks.append(DoubleConv(ch * 2, ch))
            dec_in_ch = ch

        self.pre_sr = nn.Conv2d(channels[0], channels[0] // 2, kernel_size=3, padding=1)
        self.out_conv = nn.Conv2d(channels[0] // 2, num_out_ch, kernel_size=1)

    def forward(self, x):
        shortcuts = []
        out = x
        pool_idx = 0
        for idx, enc in enumerate(self.enc_blocks):
            out = enc(out)
            shortcuts.append(out)
            if idx < len(self.enc_blocks) - 1:
                out = self.pools[pool_idx](out)
                pool_idx += 1

        out = self.bottleneck(out)
        for up, dec, skip in zip(self.upconvs, self.dec_blocks, reversed(shortcuts[:-1])):
            out = up(out)
            if out.shape[-2:] != skip.shape[-2:]:
                diff_h = skip.shape[-2] - out.shape[-2]
                diff_w = skip.shape[-1] - out.shape[-1]
                out = F.pad(out, (0, diff_w, 0, diff_h))
            out = torch.cat([out, skip], dim=1)
            out = dec(out)

        feats = self.pre_sr(out)
        feats = F.interpolate(feats, scale_factor=self.scale, mode="bilinear", align_corners=False)
        logits = self.out_conv(feats)
        return logits


class DiceLoss(nn.Module):
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = torch.sigmoid(pred)
        return 1.0 - dice_coefficient(pred, target)


def build_generator(**kwargs) -> nn.Module:
    return KANUNet(**kwargs)


def build_losses():
    bce = nn.BCEWithLogitsLoss()
    dice = DiceLoss()
    return bce, dice


__all__ = ["KANUNet", "build_generator", "build_losses"]
