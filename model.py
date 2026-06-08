"""IS-Net (DIS) architecture for high-accuracy dichotomous image segmentation.

Reference:
    Qin, X. et al. "Highly Accurate Dichotomous Image Segmentation", ECCV 2022.
    Adapted from the official implementation at https://github.com/xuebinqin/DIS.

Only the segmentation network (`ISNetDIS`) is implemented here; this is the
weight-compatible model for inference and fine-tuning. The auxiliary GT-encoder
used during the original IS-Net pre-training is not required for fine-tuning on
new data and is omitted.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


def _upsample_like(src: torch.Tensor, tar: torch.Tensor) -> torch.Tensor:
    return F.interpolate(src, size=tar.shape[2:], mode="bilinear", align_corners=False)


class REBNCONV(nn.Module):
    def __init__(self, in_ch: int = 3, out_ch: int = 3, dirate: int = 1, stride: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, padding=dirate, dilation=dirate, stride=stride)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class _RSU(nn.Module):
    """Generic Residual U-block (RSU-N) used throughout U2-Net / IS-Net.

    For an RSU-N block there are ``N`` encoder convs total: ``N-1`` regular
    convs at progressively halved resolutions (with ``N-2`` max-pools between
    them) plus a final dilated "bottleneck" conv at the same resolution as the
    deepest pooled feature. The decoder mirrors the encoder with ``N-1`` convs.
    """

    def __init__(self, depth: int, in_ch: int, mid_ch: int, out_ch: int):
        super().__init__()
        assert depth >= 4, "RSU depth must be >= 4"
        self.depth = depth  # N (e.g. 7 for RSU7)

        self.rebnconvin = REBNCONV(in_ch, out_ch, dirate=1)

        # Encoder: depth-1 regular convs at decreasing resolutions, then a
        # dilated bottleneck at the deepest resolution.
        self.enc = nn.ModuleList()
        self.pools = nn.ModuleList()
        self.enc.append(REBNCONV(out_ch, mid_ch, dirate=1))
        for _ in range(depth - 2):
            self.pools.append(nn.MaxPool2d(2, stride=2, ceil_mode=True))
            self.enc.append(REBNCONV(mid_ch, mid_ch, dirate=1))
        self.bottleneck = REBNCONV(mid_ch, mid_ch, dirate=2)

        # Decoder: depth-1 convs. The last one outputs out_ch.
        self.dec = nn.ModuleList()
        for i in range(depth - 1):
            out_c = out_ch if i == depth - 2 else mid_ch
            self.dec.append(REBNCONV(mid_ch * 2, out_c, dirate=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hxin = self.rebnconvin(x)

        # Encoder pass: depth-1 regular features at decreasing resolutions.
        feats = [self.enc[0](hxin)]
        for i in range(self.depth - 2):
            h = self.pools[i](feats[-1])
            feats.append(self.enc[i + 1](h))

        # Dilated bottleneck at the same resolution as the deepest feature.
        b = self.bottleneck(feats[-1])

        # Decoder pass: first concat is bottleneck + deepest feature (same res).
        d = b
        for i in range(self.depth - 1):
            skip = feats[self.depth - 2 - i]
            d = self.dec[i](torch.cat((d, skip), dim=1))
            if i < self.depth - 2:
                d = _upsample_like(d, feats[self.depth - 3 - i])

        return d + hxin


class _RSU4F(nn.Module):
    """RSU block with no pooling, only dilation. Used at the deepest stages."""

    def __init__(self, in_ch: int, mid_ch: int, out_ch: int):
        super().__init__()
        self.rebnconvin = REBNCONV(in_ch, out_ch, dirate=1)
        self.rebnconv1 = REBNCONV(out_ch, mid_ch, dirate=1)
        self.rebnconv2 = REBNCONV(mid_ch, mid_ch, dirate=2)
        self.rebnconv3 = REBNCONV(mid_ch, mid_ch, dirate=4)
        self.rebnconv4 = REBNCONV(mid_ch, mid_ch, dirate=8)

        self.rebnconv3d = REBNCONV(mid_ch * 2, mid_ch, dirate=4)
        self.rebnconv2d = REBNCONV(mid_ch * 2, mid_ch, dirate=2)
        self.rebnconv1d = REBNCONV(mid_ch * 2, out_ch, dirate=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hxin = self.rebnconvin(x)
        hx1 = self.rebnconv1(hxin)
        hx2 = self.rebnconv2(hx1)
        hx3 = self.rebnconv3(hx2)
        hx4 = self.rebnconv4(hx3)
        hx3d = self.rebnconv3d(torch.cat((hx4, hx3), 1))
        hx2d = self.rebnconv2d(torch.cat((hx3d, hx2), 1))
        hx1d = self.rebnconv1d(torch.cat((hx2d, hx1), 1))
        return hx1d + hxin


# ---------------------------------------------------------------------------
# IS-Net (DIS) main segmentation network
# ---------------------------------------------------------------------------


class ISNetDIS(nn.Module):
    """IS-Net segmentation network.

    Output is a list of 6 deeply-supervised side maps (logits) at the full input
    resolution. ``side[0]`` is the primary high-resolution prediction; the other
    five are auxiliary side outputs used by the multi-scale training loss.
    """

    def __init__(self, in_ch: int = 3, out_ch: int = 1):
        super().__init__()

        # Initial conv to map RGB -> 64 channels at 1/2 resolution
        self.conv_in = nn.Conv2d(in_ch, 64, 3, stride=2, padding=1)
        self.pool_in = nn.MaxPool2d(2, stride=2, ceil_mode=True)

        # Encoder stages
        self.stage1 = _RSU(7, 64, 32, 64)
        self.pool12 = nn.MaxPool2d(2, stride=2, ceil_mode=True)
        self.stage2 = _RSU(6, 64, 32, 128)
        self.pool23 = nn.MaxPool2d(2, stride=2, ceil_mode=True)
        self.stage3 = _RSU(5, 128, 64, 256)
        self.pool34 = nn.MaxPool2d(2, stride=2, ceil_mode=True)
        self.stage4 = _RSU(4, 256, 128, 512)
        self.pool45 = nn.MaxPool2d(2, stride=2, ceil_mode=True)
        self.stage5 = _RSU4F(512, 256, 512)
        self.pool56 = nn.MaxPool2d(2, stride=2, ceil_mode=True)
        self.stage6 = _RSU4F(512, 256, 512)

        # Decoder stages
        self.stage5d = _RSU4F(1024, 256, 512)
        self.stage4d = _RSU(4, 1024, 128, 256)
        self.stage3d = _RSU(5, 512, 64, 128)
        self.stage2d = _RSU(6, 256, 32, 64)
        self.stage1d = _RSU(7, 128, 16, 64)

        # Side outputs
        self.side1 = nn.Conv2d(64, out_ch, 3, padding=1)
        self.side2 = nn.Conv2d(64, out_ch, 3, padding=1)
        self.side3 = nn.Conv2d(128, out_ch, 3, padding=1)
        self.side4 = nn.Conv2d(256, out_ch, 3, padding=1)
        self.side5 = nn.Conv2d(512, out_ch, 3, padding=1)
        self.side6 = nn.Conv2d(512, out_ch, 3, padding=1)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        hx = x
        hxin = self.conv_in(hx)

        hx1 = self.stage1(hxin)
        hx = self.pool12(hx1)
        hx2 = self.stage2(hx)
        hx = self.pool23(hx2)
        hx3 = self.stage3(hx)
        hx = self.pool34(hx3)
        hx4 = self.stage4(hx)
        hx = self.pool45(hx4)
        hx5 = self.stage5(hx)
        hx = self.pool56(hx5)
        hx6 = self.stage6(hx)

        hx6up = _upsample_like(hx6, hx5)
        hx5d = self.stage5d(torch.cat((hx6up, hx5), 1))
        hx5dup = _upsample_like(hx5d, hx4)
        hx4d = self.stage4d(torch.cat((hx5dup, hx4), 1))
        hx4dup = _upsample_like(hx4d, hx3)
        hx3d = self.stage3d(torch.cat((hx4dup, hx3), 1))
        hx3dup = _upsample_like(hx3d, hx2)
        hx2d = self.stage2d(torch.cat((hx3dup, hx2), 1))
        hx2dup = _upsample_like(hx2d, hx1)
        hx1d = self.stage1d(torch.cat((hx2dup, hx1), 1))

        d1 = _upsample_like(self.side1(hx1d), x)
        d2 = _upsample_like(self.side2(hx2d), x)
        d3 = _upsample_like(self.side3(hx3d), x)
        d4 = _upsample_like(self.side4(hx4d), x)
        d5 = _upsample_like(self.side5(hx5d), x)
        d6 = _upsample_like(self.side6(hx6), x)

        return [d1, d2, d3, d4, d5, d6]


# ---------------------------------------------------------------------------
# Convenience loaders
# ---------------------------------------------------------------------------


def build_isnet(pretrained_path: str | None = None, device: str | torch.device = "cpu") -> ISNetDIS:
    """Instantiate IS-Net and optionally load pretrained weights.

    The official weights file is ``isnet-general-use.pth`` (DIS v1) or
    ``isnet.pth``. Both contain a flat ``state_dict`` compatible with
    :class:`ISNetDIS`. Mismatched keys (e.g. an auxiliary GT-encoder) are
    ignored with ``strict=False``.
    """
    model = ISNetDIS(in_ch=3, out_ch=1)
    if pretrained_path:
        state = torch.load(pretrained_path, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        # Strip a possible "module." prefix from DataParallel checkpoints.
        state = {k.replace("module.", "", 1): v for k, v in state.items()}
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing:
            print(f"[isnet] missing keys: {len(missing)} (first: {missing[:3]})")
        if unexpected:
            print(f"[isnet] unexpected keys: {len(unexpected)} (first: {unexpected[:3]})")
    return model.to(device)
