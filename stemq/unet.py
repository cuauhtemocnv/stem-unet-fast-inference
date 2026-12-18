"""U-Net used for depth-resolved defect segmentation from STEM focal series.

Input : [B, 19, 201, 201]  19 consecutive defocus images, each min-max normalised to [0, 1]
Output: [B, 19, 201, 201]  per-slice defect logits (sigmoid -> probability)

Same layer names as the training code, so the original checkpoints load directly.  The training class had an
extra `return_encoder` flag; it is dropped here because control flow on an argument breaks FX tracing.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1), nn.BatchNorm2d(out_c), nn.ReLU(inplace=False),
            nn.Conv2d(out_c, out_c, 3, padding=1), nn.BatchNorm2d(out_c), nn.ReLU(inplace=False),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, in_channels: int = 19, out_channels: int = 19, base_filters: int = 64):
        super().__init__()
        b = base_filters
        self.dconv_down1 = DoubleConv(in_channels, b)
        self.dconv_down2 = DoubleConv(b, 2 * b)
        self.dconv_down3 = DoubleConv(2 * b, 4 * b)
        self.maxpool = nn.MaxPool2d(2)
        self.dconv_up2 = DoubleConv(4 * b + 2 * b, 2 * b)
        self.dconv_up1 = DoubleConv(2 * b + b, b)
        self.conv_last = nn.Conv2d(b, out_channels, 1)

    def forward(self, x):
        conv1 = self.dconv_down1(x)
        conv2 = self.dconv_down2(self.maxpool(conv1))
        x = self.dconv_down3(self.maxpool(conv2))
        x = F.interpolate(x, size=conv2.shape[2:], mode="bilinear", align_corners=True)
        x = self.dconv_up2(torch.cat([x, conv2], dim=1))
        x = F.interpolate(x, size=conv1.shape[2:], mode="bilinear", align_corners=True)
        x = self.dconv_up1(torch.cat([x, conv1], dim=1))
        return self.conv_last(x)


def load_fp32(ckpt_path: str) -> UNet:
    """Load a training checkpoint ({'state_dict', 'config'}) or a plain state_dict into an eval-mode FP32 UNet."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck.get("state_dict", ck) if isinstance(ck, dict) else ck
    cfg = ck.get("config", {}) if isinstance(ck, dict) else {}
    m = UNet(cfg.get("in_channels", 19), cfg.get("out_channels", 19), cfg.get("base_filters", 64))
    m.load_state_dict(sd)
    return m.eval()


# conv layers in forward order (used for mixed precision and the sensitivity scan)
CONV_LAYERS = [f"{blk}.net.{i}" for blk in ("dconv_down1", "dconv_down2", "dconv_down3", "dconv_up2", "dconv_up1") for i in (0, 3)] + ["conv_last"]
