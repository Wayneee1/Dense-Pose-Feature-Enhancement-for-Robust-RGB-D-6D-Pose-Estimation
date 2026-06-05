import torch
from torch import nn
from torch.nn.modules.batchnorm import _BatchNorm
from mmcv.cnn import constant_init, normal_init


class TwoInputGFU(nn.Module):
    """A lightweight two-branch gated fusion block for BCHW features."""

    def __init__(self, in_channels_1, in_channels_2, out_channels):
        super().__init__()
        self.proj_1 = nn.Conv2d(in_channels_1, out_channels, kernel_size=1, bias=False)
        self.proj_2 = nn.Conv2d(in_channels_2, out_channels, kernel_size=1, bias=False)
        self.gate_1 = nn.Conv2d(in_channels_1, out_channels, kernel_size=1, bias=True)
        self.gate_2 = nn.Conv2d(in_channels_2, out_channels, kernel_size=1, bias=False)
        self.sigmoid = nn.Sigmoid()

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                normal_init(m, std=0.001)
            elif isinstance(m, (_BatchNorm, nn.GroupNorm)):
                constant_init(m, 1)

    def forward(self, feat_1, feat_2):
        gate = self.sigmoid(self.gate_1(feat_1) + self.gate_2(feat_2))
        feat_1 = self.proj_1(feat_1)
        feat_2 = self.proj_2(feat_2)
        return gate * feat_1 + (1.0 - gate) * feat_2
