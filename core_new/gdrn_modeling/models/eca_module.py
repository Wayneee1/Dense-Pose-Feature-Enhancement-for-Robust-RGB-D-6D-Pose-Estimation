import math
import torch
from torch import nn


class ECALayer(nn.Module):
    """Efficient Channel Attention (ECA-Net, CVPR 2020).

    Lightweight channel attention using 1D convolution across channels,
    avoiding the dimensionality reduction in SE-Net that loses
    inter-channel interaction information.

    Args:
        channel: Number of input channels. Used for adaptive kernel size
                 computation when k_size is None.
        k_size:  1D conv kernel size. If None, computed adaptively from
                 channel count via k = |log2(C)/gamma + b/gamma|_odd.
        gamma:   Mapping parameter for adaptive kernel size (default 2).
        b:       Mapping parameter for adaptive kernel size (default 1).
    """

    def __init__(self, channel, k_size=None, gamma=2, b=1):
        super().__init__()
        if k_size is None:
            t = int(abs(math.log2(channel) / gamma + b / gamma))
            k_size = t if t % 2 else t + 1
            k_size = max(k_size, 3)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(
            1, 1, kernel_size=k_size,
            padding=(k_size - 1) // 2, bias=False
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)                                         # (B, C, 1, 1)
        y = self.conv(
            y.squeeze(-1).transpose(-1, -2)                          # (B, 1, C)
        ).transpose(-1, -2).unsqueeze(-1)                            # (B, C, 1, 1)
        y = self.sigmoid(y)
        return x * y.expand_as(x)
