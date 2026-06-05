import torch
from torch import nn
from torch.nn.modules.batchnorm import _BatchNorm
from mmcv.cnn import constant_init, normal_init

from core.utils.dropblock import DropBlock2D, LinearScheduler
from core.utils.layer_utils import get_norm
from .eca_module import ECALayer


class OneConv(nn.Module):
    """1x1 conv used by the scale-weighting branch."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=1, padding=0, dilation=1, bias=False
        )

    def forward(self, x):
        return self.conv(x)


class MSFBlock(nn.Module):
    """Parallel multi-scale selective fusion block."""

    def __init__(self, in_channels, dilations=(1, 2, 3, 5), norm="GN", num_gn_groups=32):
        super().__init__()
        out_channels = in_channels
        if len(tuple(dilations)) != 4:
            raise ValueError(f"MSFBlock expects 4 dilation values, got: {dilations}")

        d0, d1, d2, d3 = tuple(dilations)
        self.branch0 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=d0, dilation=d0, bias=False),
            get_norm(norm, out_channels, num_gn_groups=num_gn_groups),
            nn.ReLU(inplace=True),
        )
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=d1, dilation=d1, bias=False),
            get_norm(norm, out_channels, num_gn_groups=num_gn_groups),
            nn.ReLU(inplace=True),
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=d2, dilation=d2, bias=False),
            get_norm(norm, out_channels, num_gn_groups=num_gn_groups),
            nn.ReLU(inplace=True),
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=d3, dilation=d3, bias=False),
            get_norm(norm, out_channels, num_gn_groups=num_gn_groups),
            nn.ReLU(inplace=True),
        )

        self.project = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 1, bias=False),
            get_norm(norm, out_channels, num_gn_groups=num_gn_groups),
            nn.ReLU(inplace=True),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.softmax = nn.Softmax(dim=2)
        self.sigmoid = nn.Sigmoid()
        self.se0 = OneConv(in_channels, in_channels)
        self.se1 = OneConv(in_channels, in_channels)
        self.se2 = OneConv(in_channels, in_channels)
        self.se3 = OneConv(in_channels, in_channels)

    def forward(self, x):
        # Parallel branches: each branch observes the same feature map.
        y0 = self.branch0(x)
        y1 = self.branch1(x)
        y2 = self.branch2(x)
        y3 = self.branch3(x)

        y0_weight = self.se0(self.gap(y0))
        y1_weight = self.se1(self.gap(y1))
        y2_weight = self.se2(self.gap(y2))
        y3_weight = self.se3(self.gap(y3))

        weight = torch.cat([y0_weight, y1_weight, y2_weight, y3_weight], dim=2)
        weight = self.softmax(self.sigmoid(weight))

        y0_weight = weight[:, :, 0:1, :]
        y1_weight = weight[:, :, 1:2, :]
        y2_weight = weight[:, :, 2:3, :]
        y3_weight = weight[:, :, 3:4, :]

        x_att = y0_weight * y0 + y1_weight * y1 + y2_weight * y2 + y3_weight * y3
        return self.project(x_att)


class ConvPnPNetMSF(nn.Module):
    """ConvPnPNet with an optional MSF block inserted after the first downsampling block."""

    def __init__(
        self,
        nIn,
        featdim=128,
        rot_dim=4,
        num_layers=3,
        norm="GN",
        num_gn_groups=32,
        num_regions=8,
        drop_prob=0.0,
        dropblock_size=5,
        mask_attention_type="none",
        use_eca=False,
        eca_k_size=None,
        use_msf=False,
        msf_dilations=(1, 2, 3, 5),
    ):
        super().__init__()
        self.featdim = featdim
        self.num_regions = num_regions
        self.mask_attention_type = mask_attention_type
        self.drop_prob = drop_prob
        self.dropblock = LinearScheduler(
            DropBlock2D(drop_prob=drop_prob, block_size=dropblock_size),
            start_value=0.0,
            stop_value=drop_prob,
            nr_steps=5000,
        )

        # Keep behavior aligned with existing repository baseline implementation.
        nIn = 43

        self.use_eca = use_eca
        if use_eca:
            self.eca = ECALayer(channel=nIn, k_size=eca_k_size)

        self.use_msf = use_msf
        if use_msf:
            self.msf = MSFBlock(
                in_channels=featdim,
                dilations=msf_dilations,
                norm=norm,
                num_gn_groups=num_gn_groups,
            )
            # Conservative initialization avoids disrupting the baseline path early.
            self.msf_res_scale = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))

        assert num_layers >= 3, num_layers
        self.features = nn.ModuleList()
        for i in range(3):
            _in_channels = nIn if i == 0 else featdim
            self.features.append(
                nn.Conv2d(
                    _in_channels, featdim, kernel_size=3, stride=2, padding=1, bias=False
                )
            )
            self.features.append(get_norm(norm, featdim, num_gn_groups=num_gn_groups))
            self.features.append(nn.ReLU(inplace=True))
        for _ in range(num_layers - 3):
            self.features.append(
                nn.Conv2d(featdim, featdim, kernel_size=3, stride=1, padding=1, bias=False)
            )
            self.features.append(get_norm(norm, featdim, num_gn_groups=num_gn_groups))
            self.features.append(nn.ReLU(inplace=True))

        self.fc1 = nn.Linear(featdim * 8 * 8, 1024)
        self.fc2 = nn.Linear(1024, 256)
        self.fc_r = nn.Linear(256, rot_dim)
        self.fc_t = nn.Linear(256, 3)
        self.act = nn.LeakyReLU(0.1, inplace=True)
        self.nIn = nIn

        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Conv1d)):
                normal_init(m, std=0.001)
            elif isinstance(m, (_BatchNorm, nn.GroupNorm)):
                constant_init(m, 1)
            elif isinstance(m, nn.ConvTranspose2d):
                normal_init(m, std=0.001)
            elif isinstance(m, nn.Linear):
                normal_init(m, std=0.001)
        normal_init(self.fc_r, std=0.01)
        normal_init(self.fc_t, std=0.01)

    def forward(self, coor_feat, region=None, extents=None, mask_attention=None):
        bs, in_c, _, _ = coor_feat.shape
        if in_c in [3, 5, 6, 8]:
            coor_feat[:, :3, :, :] = (coor_feat[:, :3, :, :] - 0.5) * extents.view(bs, 3, 1, 1)

        if region is not None:
            x = torch.cat([coor_feat, region], dim=1)
        else:
            x = coor_feat

        if self.mask_attention_type != "none":
            assert mask_attention is not None
            if self.mask_attention_type == "mul":
                x = x * mask_attention
            elif self.mask_attention_type == "concat":
                x = torch.cat([x, mask_attention], dim=1)
            else:
                raise ValueError(f"Wrong mask attention type: {self.mask_attention_type}")

        if x.shape[1] != self.nIn:
            raise ValueError(
                f"ConvPnPNetMSF channel mismatch before conv tower: got {x.shape[1]}, "
                f"expected {self.nIn}. Check WITH_2D_COORD/REGION_ATTENTION/MASK_ATTENTION config."
            )

        if self.drop_prob > 0:
            self.dropblock.step()
            x = self.dropblock(x)

        for layer in self.features[:3]:
            x = layer(x)

        if self.use_eca:
            x = self.eca(x)

        if self.use_msf:
            x = x + self.msf_res_scale * self.msf(x)

        for layer in self.features[3:]:
            x = layer(x)

        x = x.view(-1, self.featdim * 8 * 8)
        x = self.act(self.fc1(x))
        x = self.act(self.fc2(x))
        rot = self.fc_r(x)
        t = self.fc_t(x)
        return rot, t
