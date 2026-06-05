import torch
from torch import nn
from torch.nn.modules.batchnorm import _BatchNorm
from mmcv.cnn import constant_init, normal_init

from core.utils.dropblock import DropBlock2D, LinearScheduler
from core.utils.layer_utils import get_norm
from .eca_module import ECALayer
from .coordatt_module import CoordAtt
from .triplet_attention_module import TripletAttention


def topk_pool_with_region(x, region, k=32):
    """
    Args:
        x: (B, F, M, P)
        region: (B, M, P)
        k: top k

    Returns:
        (B, F, M, topk)
    """
    featdim = x.shape[1]
    _, region_idx = torch.topk(region, k=k, dim=2)  # (B, M, k)
    index = region_idx.unsqueeze(1).repeat(1, featdim, 1, 1)  # (B, F, M, k)
    pooled = torch.gather(x, dim=3, index=index)
    return pooled


def topk_pool(x, k=32):
    """
    Args:
        x: (B, F, M, P)
        k: top k

    Returns:
        (B, F, M, topk)
    """
    _, idx = torch.topk(x, k=k, dim=3)  # (B, F, M, k)
    pooled = torch.gather(x, dim=3, index=idx)
    return pooled


class OneConv(nn.Module):
    """1x1 conv used by scale weighting branch."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=1, padding=0, dilation=1, bias=False
        )

    def forward(self, x):
        return self.conv(x)


class ASPPConv(nn.Sequential):
    """3x3 dilated conv branch."""

    def __init__(self, in_channels, out_channels, dilation, norm="GN", num_gn_groups=32):
        modules = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
                bias=False,
            ),
            get_norm(norm, out_channels, num_gn_groups=num_gn_groups),
            nn.ReLU(inplace=True),
        ]
        super().__init__(*modules)


class MFEBlock(nn.Module):
    """Multi-Features Extraction + Multi-scale Selective Fusion block."""

    def __init__(self, in_channels, atrous_rates=(2, 4, 8), norm="GN", num_gn_groups=32):
        super().__init__()
        out_channels = in_channels
        if len(tuple(atrous_rates)) != 3:
            raise ValueError(f"MFEBlock expects 3 atrous rates, got: {atrous_rates}")
        rate1, rate2, rate3 = tuple(atrous_rates)
        self.layer1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, dilation=1, bias=False),
            get_norm(norm, out_channels, num_gn_groups=num_gn_groups),
            nn.ReLU(inplace=True),
        )
        self.layer2 = ASPPConv(
            in_channels, out_channels, rate1, norm=norm, num_gn_groups=num_gn_groups
        )
        self.layer3 = ASPPConv(
            in_channels, out_channels, rate2, norm=norm, num_gn_groups=num_gn_groups
        )
        self.layer4 = ASPPConv(
            in_channels, out_channels, rate3, norm=norm, num_gn_groups=num_gn_groups
        )
        self.project = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 1, bias=False),
            get_norm(norm, out_channels, num_gn_groups=num_gn_groups),
            nn.ReLU(inplace=True),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.softmax = nn.Softmax(dim=2)
        self.sigmoid = nn.Sigmoid()
        self.se1 = OneConv(in_channels, in_channels)
        self.se2 = OneConv(in_channels, in_channels)
        self.se3 = OneConv(in_channels, in_channels)
        self.se4 = OneConv(in_channels, in_channels)

    def forward(self, x):
        y0 = self.layer1(x)
        y1 = self.layer2(y0 + x)
        y2 = self.layer3(y1 + x)
        y3 = self.layer4(y2 + x)

        y0_weight = self.se1(self.gap(y0))
        y1_weight = self.se2(self.gap(y1))
        y2_weight = self.se3(self.gap(y2))
        y3_weight = self.se4(self.gap(y3))

        weight = torch.cat([y0_weight, y1_weight, y2_weight, y3_weight], dim=2)
        weight = self.softmax(self.sigmoid(weight))

        y0_weight = weight[:, :, 0:1, :]
        y1_weight = weight[:, :, 1:2, :]
        y2_weight = weight[:, :, 2:3, :]
        y3_weight = weight[:, :, 3:4, :]

        x_att = y0_weight * y0 + y1_weight * y1 + y2_weight * y2 + y3_weight * y3
        return self.project(x_att + x)


class ConvPnPNetMFE(nn.Module):
    """ConvPnPNet with an optional MFE block inserted after the first downsampling block."""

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
        use_coordatt=False,
        coordatt_reduction=32,
        use_tripletatt=False,
        tripletatt_no_spatial=False,
        use_mfe=False,
        mfe_atrous_rates=(2, 4, 8),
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
        self.use_coordatt = use_coordatt
        self.use_tripletatt = use_tripletatt
        enabled_attentions = sum([self.use_eca, self.use_coordatt, self.use_tripletatt])
        if enabled_attentions > 1:
            raise ValueError(
                "USE_ECA, USE_COORDATT and USE_TRIPLETATT are mutually exclusive. Please enable only one."
            )
        if use_eca:
            self.eca = ECALayer(channel=nIn, k_size=eca_k_size)
        if use_coordatt:
            self.coordatt = CoordAtt(
                inp=nIn,
                oup=nIn,
                reduction=coordatt_reduction,
            )
        if use_tripletatt:
            self.tripletatt = TripletAttention(no_spatial=tripletatt_no_spatial)

        self.use_mfe = use_mfe
        if use_mfe:
            if len(tuple(mfe_atrous_rates)) != 3:
                raise ValueError(
                    f"ConvPnPNetMFE expects MFE_ATROUS_RATES with 3 values, got: {mfe_atrous_rates}"
                )
            self.mfe = MFEBlock(
                in_channels=featdim,
                atrous_rates=mfe_atrous_rates,
                norm=norm,
                num_gn_groups=num_gn_groups,
            )
            # Start with a conservative residual weight so the new branch
            # refines the baseline feature instead of overwhelming it.
            self.mfe_res_scale = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))
        if use_tripletatt:
            # Keep triplet attention as a conservative residual refinement.
            self.tripletatt_res_scale = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))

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

    def forward(self, coor_feat, region=None, extents=None, mask_attention=None, region_fps=None):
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
                f"ConvPnPNetMFE channel mismatch before conv tower: got {x.shape[1]}, "
                f"expected {self.nIn}. Check WITH_2D_COORD/REGION_ATTENTION/MASK_ATTENTION config."
            )

        if self.drop_prob > 0:
            self.dropblock.step()
            x = self.dropblock(x)

        if self.use_coordatt:
            x = self.coordatt(x)
        elif self.use_eca:
            x = self.eca(x)

        for layer in self.features[:3]:
            x = layer(x)

        if self.use_mfe:
            # Residual insertion to preserve baseline behavior when MFE is noisy.
            # x = x + self.mfe(x)
            x = x + self.mfe_res_scale * self.mfe(x)

        if self.use_tripletatt:
            x = x + self.tripletatt_res_scale * self.tripletatt(x)

        for layer in self.features[3:]:
            x = layer(x)

        x = x.view(-1, self.featdim * 8 * 8)
        x = self.act(self.fc1(x))
        x = self.act(self.fc2(x))
        rot = self.fc_r(x)
        t = self.fc_t(x)
        return rot, t
