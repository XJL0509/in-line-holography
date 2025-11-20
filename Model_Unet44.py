


import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ======================================================================
# DWT, IWT, ConvBlock
# ======================================================================

def dwt_init(x):
    """ 2D Haar Wavelet Forward Transform """
    x01 = x[:, :, 0::2, :] / 2
    x02 = x[:, :, 1::2, :] / 2
    x1 = x01[:, :, :, 0::2]
    x2 = x02[:, :, :, 0::2]
    x3 = x01[:, :, :, 1::2]
    x4 = x02[:, :, :, 1::2]
    x_LL = x1 + x2 + x3 + x4
    x_HL = -x1 - x2 + x3 + x4
    x_LH = -x1 + x2 - x3 + x4
    x_HH = x1 - x2 - x3 + x4
    return torch.cat((x_LL, x_HL, x_LH, x_HH), 1)


def iwt_init(x):
    """ 2D Haar Wavelet Inverse Transform """
    r = 2
    in_batch, in_channel, in_height, in_width = x.size()
    out_batch, out_channel, out_height, out_width = in_batch, int(
        in_channel / (r ** 2)), r * in_height, r * in_width
    x1 = x[:, 0:out_channel, :, :] / 2
    x2 = x[:, out_channel:out_channel * 2, :, :] / 2
    x3 = x[:, out_channel * 2:out_channel * 3, :, :] / 2
    x4 = x[:, out_channel * 3:out_channel * 4, :, :] / 2
    h = torch.zeros([out_batch, out_channel, out_height, out_width], dtype=x.dtype, device=x.device)
    h[:, :, 0::2, 0::2] = x1 - x2 - x3 + x4
    h[:, :, 1::2, 0::2] = x1 - x2 + x3 - x4
    h[:, :, 0::2, 1::2] = x1 + x2 - x3 - x4
    h[:, :, 1::2, 1::2] = x1 + x2 + x3 + x4
    return h


class DWT(nn.Module):
    def __init__(self):
        super(DWT, self).__init__()

    def forward(self, x):
        return dwt_init(x)


class IWT(nn.Module):
    def __init__(self):
        super(IWT, self).__init__()

    def forward(self, x):
        return iwt_init(x)


def conv_block(in_channels, out_channels):

    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.LeakyReLU(0.1, inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.LeakyReLU(0.1, inplace=True)
    )




class ChannelAttention(nn.Module):


    def __init__(self, in_channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)


        mid_channels = max(1, in_channels // reduction)

        self.fc = nn.Sequential(
            nn.Linear(in_channels, mid_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid_channels, in_channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()


        avg_out = self.fc(self.avg_pool(x).view(b, c))
        max_out = self.fc(self.max_pool(x).view(b, c))


        out = avg_out + max_out
        out = self.sigmoid(out).view(b, c, 1, 1)

        return x * out.expand_as(x)


class SpatialAttention(nn.Module):


    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        padding = (kernel_size - 1) // 2
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)


        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)

        return self.sigmoid(x)


class CBAM(nn.Module):
    """CBAM (Convolutional Block Attention Module)"""

    def __init__(self, in_channels, reduction=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.channel_attention = ChannelAttention(in_channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.channel_attention(x)
        x = x * self.spatial_attention(x)
        return x




class ImprovedMWCNN(nn.Module):
    def __init__(self, in_channels=1, out_channels=2, fnum=32):
        super(ImprovedMWCNN, self).__init__()

        self.dwt = DWT()
        self.iwt = IWT()


        self.e_conv1 = conv_block(in_channels, fnum)
        self.e_conv2 = conv_block(fnum * 4, fnum * 2)
        self.e_conv3 = conv_block(fnum * 8, fnum * 4)


        self.bottleneck = nn.Sequential(
            conv_block(fnum * 16, fnum * 8),
            CBAM(fnum * 8, reduction=16)
        )


        self.d_conv3 = conv_block(fnum * 8, fnum * 16)
        self.d_conv2 = conv_block(fnum * 4, fnum * 8)
        self.d_conv1 = conv_block(fnum * 2, fnum * 4)


        self.feature_fusion = nn.Sequential(
            nn.Conv2d(fnum, fnum, 3, padding=1),
            nn.BatchNorm2d(fnum),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(fnum, fnum, 3, padding=1),
            nn.BatchNorm2d(fnum),
            nn.LeakyReLU(0.1, inplace=True)
        )


        self.amp_head = nn.Sequential(
            nn.Conv2d(fnum, fnum // 2, 3, padding=1),
            nn.BatchNorm2d(fnum // 2),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(fnum // 2, fnum // 4, 3, padding=1),
            nn.BatchNorm2d(fnum // 4),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(fnum // 4, 1, 3, padding=1)

        )


        self.phase_head = nn.Sequential(
            nn.Conv2d(fnum, fnum // 2, 3, padding=1),
            nn.BatchNorm2d(fnum // 2),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(fnum // 2, fnum // 4, 3, padding=1),
            nn.BatchNorm2d(fnum // 4),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(fnum // 4, 1, 3, padding=1),
            nn.Tanh()
        )

    def forward(self, x):

        x_in = x


        # Level 1
        e1 = self.e_conv1(x_in)  # B, fnum, H, W

        # Level 2
        e2_in = self.dwt(e1)  # B, 4*fnum, H/2, W/2
        e2 = self.e_conv2(e2_in)  # B, 2*fnum, H/2, W/2


        e3_in = self.dwt(e2)  # B, 8*fnum, H/4, W/4
        e3 = self.e_conv3(e3_in)  # B, 4*fnum, H/4, W/4


        b_in = self.dwt(e3)  # B, 16*fnum, H/8, W/8
        b = self.bottleneck(b_in)  # B, 8*fnum, H/8, W/8



        d3_in = self.d_conv3(b)  # B, 16*fnum, H/8, W/8
        d3_up = self.iwt(d3_in)  # B, 4*fnum, H/4, W/4
        d3 = d3_up + e3

        # Level 2
        d2_in = self.d_conv2(d3)  # B, 8*fnum, H/4, W/4
        d2_up = self.iwt(d2_in)  # B, 2*fnum, H/2, W/2
        d2 = d2_up + e2

        # Level 1
        d1_in = self.d_conv1(d2)  # B, 4*fnum, H/2, W/2
        d1_up = self.iwt(d1_in)  # B, fnum, H, W
        d1 = d1_up + e1

        features = self.feature_fusion(d1)

        amp = self.amp_head(features)  # B, 1, H, W
        phase = self.phase_head(features)

        out = torch.cat([amp, phase], dim=1)  # B, 2, H, W

        return out
