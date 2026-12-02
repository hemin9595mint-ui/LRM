import torch.nn as nn


def build_conv_block(in_chans, out_chans, kernel_size=3, stride=2, padding=1, use_bn=True, bn_momentum=0.8, use_leaky=False):
    layers = []
    layers.append(nn.Conv2d(in_chans, out_chans, kernel_size, stride, padding))
    if use_leaky:
        layers.append(nn.LeakyReLU(negative_slope=0.2, inplace=True))
    else:
        layers.append(nn.ReLU(inplace=True))
    if use_bn:
        layers.append(nn.BatchNorm2d(out_chans, momentum=bn_momentum))
    return nn.Sequential(*layers)


def build_deconv_block(in_chans, out_chans, use_bn=True):
    layers = []
    layers.append(nn.Upsample(scale_factor=2,
                              mode="bilinear", align_corners=True))
    layers.append(nn.Conv2d(in_chans, out_chans, 3, 1, 1))
    layers.append(nn.ReLU(inplace=True))
    if use_bn:
        layers.append(nn.BatchNorm2d(out_chans, momentum=0.8))
    return nn.Sequential(*layers)


class FUnIEUpDiscriminator(nn.Module):
    def __init__(self, n_feats=32):
        super(FUnIEUpDiscriminator, self).__init__()

        self.block1 = build_conv_block(
            3, n_feats, use_bn=False, use_leaky=True)
        self.block2 = build_conv_block(n_feats, n_feats*2, use_leaky=True)
        self.block3 = build_conv_block(n_feats*2, n_feats*4, use_leaky=True)
        self.block4 = build_conv_block(n_feats*4, n_feats*8, use_leaky=True)
        self.block5 = build_conv_block(
            n_feats*8, n_feats*8, stride=1, use_leaky=True)

        self.validility = nn.Conv2d(n_feats*8, 1, 3, stride=1, padding=1)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        valid = self.validility(x)
        return valid.squeeze(1)
