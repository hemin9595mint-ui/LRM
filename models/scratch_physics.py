import math

import torch
from torch import nn
from torch.nn import functional as F


class GaussianBlur(nn.Module):

    def __init__(self, sigma):
        super().__init__()
        if not math.isfinite(sigma) or sigma <= 0:
            raise ValueError("sigma must be positive and finite")
        self.radius = math.ceil(3 * sigma)
        axis = torch.arange(-self.radius, self.radius + 1, dtype=torch.float32)
        kernel = torch.exp(-0.5 * (axis / sigma).square())
        self.register_buffer("kernel", kernel / kernel.sum())

    def forward(self, images):
        shape = images.shape
        channels = shape[-3]
        flat = images.reshape(-1, *shape[-3:])
        kernel = self.kernel.to(flat).view(1, 1, 1, -1).expand(channels, 1, 1, -1)
        r = self.radius
        flat = F.conv2d(F.pad(flat, (r, r, 0, 0), mode="replicate"), kernel, groups=channels)
        flat = F.conv2d(F.pad(flat, (0, 0, r, r), mode="replicate"), kernel.transpose(2, 3), groups=channels)
        return flat.reshape(shape)


class Retinex(nn.Module):
    def __init__(self, sigma=3.0, eps=1e-4):
        super().__init__()
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be positive and finite")
        self.blur = GaussianBlur(sigma)
        self.eps = eps

    def forward(self, observed):
        illumination = self.blur(torch.log(observed + self.eps)).exp()
        reflectance = observed / illumination
        return illumination, reflectance


def form_image(radiance, illumination, transmission, noise):
    return radiance * transmission + illumination * (1 - transmission) + noise


def invert_image(observed, illumination, transmission, noise, eps):
    return (observed - illumination * (1 - transmission) - noise) / (transmission + eps)
