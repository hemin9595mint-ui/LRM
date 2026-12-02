import torch
from torch import nn
from torch.nn import functional as F

from models.scratch_physics import Retinex, form_image, invert_image
from models.scratch_temporal import SequenceRefiner


def local_highpass(image):
    padded = F.pad(image, (1, 1, 0, 0), mode="replicate")
    horizontal = 0.5 * image + 0.25 * (padded[..., :-2] + padded[..., 2:])
    padded = F.pad(horizontal, (0, 0, 1, 1), mode="replicate")
    smooth = 0.5 * horizontal + 0.25 * (padded[:, :, :-2] + padded[:, :, 2:])
    return image - smooth


class SmoothMapPredictor(nn.Module):

    def __init__(self, inputs, width, initial_bias):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(inputs, width, 3, padding=1, padding_mode="replicate"),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1, padding_mode="replicate"),
            nn.SiLU(),
        )
        self.head = nn.Conv2d(width, 3, 1)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.constant_(self.head.bias, initial_bias)

    def forward(self, *fields):
        pooled = [F.avg_pool2d(x, 4, stride=4, ceil_mode=True, count_include_pad=False) for x in fields]
        logits = self.head(self.features(torch.cat(pooled, dim=1)))
        return F.interpolate(logits, size=fields[0].shape[-2:], mode="bilinear", align_corners=False)


class UnderwaterEnhancer(nn.Module):

    def __init__(self, width=32, depth=4, state_size=4, sigma=3.0, eps=1e-4,
                 illumination_mode="learned"):
        super().__init__()
        if width < 2 or depth < 1 or state_size < 1:
            raise ValueError("width must be at least 2; depth and state_size must be positive")
        if illumination_mode not in ("learned", "retinex"):
            raise ValueError("illumination_mode must be learned or retinex")
        self.eps = eps
        self.retinex = Retinex(sigma, eps)
        map_width = max(4, width // 2)
        self.illumination = SmoothMapPredictor(6, map_width, 0.0) if illumination_mode == "learned" else None
        self.transmission = SmoothMapPredictor(6, map_width, 2.0)
        self.noise_gain = SmoothMapPredictor(12, map_width, -2.0)
        self.refiner = SequenceRefiner(width=width, depth=depth, state_size=state_size)

    def forward(self, observed):
        if observed.ndim != 5 or observed.shape[1:3] != (5, 3):
            raise ValueError("Expected five RGB frames with shape [B, 5, 3, H, W]")
        flat = observed.flatten(0, 1)
        prior, reflectance = self.retinex(flat)
        light = prior
        if self.illumination is not None:
            base = prior.clamp(0, 1)
            adjustment = self.illumination(flat, prior).tanh()
            light = base + 0.3 * base * (1 - base) * adjustment
        transmission = 0.35 + 0.65 * self.transmission(flat, light).sigmoid()
        detail = local_highpass(flat)
        gain = 0.75 * self.noise_gain(flat, light, transmission, detail.abs()).sigmoid()
        noise = detail * gain
        coarse = invert_image(flat, light, transmission, noise, self.eps).reshape_as(observed)
        enhanced = self.refiner(coarse, observed, noise.reshape_as(observed))
        reconstructed = form_image(enhanced.flatten(0, 1), light, transmission, noise)
        return {
            "illumination_prior": prior.reshape_as(observed),
            "illumination": light.reshape_as(observed),
            "reflectance": reflectance.reshape_as(observed),
            "transmission": transmission.reshape_as(observed),
            "noise": noise.reshape_as(observed),
            "coarse": coarse,
            "enhanced": enhanced,
            "reconstructed": reconstructed.reshape_as(observed),
        }
