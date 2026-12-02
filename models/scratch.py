import torch
from torch import nn
from torch.nn import functional as F

from models.scratch_base import UnderwaterEnhancer
from models.scratch_physics import form_image


class DirectEnhancer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.base = UnderwaterEnhancer(**config)
        self.scene_encoder = nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.color_matrix = nn.Linear(48, 12)
        self.condition = nn.Linear(48, 48)
        self.local = nn.Sequential(
            nn.Conv2d(12, 24, 3, padding=1, padding_mode="replicate"), nn.SiLU(),
            nn.Conv2d(24, 24, 3, dilation=2, padding=2, padding_mode="replicate"), nn.SiLU(),
        )
        self.to_rgb = nn.Sequential(
            nn.Conv2d(24, 24, 3, dilation=3, padding=3, padding_mode="replicate"), nn.SiLU(),
            nn.Conv2d(24, 3, 1),
        )
        for layer in (self.color_matrix, self.to_rgb[-1]):
            nn.init.normal_(layer.weight, std=1e-4)
            nn.init.zeros_(layer.bias)
        self.scene_override = None

    def scene_features(self, thumbnails):
        batch, frames = thumbnails.shape[:2]
        encoded = self.scene_encoder(thumbnails.flatten(0, 1))
        return encoded.reshape(batch, frames, -1).mean(1)

    def forward(self, observed, context=None):
        fields = self.base(observed)
        base = fields["enhanced"]
        if context is None:
            context = self.scene_override
        if context is None:
            thumb = F.interpolate(observed.flatten(0, 1), size=(64, 64), mode="area")
            context = self.scene_features(thumb.reshape(*observed.shape[:3], 64, 64))
        matrix = self.color_matrix(context).reshape(-1, 3, 4)
        shift = torch.einsum("bij,btjhw->btihw", matrix[:, :, :3], observed)
        shift = shift + matrix[:, None, :, 3, None, None]
        features = torch.cat((observed, base, fields["coarse"].clamp(0, 1), fields["transmission"]), dim=2)
        local = self.local(features.flatten(0, 1))
        gain, bias = self.condition(context).repeat_interleave(observed.size(1), dim=0).chunk(2, dim=1)
        local = local * (1 + gain[:, :, None, None]) + bias[:, :, None, None]
        enhanced = (base + shift + self.to_rgb(local).reshape_as(observed)).clamp(0, 1)
        fields["enhanced"] = enhanced
        fields["reconstructed"] = form_image(enhanced, fields["illumination"],
                                             fields["transmission"], fields["noise"])
        return fields

    def enhance(self, observed):
        return self(observed)["enhanced"]
