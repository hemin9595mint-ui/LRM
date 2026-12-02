import hashlib
from pathlib import Path

import torch
from torch import nn
from models.physics import GaussianBlur


STYLE_SHA256 = "397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0"
WEIGHTS = dict(degradation=1.0, illumination_prior=.01, noise=.01, clean_domain=1.0,
               color=1.0, style=.01, structure=.1, temporal=.01, adversarial=.01)


ABLATIONS = {"illumination": "illumination_prior", "noise": "noise", "clean_domain": "clean_domain",
             "temporal": "temporal", "degradation": "degradation", "adversarial": "adversarial"}


def discriminator_loss(discriminator, restored, clean):
    real = discriminator(clean)
    fake = discriminator(restored.detach().flatten(0, 1))
    return .5 * ((real - 1).square().mean() + fake.square().mean())


def _sequence_norm(delta):
    return delta.abs().flatten(2).mean(dim=2).sum(dim=1).mean()


def _lab_statistics(rgb):
    rgb = rgb.float().clamp(0, 1)
    linear = torch.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055).pow(2.4))
    matrix = rgb.new_tensor([
        [.4124564 / .95047, .3575761 / .95047, .1804375 / .95047],
        [.2126729, .7151522, .0721750],
        [.0193339 / 1.08883, .1191920 / 1.08883, .9503041 / 1.08883],
    ])
    xyz = torch.einsum("dc,btchw->btdhw", matrix, linear)
    delta = 6 / 29
    f = torch.where(xyz > delta**3, xyz.clamp_min(delta**3).pow(1 / 3),
                    xyz / (3 * delta**2) + 4 / 29)
    x, y, z = f.unbind(dim=2)
    lab = torch.stack(((116*y - 16) / 100, 500*(x - y) / 128, 200*(y - z) / 128), dim=2)
    variance, mean = torch.var_mean(lab, dim=(-2, -1), unbiased=False)
    return torch.stack((mean, (variance + 1e-8).sqrt()), dim=-1)


class StyleFeatures(nn.Module):

    def __init__(self, weights_path):
        super().__init__()
        from torchvision.models.vgg import make_layers, cfgs

        path = Path(weights_path)
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        self.digest = digest.hexdigest()
        if self.digest != STYLE_SHA256:
            raise ValueError(f"Expected official vgg16-397923af.pth weights: {path}")
        self.features = make_layers(cfgs["D"])[:16]
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.features.load_state_dict({key: state["features." + key] for key in self.features.state_dict()})
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
        self.requires_grad_(False).eval()

    def train(self, mode=True):
        return super().train(False)

    def forward(self, clips):
        batch, frames = clips.shape[:2]
        features = (clips.flatten(0, 1) - self.mean) / self.std
        grams = []
        for index, layer in enumerate(self.features):
            features = layer(features)
            if index not in (3, 8, 15):
                continue
            values = features.flatten(2).float()
            gram = torch.bmm(values, values.transpose(1, 2)) / (values.size(1) * values.size(-1))
            grams.append(gram.reshape(batch, frames, *gram.shape[-2:]))
        return grams


class EnhancementLoss(nn.Module):
    def __init__(self, style_weights=None, drop_loss=None):
        super().__init__()
        self.weights = WEIGHTS.copy()
        if drop_loss is not None:
            self.weights[ABLATIONS[drop_loss]] = 0.0
        if self.weights["clean_domain"] and style_weights is None:
            raise ValueError("Clean-domain style guidance requires the local vgg16-397923af.pth weights")
        self.style = StyleFeatures(style_weights) if self.weights["clean_domain"] else None
        self.temporal_blur = GaussianBlur(sigma=1.5)
        self.register_buffer("luma", torch.tensor([.2126, .7152, .0722]).view(1, 1, 3, 1, 1))

    def forward(self, source, output, clean, discriminator):
        restored = output["enhanced"]
        if source.ndim != 5 or source.shape[1:3] != (5, 3) or restored.shape != source.shape:
            raise ValueError("source and enhanced must have shape (B, 5, 3, H, W)")
        if clean.ndim != 4 or clean.shape[:2] != (source.size(0), 3):
            raise ValueError("clean must contain one independently sampled RGB image per clip")
        zero = source.new_zeros(())
        residual = restored - source
        losses = {
            "degradation": _sequence_norm(output["reconstructed"] - source),
            "illumination_prior": _sequence_norm(output["illumination"] - output["illumination_prior"].detach()),
            "noise": _sequence_norm(output["noise"]),
            "color": zero, "style": zero, "structure": zero, "temporal": zero, "adversarial": zero,
        }
        if self.style is not None:
            reference = clean.detach().unsqueeze(1)
            with torch.no_grad():
                clean_color = _lab_statistics(reference)
                clean_grams = self.style(reference)
            luma_delta = (residual * self.luma).sum(dim=2)
            losses["color"] = (_lab_statistics(restored) - clean_color).abs().flatten(1).sum(1).mean()
            losses["style"] = sum(_sequence_norm(x - y) for x, y in zip(self.style(restored), clean_grams))
            losses["structure"] = _sequence_norm(luma_delta.diff(dim=-2)) + _sequence_norm(luma_delta.diff(dim=-1))
        if self.weights["temporal"]:
            with torch.no_grad():
                smooth = self.temporal_blur(source)
                motion = (-10 * smooth.diff(dim=1).abs()).exp()
            losses["temporal"] = _sequence_norm(motion * residual.diff(dim=1))
        if self.weights["adversarial"]:
            losses["adversarial"] = .5 * (discriminator(restored.flatten(0, 1)) - 1).square().mean()
        weight = self.weights
        losses["physical"] = weight["illumination_prior"] * losses["illumination_prior"] + weight["noise"] * losses["noise"]
        losses["clean_domain"] = sum(weight[key] * losses[key] for key in ("color", "style", "structure"))
        losses["selection"] = losses["physical"] + sum(weight[key] * losses[key]
                                                        for key in ("degradation", "clean_domain", "temporal"))
        losses["total"] = losses["selection"] + weight["adversarial"] * losses["adversarial"]
        return losses
