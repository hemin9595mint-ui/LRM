import torch
from torch import nn
from torch.nn import functional as F

from data.layout import SPEC

def luma(rgb):
    weights = rgb.new_tensor((0.2126, 0.7152, 0.0722)).reshape(1, 1, 3, 1, 1)
    return (rgb * weights).sum(dim=2, keepdim=True)


def spatial_distance(a, b):
    return (F.l1_loss(a.diff(dim=-2), b.diff(dim=-2)) +
            F.l1_loss(a.diff(dim=-1), b.diff(dim=-1))) * 0.5


def training_views(batch, device, mode):
    if mode == "sequence":
        frames, thumbs = batch["observed"], batch["thumbnails"]
    elif mode in ("center_frame", SPEC["scratch_single_metric"]):
        frames, thumbs = batch["observed"][:, 2:3], batch["thumbnails"][:, 2:3]
    elif mode == "raw_single":
        frames, thumbs = batch["clean"][:, None], batch["clean_thumbnail"][:, None]
    else:
        raise ValueError(f"Unknown mode {mode}")
    frames, thumbs = frames.to(device), thumbs.to(device)
    return frames.expand(-1, 5, -1, -1, -1), thumbs.expand(-1, 5, -1, -1, -1)


def additional_degradation(frames, thumbs):
    shape = (frames.size(0), 1, 3, 1, 1)
    def sample(channels):
        return torch.rand((shape[0], 1, channels, 1, 1), device=frames.device, dtype=frames.dtype)
    depth = 0.25 + 1.10 * sample(1)
    attenuation = 0.10 + 0.70 * sample(3)
    attenuation[:, :, 0] += 0.35
    transmission = (-depth * attenuation).exp()
    water = frames.new_tensor((0.12, 0.30, 0.30)).reshape(1, 1, 3, 1, 1) + 0.46 * sample(3)
    blur = 0.15 + 0.65 * sample(1)
    flat = frames.flatten(0, 1)
    smooth = F.avg_pool2d(F.pad(flat, (1, 1, 1, 1), mode="replicate"), 3, stride=1).reshape_as(frames)
    def scatter(x):
        return x * transmission + water * (1 - transmission)
    return scatter(torch.lerp(frames, smooth, blur)), scatter(thumbs)


def chroma_cue(frames, thumbnails, enhanced):
    edge = (thumbnails.diff(dim=-1).abs().mean((1, 3, 4))
            + thumbnails.diff(dim=-2).abs().mean((1, 3, 4))) * 0.5
    levels = thumbnails.mean((1, 3, 4))
    estimated = 0.6 * levels + 0.4 * (levels.mean(1, keepdim=True) * edge /
                                        edge.mean(1, keepdim=True).clamp_min(0.004)).clamp(0, 1)
    cast = estimated - estimated.mean(1, keepdim=True)
    correction = (enhanced - frames).mean((1, 3, 4))
    correction = correction - correction.mean(1, keepdim=True)
    target = (-0.45 * cast).clamp(-0.10, 0.10)
    return F.smooth_l1_loss(correction, target, beta=0.015)


class ScratchObjective(nn.Module):
    def forward(self, model, batch, device, training, discriminator=None, optimizers=None, mode="sequence"):
        if training:
            opt_g, opt_d = optimizers
            opt_g.zero_grad(set_to_none=True)
        x, thumbs = training_views(batch, device, mode)
        out = model(x, context=model.scene_features(thumbs))
        enhanced = out["enhanced"]
        degraded, small = additional_degradation(x, thumbs)
        recovered = model(degraded, context=model.scene_features(small))["enhanced"]
        metrics = dict(
            synthetic_rgb=F.l1_loss(recovered, x),
            synthetic_edges=spatial_distance(luma(recovered), luma(x)),
            reconstruction=F.l1_loss(out["reconstructed"], x),
            real_edges=spatial_distance(luma(enhanced), luma(x)),
            color_cue=chroma_cue(x, thumbs, enhanced),
            noise=out["noise"].abs().mean(),
        )
        temporal = x.new_zeros(())
        if mode == "sequence":
            motion = (x.diff(dim=1).abs().mean(dim=2, keepdim=True) * -12).exp()
            temporal = (motion * (enhanced - x).diff(dim=1).abs()).mean()
        metrics["temporal"] = temporal
        loss = (metrics["synthetic_rgb"] + 1.25 * metrics["synthetic_edges"]
                + 0.35 * metrics["reconstruction"] + 0.30 * metrics["real_edges"]
                + 0.55 * metrics["color_cue"] + 0.10 * temporal + 0.01 * metrics["noise"])
        if training and mode == "sequence":
            discriminator.train().requires_grad_(True)
            opt_d.zero_grad(set_to_none=True)
            real = discriminator(batch["clean"].to(device))
            fake = discriminator(enhanced.detach().flatten(0, 1))
            loss_d = 0.5 * ((real - 1).square().mean() + fake.square().mean())
            if not torch.isfinite(loss_d):
                raise FloatingPointError("Nonfinite discriminator loss")
            loss_d.backward()
            opt_d.step()
            discriminator.eval().requires_grad_(False)
            adversarial = 0.5 * (discriminator(enhanced.flatten(0, 1)) - 1).square().mean()
            loss = loss + 0.005 * adversarial
            metrics.update(adversarial=adversarial, discriminator=loss_d)
        if training:
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite generator loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt_g.step()
        metrics["total"] = loss
        return {key: value.detach() for key, value in metrics.items()}
