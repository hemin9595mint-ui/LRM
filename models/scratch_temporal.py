import math

import torch
from torch import nn
from torch.nn import functional as F

from models.scratch_blocks import build_conv_block, build_deconv_block


class TemporalMambaBlock(nn.Module):

    def __init__(self, width, state_size):
        super().__init__()
        rank = max(1, math.ceil(width / 16))
        self.state_size = state_size
        self.rank = rank
        self.input_norm = nn.LayerNorm(width)
        self.input_projection = nn.Linear(width, 2 * width)
        self.spatial_conv = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.select = nn.Linear(width, rank + 2 * state_size, bias=False)
        self.step_projection = nn.Linear(rank, width)
        self.log_rates = nn.Parameter(torch.arange(1, state_size + 1).float().log().repeat(width, 1))
        self.skip = nn.Parameter(torch.ones(width))
        self.output_norm = nn.LayerNorm(width)
        self.output_projection = nn.Linear(width, width)

        initial_steps = torch.empty(width).uniform_(math.log(0.03), math.log(0.3)).exp()
        with torch.no_grad():
            self.step_projection.bias.copy_(initial_steps.expm1().log())

    def _select_parameters(self, signal):
        time_code, write, read = self.select(signal).split(
            (self.rank, self.state_size, self.state_size), dim=-1
        )
        return F.softplus(self.step_projection(time_code).float()), write, read

    def _scan_time(self, signal, step, write, read, indices):
        rates = -self.log_rates.float().exp()
        state = rates.new_zeros((*signal[:, 0].shape, self.state_size))
        outputs = []
        for t in indices:
            dt = step[:, t].float()
            decay = torch.exp(dt.unsqueeze(-1) * rates)
            excitation = (dt * signal[:, t].float()).unsqueeze(-1)
            state = decay * state + excitation * write[:, t].float().unsqueeze(-2)
            outputs.append((state * read[:, t].float().unsqueeze(-2)).sum(dim=-1))
        return outputs

    def _scan_axis(self, descriptors):
        signal = torch.cat((descriptors, descriptors.flip(1)), dim=0)
        step, write, read = self._select_parameters(signal)
        decay = torch.exp(-step.unsqueeze(-1) * self.log_rates.float().exp())
        state = (step * signal.float()).unsqueeze(-1) * write.float().unsqueeze(-2)
        offset = 1
        while offset < signal.shape[1]:
            tail = decay[:, offset:]
            state = torch.cat((state[:, :offset], tail * state[:, :-offset] + state[:, offset:]), dim=1)
            decay = torch.cat((decay[:, :offset], tail * decay[:, :-offset]), dim=1)
            offset *= 2
        outputs = (state * read.float().unsqueeze(-2)).sum(dim=-1)
        forward, backward = outputs.chunk(2, dim=0)
        return (forward + backward.flip(1)) * 0.5

    def forward(self, features):
        batch, frames, height, width, channels = features.shape
        signal, gate = self.input_projection(self.input_norm(features)).chunk(2, dim=-1)
        spatial = signal.reshape(-1, height, width, channels).permute(0, 3, 1, 2)
        patches = F.silu(self.spatial_conv(spatial)).permute(0, 2, 3, 1)
        rows = self._scan_axis(patches.mean(dim=2)).unsqueeze(2)
        columns = self._scan_axis(patches.mean(dim=1)).unsqueeze(1)
        spatial_context = (rows + columns).reshape(batch, frames, height, width, channels)
        signal = patches.reshape(batch, frames, height, width, channels)

        step, write, read = self._select_parameters(signal)
        ahead = self._scan_time(signal, step, write, read, range(frames))
        behind = self._scan_time(signal, step, write, read, reversed(range(frames)))
        context = torch.stack([(a + b) * 0.5 for a, b in zip(ahead, reversed(behind))], dim=1)
        context = ((context + spatial_context) / 3 + self.skip * signal).to(signal.dtype)
        return features + self.output_projection(self.output_norm(context) * F.silu(gate))


class SequenceRefiner(nn.Module):

    def __init__(self, width=32, depth=4, state_size=4):
        super().__init__()
        if width < 2 or depth < 1 or state_size < 1:
            raise ValueError("width must be at least 2; depth and state_size must be positive")
        shallow_width = max(2, width // 2)
        self.encode_half = build_conv_block(6, shallow_width, 5, padding=2, use_bn=False, use_leaky=True)
        self.encode_quarter = build_conv_block(shallow_width, width, use_bn=False, use_leaky=True)
        self.encode_eighth = build_conv_block(width, width, use_bn=False, use_leaky=True)
        self.blocks = nn.Sequential(*(TemporalMambaBlock(width, state_size) for _ in range(depth)))
        self.decode_quarter = build_deconv_block(width, width, use_bn=False)
        self.decode_half = build_deconv_block(2 * width, shallow_width, use_bn=False)
        self.fuse = build_conv_block(2 * shallow_width, shallow_width, stride=1, use_bn=False, use_leaky=True)
        self.rgb = nn.Conv2d(shallow_width, 3, 1)
        nn.init.normal_(self.rgb.weight, std=0.02)
        nn.init.zeros_(self.rgb.bias)

    def forward(self, coarse, observed, noise=None):
        if coarse.ndim != 5 or coarse.shape[1:3] != (5, 3) or observed.shape != coarse.shape:
            raise ValueError("Expected coarse and observed with matching shape [B, 5, 3, H, W]")
        batch, frames, _, height, width = observed.shape
        bounded_coarse = coarse.clamp(0, 1)
        inputs = torch.cat((bounded_coarse, observed), dim=2).flatten(0, 1)
        half = self.encode_half(inputs)
        quarter = self.encode_quarter(half)
        deep = self.encode_eighth(quarter).permute(0, 2, 3, 1)
        deep = self.blocks(deep.reshape(batch, frames, *deep.shape[1:]))
        deep = deep.flatten(0, 1).permute(0, 3, 1, 2)
        up = self.decode_quarter(deep)[..., :quarter.size(-2), :quarter.size(-1)]
        up = self.decode_half(torch.cat((up, quarter), dim=1))[..., :half.size(-2), :half.size(-1)]
        decoded = self.fuse(torch.cat((up, half), dim=1))
        grid = F.avg_pool2d(decoded, 2, stride=2, ceil_mode=True, count_include_pad=False)
        learned_shift = 0.30 * self.rgb(grid).tanh()

        detail_base = observed if noise is None else observed - noise
        physical_shift = F.avg_pool2d((bounded_coarse - detail_base).flatten(0, 1), 4,
                                      stride=4, ceil_mode=True, count_include_pad=False)
        shift = F.interpolate(physical_shift + learned_shift, size=(height, width),
                              mode="bilinear", align_corners=False)
        return (detail_base + shift.reshape_as(observed)).clamp(0, 1)
