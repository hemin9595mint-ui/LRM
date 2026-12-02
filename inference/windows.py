from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image


def prediction_windows(paths):
    count = len(paths)
    if count < 5:
        left = (5 - count) // 2
        window = [paths[0]] * left + list(paths) + [paths[-1]] * (5 - count - left)
        yield window, range(left, left + count)
        return
    for start in range(count - 4):
        first = 0 if start == 0 else 2
        end = 5 if start == count - 5 else 3
        yield paths[start:start + 5], range(first, end)


def tile_bounds(size, tile, halo):
    step = tile or size
    for start in range(0, size, step):
        end = min(start + step, size)
        outer_start = max(0, ((start - halo) // 8) * 8)
        outer_end = min(size, ((end + halo + 7) // 8) * 8)
        yield slice(start, end), slice(outer_start, outer_end), slice(start - outer_start, end - outer_start)


@torch.inference_mode()
def write_window(model, images, indices, names, directory, device, tile, halo):
    height, width = images[0].shape[:2]
    selected = list(indices)
    if any(frame.shape != images[0].shape for frame in images):
        raise ValueError(f"Frame dimensions change within a window containing {names[0]}")
    rgb = np.empty((len(selected), height, width, 3), dtype=np.uint8)
    for dest_y, src_y, inner_y in tile_bounds(height, tile, halo):
        for dest_x, src_x, inner_x in tile_bounds(width, tile, halo):
            pixels = np.stack([frame[src_y, src_x] for frame in images])
            clip = torch.from_numpy(pixels).permute(0, 3, 1, 2).unsqueeze(0)
            enhanced = model.enhance(clip.to(device=device, dtype=torch.float32).div_(255))
            values = enhanced[0, selected, :, inner_y, inner_x].permute(0, 2, 3, 1)
            quantized = values.mul(255).round().clamp_(0, 255).to(torch.uint8)
            rgb[:, dest_y, dest_x] = quantized.cpu().numpy()
            del enhanced, values
    with TemporaryDirectory(dir=directory) as working:
        temp = Path(working)
        for index, name in enumerate(names):
            Image.fromarray(rgb[index]).save(temp / f"{name}.png")
        for name in names:
            (temp / f"{name}.png").replace(directory / f"{name}.png")


def enhance_sequence(model, paths, directory, device, tile, halo, preserve_extensions=False):
    directory.mkdir(parents=True, exist_ok=True)
    stems = {path.stem.casefold() for path in paths}
    preserve_extensions = preserve_extensions or len(stems) != len(paths)
    cache = {}
    for window, indices in prediction_windows(paths):
        cache = {path: frame for path, frame in cache.items() if path in window}
        for path in window:
            if path not in cache:
                with Image.open(path) as image:
                    cache[path] = np.array(image.convert("RGB"))
        names = [window[i].name if preserve_extensions else window[i].stem for i in indices]
        write_window(model, [cache[path] for path in window], indices, names, directory,
                     device, tile, halo)
