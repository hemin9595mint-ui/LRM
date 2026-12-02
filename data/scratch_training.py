import os
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from torch.utils.data import Dataset

from data.sequence import CLIP_LENGTH, _manifest_clips, _crop_geometry, discover_sequences


def _image_pool(directories):
    if directories is None:
        return []
    if isinstance(directories, (str, os.PathLike)):
        directories = [directories]
    paths = {}
    for root in directories:
        for _, frames in discover_sequences(root):
            paths.update(dict.fromkeys(frames))
    return list(paths)


class FrameDataset(Dataset):

    def __init__(self, clips, clean=None, crop=256, training=True, stride=1,
                 exclude_clean=None):
        if stride < 1 or (crop is not None and crop < 1):
            raise ValueError("stride and crop must be positive")
        root = Path(clips).expanduser().resolve()
        if root.suffix.lower() == ".jsonl" and root.is_file():
            self.clips = _manifest_clips(root)
        else:
            if (root / "train").is_dir() and any(
                    (root / name).is_dir() for name in ("val", "test")):
                raise ValueError(f"Select a single video split under {root}")
            self.clips = [tuple(frames[start:start + CLIP_LENGTH])
                          for _, frames in discover_sequences(root)
                          for start in range(0, len(frames) - CLIP_LENGTH + 1, stride)]
        if not self.clips:
            raise ValueError(f"No complete five-frame clips found in {root}")
        excluded = {path.name.casefold() for path in _image_pool(exclude_clean)}
        self.clean_images = [path for path in _image_pool(clean)
                             if path.name.casefold() not in excluded]
        if clean is not None and not self.clean_images:
            raise ValueError("The requested clean reference pool contains no usable images")
        self.crop = crop
        self.training = training

    def __len__(self):
        return len(self.clips)


def _tensor(rgb):
    pixels = np.array(rgb, dtype=np.uint8)
    return torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255)


def _read_views(paths, crop, training, rng):
    crops, thumbnails = [], []
    for index, path in enumerate(paths):
        with Image.open(path) as source:
            if index == 0:
                size = source.size
                resized, box, flip = _crop_geometry(size, crop, training, rng)
            elif source.size != size:
                raise ValueError(f"Frame dimensions change within the clip at {path}")
            rgb = source if source.mode == "RGB" else source.convert("RGB")
            thumbnail = rgb.resize((64, 64), Image.Resampling.BOX)
            image = rgb if resized == size else rgb.resize(resized, Image.Resampling.BILINEAR)
            if box is not None:
                image = image.crop(box)
            if flip:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                thumbnail = thumbnail.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            crops.append(_tensor(image))
            thumbnails.append(_tensor(thumbnail))
    return torch.stack(crops), torch.stack(thumbnails)


class DirectDataset(FrameDataset):
    def __init__(self, manifest, target, crop=256, training=True):
        super().__init__(manifest, clean=target, crop=crop, training=training)
        if not self.clean_images:
            raise ValueError("A nonempty unpaired target image directory is required")

    def __getitem__(self, index):
        rng = random if self.training else random.Random(index)
        observed, thumbnails = _read_views(self.clips[index], self.crop, self.training, rng)
        reference = rng.choice(self.clean_images)
        clean, clean_thumbnail = _read_views([reference], self.crop, self.training, rng)
        return {
            "observed": observed,
            "clean": clean[0],
            "thumbnails": thumbnails,
            "clean_thumbnail": clean_thumbnail[0],
        }
