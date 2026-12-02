import json
import os
import re
from pathlib import Path

from torch.utils.data import Dataset


IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
CLIP_LENGTH = 5
FRAME_NUMBER = re.compile(r"(frame[_-]?|[a-z][a-z\d_-]*?[_-](?:frame[_-]?)?)?(\d+)", re.I)


def _natural_key(path):
    return tuple(int(part) if index % 2 else part.casefold()
                 for index, part in enumerate(re.split(r"(\d+)", str(path))))


def _consecutive_runs(frames):
    numbers = []
    prefix = None
    for frame in frames:
        match = FRAME_NUMBER.fullmatch(frame.stem)
        if not match:
            return [frames]
        label = (match[1] or "").casefold()
        number = int(match[2])
        if (number >= 100_000_000 or 19000101 <= number <= 20991231
                or re.search(r"(?:19|20)\d{2}[-_]?\d{2}[-_]?\d{2}", label)):
            return [frames]
        if prefix is not None and label != prefix:
            return [frames]
        prefix = label
        numbers.append(number)
    boundaries = [i for i in range(1, len(numbers)) if numbers[i] != numbers[i - 1] + 1]
    stops = [0, *boundaries, len(frames)]
    return [frames[start:end] for start, end in zip(stops, stops[1:])]


def discover_sequences(root):
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    sequences = []
    for directory, _, names in os.walk(root):
        parent = Path(directory)
        frames = [parent / name for name in names
                  if Path(name).suffix.lower() in IMAGE_EXTENSIONS]
        if frames:
            for run in _consecutive_runs(sorted(frames, key=_natural_key)):
                sequences.append((parent.relative_to(root), run))
    return sorted(sequences, key=lambda pair: _natural_key(pair[0]))


def _manifest_clips(path):
    clips = []
    with path.open(encoding="utf-8-sig") as handle:
        for lineno, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                names = json.loads(line)["frames"]
                if not isinstance(names, list) or len(names) != CLIP_LENGTH:
                    raise ValueError("exactly five ordered frame paths are required")
                frames = tuple((path.parent / name).resolve() for name in names)
                if len(set(frames)) != CLIP_LENGTH:
                    raise ValueError("a frame path occurs more than once")
                if len({frame.parent for frame in frames}) != 1:
                    raise ValueError("the five frames must belong to the same sequence directory")
                runs = _consecutive_runs(frames)
                if len(runs) > 1:
                    raise ValueError(f"frame indices are not consecutive between {runs[0][-1]} and {runs[1][0]}")
                for frame in frames:
                    if not frame.is_file():
                        raise FileNotFoundError(frame)
                clips.append(frames)
            except (TypeError, KeyError, ValueError, OSError) as exc:
                raise ValueError(f"{path}, line {lineno}: {exc}") from exc
    return clips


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


def _crop_geometry(size, crop, training, rng):
    width, height = size
    if crop is None:
        return size, None, False
    if min(width, height) < crop:
        ratio = crop / min(width, height)
        width = max(crop, round(width * ratio))
        height = max(crop, round(height * ratio))
    if training:
        left = rng.randint(0, width - crop)
        top = rng.randint(0, height - crop)
        flip = rng.random() < 0.5
    else:
        left, top = (width - crop) // 2, (height - crop) // 2
        flip = False
    return (width, height), (left, top, left + crop, top + crop), flip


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
