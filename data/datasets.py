import hashlib
import json
import os
import random
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from data.layout import ROOT, SPEC, sequence_root, source_mode, still_dirs
from data.sequence import CLIP_LENGTH, IMAGE_EXTENSIONS, _consecutive_runs, _crop_geometry, _manifest_clips


SPLIT = SPEC["splits"]
SPLITS = SPLIT["sequence_clips"]
FIELDS = SPEC["fields"]
DOMAINS = SPEC["domains"]


def file_hash(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def inspect_splits(data_root, sequence_dir=None):
    source_sets, group_sets, frame_paths = set(), set(), set()
    summaries = {}
    directory = sequence_root(data_root, sequence_dir).resolve(strict=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for split, expected in SPLITS.items():
            manifest = directory / "manifests" / (split + ".jsonl")
            frames, sources, groups, seen = [], set(), set(), set()
            with manifest.open(encoding="utf-8-sig") as stream:
                rows = [json.loads(line) for line in stream if line.strip()]
            if len(rows) != expected:
                raise ValueError(f"{manifest}: expected {expected} sequences, found {len(rows)}")
            for row in rows:
                for key, collection in (("source_id", sources), ("group_id", groups)):
                    if row.get(key) is None or not str(row[key]).strip():
                        raise ValueError(f"Missing {key} in {manifest}")
                    collection.add(str(row[key]))
                names = row["frames"]
                if not isinstance(names, list) or len(names) != CLIP_LENGTH:
                    raise ValueError(f"Expected five ordered frame paths in {manifest}")
                if any(Path(name).is_absolute() or "\\" in name or ":" in name for name in names):
                    raise ValueError(f"Expected portable relative paths in {manifest}")
                paths = [(manifest.parent / name).resolve(strict=True) for name in names]
                if any(not p.is_file() or not p.is_relative_to(directory / split) for p in paths):
                    raise ValueError(f"Frame outside {directory / split} in {manifest}")
                if len({p.parent for p in paths}) != 1 or len(_consecutive_runs(paths)) != 1:
                    raise ValueError(f"Expected a single contiguous clip in {manifest}")
                if len(set(paths)) != CLIP_LENGTH or seen.intersection(paths):
                    raise ValueError(f"Repeated frame in {manifest}")
                seen.update(paths)
                frames.extend(paths)
            if sources & source_sets or groups & group_sets or seen & frame_paths:
                raise ValueError(f"Source/group/frame overlap in {split}")
            source_sets.update(sources)
            group_sets.update(groups)
            frame_paths.update(seen)
            digest = hashlib.sha256()
            for path, checksum in zip(frames, pool.map(file_hash, frames)):
                digest.update(f"{checksum}  {path.relative_to(directory).as_posix()}\n".encode("utf-8"))
            summaries[split] = dict(clips=len(rows), frames=len(frames), sources=len(sources),
                                    groups=len(groups), sha256=file_hash(manifest), frames_sha256=digest.hexdigest())
    return summaries


def protocol_path(root):
    root = Path(root)
    path = root / "enhancement_manifests" / "protocol.json"
    if path.is_file():
        return path
    candidates = [p for p in root.glob("*_manifests/protocol.json") if p.is_file()]
    if len(candidates) == 1:
        return candidates[0]
    if candidates:
        raise ValueError(f"Multiple prepared inventories under {root}. Select one under {path.parent.name}")
    raise FileNotFoundError(f"Missing {path}. Run python -m data.prepare or install the prepared dataset")


def _protocol(root):
    path = protocol_path(root)
    with path.open(encoding="utf-8") as source:
        info = json.load(source)
    if info.get("version") != 1:
        raise ValueError(f"Unsupported manifest version in {path}")
    held = info["heldout"]
    test_count = SPLIT["test_count"]
    if len(held) != test_count or len({r["name"].casefold() for r in held}) != test_count:
        raise ValueError(f"Expected {test_count} distinct held-out pairs")
    excluded = info[FIELDS["excluded"]]
    refs = info["references"]
    primary_count = sum(r["domain"] == DOMAINS["primary"] for r in refs)
    aux_count = sum(r["domain"] == DOMAINS["aux"] for r in refs)
    if primary_count + len(excluded) != SPLIT["pairs"] - test_count or aux_count != SPLIT["aux_train"]:
        raise ValueError("Training reference counts disagree with the protocol")
    if len(refs) != primary_count + aux_count or len({r["path"].casefold() for r in refs}) != len(refs):
        raise ValueError("Unknown domain or repeated reference path")
    forbidden = {pair[key]["rgb_sha256"] for pair in held for key in ("raw", "reference")}
    if any(r["rgb_sha256"] in forbidden for r in refs):
        raise ValueError("Training references overlap held-out image pixels")
    return info


def _verify_records(root, records, folder):
    inventory = protocol_path(root).parent
    directory = inventory.resolve(strict=True)
    paths = []
    for rec in records:
        name = PurePosixPath(rec["path"])
        if (name.is_absolute() or ".." in name.parts or "\\" in str(name) or ":" in str(name)
                or name.parent != PurePosixPath(inventory.name) / folder):
            raise ValueError(f"Invalid prepared path: {name}")
        path = (Path(root) / name).resolve(strict=True)
        if not path.is_relative_to(directory):
            raise ValueError(f"Prepared path escapes its directory: {name}")
        paths.append(path)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for path, rec, actual in zip(paths, records, pool.map(file_hash, paths)):
            if actual != rec["sha256"]:
                raise ValueError(f"Image bytes differ from prepared manifest: {path}")
    return paths


def load_references(data_root, sequence_dir=None):
    info = _protocol(data_root)
    if inspect_splits(data_root, sequence_dir) != info[FIELDS["sequence"]]:
        raise ValueError("Sequence manifests or frame contents have changed since preparation")
    paths = []
    for domain in (DOMAINS["primary"], DOMAINS["aux"]):
        records = [r for r in info["references"] if r["domain"] == domain]
        paths.extend(_verify_records(data_root, records, "references/" + domain))
    return paths


def load_heldout_pairs(data_root):
    heldout = _protocol(data_root)["heldout"]
    paths = []
    for key in ("raw", "reference"):
        records = [pair[key] for pair in heldout]
        if any(PurePosixPath(r["path"]).name != p["name"] for r, p in zip(records, heldout)):
            raise ValueError("Held-out image names differ from pair IDs")
        paths.append(_verify_records(data_root, records, "heldout/" + key))
    return list(zip(*paths))


def _read_crop(paths, crop, training, rng):
    images = []
    for i, path in enumerate(paths):
        with Image.open(path) as image:
            if i == 0:
                size = image.size
                resized, box, flip = _crop_geometry(size, crop, training, rng)
            elif image.size != size:
                raise ValueError(f"Inconsistent frame dimensions at {path}")
            rgb = image.convert("RGB")
            if resized != size:
                rgb = rgb.resize(resized, Image.Resampling.BILINEAR)
            if box is not None:
                rgb = rgb.crop(box)
            if flip:
                rgb = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            pixels = np.array(rgb, dtype=np.uint8)
        images.append(torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255))
    return torch.stack(images)


class SequenceDataset(Dataset):
    def __init__(self, manifest, reference_paths, crop=256, training=True):
        self.clips = _manifest_clips(Path(manifest).expanduser().resolve(strict=True))
        self.reference_paths = tuple(reference_paths)
        if not self.clips or not self.reference_paths:
            raise ValueError("Empty sequence or clean reference set")
        if crop is not None and crop < 1:
            raise ValueError("Crop size must be positive")
        self.crop = crop
        self.training = training

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, index):
        rng = random if self.training else random.Random(index)
        frames = _read_crop(self.clips[index], self.crop, self.training, rng)
        reference = rng.choice(self.reference_paths)
        clean = _read_crop([reference], self.crop, self.training, rng)[0]
        return {"observed": frames, "clean": clean}


class RepeatedImageDataset(Dataset):

    def __init__(self, raw_paths, reference_paths, crop=256, training=True):
        self.raw_paths = tuple(raw_paths)
        self.reference_paths = tuple(reference_paths)
        if not self.raw_paths or not self.reference_paths:
            raise ValueError("Empty observation or clean reference pool")
        self.crop = crop
        self.training = training

    def __len__(self):
        return len(self.raw_paths)

    def __getitem__(self, index):
        rng = random if self.training else random.Random(index)
        frame = _read_crop([self.raw_paths[index]], self.crop, self.training, rng)
        clean = _read_crop([rng.choice(self.reference_paths)], self.crop, self.training, rng)[0]
        return {"observed": frame.repeat(CLIP_LENGTH, 1, 1, 1), "clean": clean}


def _split_names(list_name):
    path = ROOT / "splits" / list_name
    names = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if len(set(names)) != len(names) or any(Path(n).name != n or "/" in n or "\\" in n for n in names):
        raise ValueError(f"Expected distinct image basenames in {path}")
    return sorted(names)


def _images_digest(paths):
    digest = hashlib.sha256()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for path, checksum in zip(paths, pool.map(file_hash, paths)):
            digest.update(f"{checksum}  {path.name}\n".encode("utf-8"))
    return digest.hexdigest()


def _still_images(directory, names=None):
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing image directory: {directory}")
    images = []
    for folder, dirs, files in os.walk(directory):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__MACOSX"]
        images.extend(Path(folder) / name for name in files
                      if not name.startswith(".") and Path(name).suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        raise ValueError(f"No image files found in {directory} or its subdirectories. Extract the images first.")
    if names is None:
        return sorted(images, key=lambda p: (p.name, p.relative_to(directory).as_posix()))

    wanted = set(names)
    found = {}
    for image in images:
        if image.name in wanted:
            if image.name in found:
                raise ValueError(f"Ambiguous split entry: {found[image.name]} and {image}")
            found[image.name] = image
    missing = sorted(wanted - found.keys())
    if missing:
        raise FileNotFoundError(f"{directory}: {len(missing)} required split files are missing, e.g. {missing[:3]}")
    return [found[name] for name in names]


def build_still_datasets(root, source, crop, input_dir=None, reference_dir=None, sequence_dir=None):
    raw, ref = still_dirs(root, input_dir, reference_dir)
    mode = source_mode(source)
    if mode == "stills":
        inputs = _still_images(raw)
        references = _still_images(ref)
        if source == SPEC["legacy_sources"]["stills"] and len(references) != SPLIT["pairs"]:
            warnings.warn(f"Using {len(references)} clean reference images in {ref}. "
                          f"The benchmark reference pool contains {SPLIT['pairs']} images.", stacklevel=2)
    elif mode == "stills-split":
        names = _split_names(SPLIT["train_list"])
        if set(names).intersection(_split_names(SPLIT["test_list"])):
            raise ValueError("Training and evaluation lists overlap")
        random.Random(SPLIT["seed"]).shuffle(names)
        cutoff = max(1, round(len(names) * SPLIT["validation_fraction"]))
        train_names, val_names = sorted(names[cutoff:]), sorted(names[:cutoff])
        inputs = _still_images(raw, train_names)
        references = _still_images(ref, train_names)
    else:
        raise ValueError(f"Unknown still-image source: {source}")

    train = RepeatedImageDataset(inputs, references, crop, training=True)
    digests = dict(source=source, training_inputs=_images_digest(inputs), clean_references=_images_digest(references))
    if mode == "stills":
        manifest = sequence_root(root, sequence_dir) / "manifests" / "val.jsonl"
        val = SequenceDataset(manifest, references, crop, training=False)
        digests["validation_manifest"] = file_hash(manifest)
        val_paths = [frame for clip in val.clips for frame in clip]
    else:
        val_paths = _still_images(raw, val_names)
        val = RepeatedImageDataset(val_paths, references, crop, training=False)
    digests["validation_inputs"] = _images_digest(val_paths)
    return train, val, digests, len(references)


def load_still_evaluation(root, input_dir=None, reference_dir=None, source="stills-split"):
    if source_mode(source) != "stills-split":
        raise ValueError("Paired evaluation requires a held-out training split")
    _, _, digests, _ = build_still_datasets(root, source, None, input_dir, reference_dir)
    names = _split_names(SPLIT["test_list"])
    raw, ref = still_dirs(root, input_dir, reference_dir)
    pairs = list(zip(_still_images(raw, names), _still_images(ref, names)))
    if len(pairs) != SPLIT["test_count"]:
        raise ValueError(f"Expected {SPLIT['test_count']} distinct evaluation pairs")
    test_digest = _images_digest([path for pair in pairs for path in pair])
    return pairs, digests, test_digest
