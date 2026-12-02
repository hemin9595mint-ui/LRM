from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data.sequence import IMAGE_EXTENSIONS, discover_sequences
from inference.windows import enhance_sequence
from models.scratch import DirectEnhancer
from models.uve import VideoEnhancer, load_checkpoint


def input_groups(source, mode):
    if source.is_file():
        if source.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"不支持的图片类型：{source}")
        return [(Path("."), [source])]
    groups = []
    for folder, paths in discover_sequences(source):
        if mode == "single":
            groups.extend((folder, [path]) for path in paths)
            continue
        previous_size = None
        for path in paths:
            with Image.open(path) as image:
                size = image.size
            if size != previous_size:
                groups.append((folder, []))
            groups[-1][1].append(path)
            previous_size = size
    if not groups:
        raise ValueError(f"没有找到输入图片：{source}")
    return groups


def folders_with_duplicate_stems(groups):
    seen = set()
    ambiguous = set()
    for folder, paths in groups:
        for path in paths:
            key = (folder, path.stem.casefold())
            if key in seen:
                ambiguous.add(folder)
            seen.add(key)
    return ambiguous


@torch.inference_mode()
def scene_context(model, paths, device):
    total = None
    for start in range(0, len(paths), 16):
        thumbs = []
        for path in paths[start:start + 16]:
            with Image.open(path) as image:
                tiny = image.convert("RGB").resize((64, 64), Image.Resampling.BOX)
                thumbs.append(torch.from_numpy(np.array(tiny)).permute(2, 0, 1))
        clip = torch.stack(thumbs).unsqueeze(0).to(device=device, dtype=torch.float32).div_(255)
        weighted = model.scene_features(clip).float() * len(thumbs)
        total = weighted if total is None else total + weighted
    return total / len(paths)


def load_model(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and state.get("architecture") == "lrm1_scratch_v1":
        model = DirectEnhancer(state["model_config"])
    else:
        state = load_checkpoint(path, state)
        model = VideoEnhancer(**state["model_config"])
    model.load_state_dict(state["model"], strict=True)
    print(f"Generator: {state['architecture']}, epoch {state.get('epoch')}, checkpoint {path.name}", flush=True)
    return model.to(device).eval()


def predict(args):
    source, destination = (p.expanduser().resolve() for p in (args.input, args.output))
    if source.is_relative_to(destination) or destination.is_relative_to(source):
        raise ValueError("请将输入和输出放在互不包含的独立路径")
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise FileExistsError(f"请选择新的输出目录或空目录：{destination}")
    groups = input_groups(source, args.mode)
    ambiguous = folders_with_duplicate_stems(groups)
    device_name = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(device_name)
    model = load_model(args.checkpoint.expanduser(), device)
    destination.mkdir(parents=True, exist_ok=True)
    marker = destination / ".inference-in-progress"
    marker.touch(exist_ok=False)
    try:
        if any(p != marker for p in destination.iterdir()):
            raise FileExistsError(f"输出目录已有其他内容：{destination}")
        count = sum(len(paths) for _, paths in groups)
        print(f"{device} | {len(groups)} 组，共 {count} 张原尺寸 PNG | 分块 {args.tile}，上下文 {args.halo}",
              flush=True)
        for folder, paths in groups:
            if isinstance(model, DirectEnhancer):
                model.scene_override = scene_context(model, paths, device)
            enhance_sequence(model, paths, destination / folder, device, args.tile, args.halo,
                             preserve_extensions=folder in ambiguous)
            print(f"{folder / paths[0].name}  已输出 {len(paths)} 张", flush=True)
    finally:
        marker.unlink()
