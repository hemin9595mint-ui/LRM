import argparse
import json
import math
import random
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.layout import SPEC, configured_path, sequence_root

ARCHITECTURE = "lrm1_scratch_v1"
MODEL_CONFIG = dict(width=32, depth=4, state_size=4, sigma=3.0, illumination_mode="retinex")
DEFAULTS = dict(train=None, val=None, target=None, seed=42, crop=192, batch_size=2, workers=0, lr=2e-4,
                max_train_batches=None, max_val_batches=None)


def arguments():
    parser = argparse.ArgumentParser(description="Train a five-frame underwater enhancement generator and PatchGAN from scratch.", argument_default=argparse.SUPPRESS)
    parser.add_argument("--bundle-root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Project root containing the LRM data directory and runs/")
    parser.add_argument("--resume", type=Path, help="Continue a scratch run from its last.pt")
    parser.add_argument("--output", type=Path, help="Run directory (default runs/scratch or resumed directory)")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--epochs", type=int, default=20, help="Final training epoch, counted from 1 (default 20)")
    parser.add_argument("--train", help="Training sequence manifest, relative to --bundle-root or absolute")
    parser.add_argument("--val", help="Validation sequence manifest, relative to --bundle-root or absolute")
    parser.add_argument("--target", help="Independent image directory, relative to --bundle-root or absolute")
    for key in ("seed", "crop", "batch_size", "workers", "max_train_batches", "max_val_batches"):
        label = "Optional batch limit for smoke tests" if key.startswith("max_") else f"Default {DEFAULTS[key]}"
        parser.add_argument("--" + key.replace("_", "-"), type=int, help=label)
    parser.add_argument("--lr", type=float, help="Learning rate for both Adam optimizers (default 0.0002)")
    args = parser.parse_args()
    root = args.bundle_root.expanduser().resolve(strict=True)
    checkpoint, resume_path = None, None
    if hasattr(args, "resume"):
        resume_path = (root / args.resume).resolve(strict=True)
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=True)
        if (checkpoint.get("architecture") != ARCHITECTURE or "training_settings" not in checkpoint
                or "best_generator" not in checkpoint):
            parser.error("--resume requires last.pt from a scratch-v1 training run")
    settings = dict(checkpoint["training_settings"] if checkpoint is not None else DEFAULTS)
    for key in DEFAULTS:
        if hasattr(args, key):
            value = getattr(args, key)
            if checkpoint is not None and settings[key] != value:
                parser.error(f"Resume keeps {key}={settings[key]}; omit the override")
            settings[key] = value
    data_root = root / "LRM"
    for split in ("train", "val"):
        if settings[split] is None:
            directory = sequence_root(data_root) / "manifests"
            settings[split] = (directory / f"{split}.jsonl").relative_to(root).as_posix()
    if settings["target"] is None:
        settings["target"] = configured_path(data_root, "input").relative_to(root).as_posix()
    if settings["batch_size"] < 1 or settings["crop"] < 32 or settings["workers"] < 0:
        parser.error("Use positive batch size, crop >= 32 and nonnegative workers")
    if not math.isfinite(settings["lr"]) or settings["lr"] <= 0:
        parser.error("--lr must be finite and positive")
    if any(settings[k] is not None and settings[k] < 1 for k in ("max_train_batches", "max_val_batches")):
        parser.error("Batch limits must be positive")
    completed = checkpoint["epoch"] if checkpoint is not None else 0
    if args.epochs <= completed:
        parser.error(f"--epochs must exceed the completed training epoch ({completed})")
    default_output = resume_path.parent if resume_path else root / "runs/scratch"
    output = (root / getattr(args, "output", default_output)).resolve()
    if any((output / name).exists() for name in ("last.pt", "generator.pt", "history.jsonl")):
        if resume_path != output / "last.pt":
            parser.error(f"Existing run at {output}; resume its last.pt or choose an unused --output")
    return args, root, output, settings, checkpoint


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def manifest_ids(path):
    if path.suffix.lower() != ".jsonl":
        return set()
    with path.open(encoding="utf-8-sig") as stream:
        rows = (json.loads(line) for line in stream if line.strip())
        return {(k, str(row[k])) for row in rows for k in ("source_id", "group_id") if row.get(k) is not None}


def make_loaders(root, settings, device):
    from data.scratch_training import DirectDataset

    train_path, val_path, target = [(root / settings[k]).resolve(strict=True) for k in ("train", "val", "target")]
    if train_path == val_path or manifest_ids(train_path) & manifest_ids(val_path):
        raise ValueError("Training and validation share source videos, groups or manifests")
    train = DirectDataset(train_path, target, settings["crop"], training=True)
    val = DirectDataset(val_path, target, settings["crop"], training=False)
    used = {p for clip in train.clips for p in clip}
    if any(frame in used for clip in val.clips for frame in clip):
        raise ValueError("Training and validation share frame files")
    opts = dict(batch_size=settings["batch_size"], num_workers=settings["workers"], pin_memory=device.type == "cuda")
    return DataLoader(train, shuffle=True, **opts), DataLoader(val, shuffle=False, **opts)


def epoch_metrics(loader, model, objective, device, epoch, settings, discriminator=None, optimizers=None,
                  single_view="center_frame"):
    training = optimizers is not None
    model.train(training)
    objective.train(training)
    if discriminator is not None:
        discriminator.train(training)
    limit = settings["max_train_batches" if training else "max_val_batches"]
    totals = {}
    counts = {}
    steps_per_epoch = min(len(loader), limit) if limit is not None else len(loader)
    with torch.set_grad_enabled(training):
        for step, batch in enumerate(islice(loader, limit)):
            if training:
                batch_number = (epoch - 1) * steps_per_epoch + step
                modes = ("raw_single" if batch_number % 4 == 3 else "sequence",)
            else:
                modes = ("sequence", single_view)
            for mode in modes:
                metrics = objective(model, batch, device, training, discriminator=discriminator,
                                    optimizers=optimizers, mode=mode)
                if "total" not in metrics:
                    raise KeyError("Objective returned no total")
                n = len(batch["observed"])
                store = totals.setdefault(mode, {})
                counts[mode] = counts.get(mode, 0) + n
                for key, loss in metrics.items():
                    value = loss.detach().item()
                    if not math.isfinite(value):
                        raise FloatingPointError(f"Nonfinite {mode}/{key} loss at batch {step}")
                    store[key] = store.get(key, 0.) + value * n
    if not counts:
        raise ValueError("No samples available")
    return {mode: {"samples": counts[mode], **{k: v / counts[mode] for k, v in sums.items()}}
            for mode, sums in totals.items()}


def atomic_write(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp", prefix=path.name + ".") as file:
        tmp = Path(file.name)
    try:
        if path.suffix == ".pt":
            torch.save(data, tmp)
        else:
            tmp.write_text(data, encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    args, root, output, settings, checkpoint = arguments()
    from models.scratch_blocks import FUnIEUpDiscriminator
    from models.scratch import DirectEnhancer
    from training.scratch_objective import ScratchObjective

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    seed_all(settings["seed"])
    train, val = make_loaders(root, settings, device)
    config = dict(MODEL_CONFIG) if checkpoint is None else checkpoint["model_config"]
    model = DirectEnhancer(config).requires_grad_(True).to(device)
    discriminator = FUnIEUpDiscriminator().requires_grad_(True).to(device)
    objective = ScratchObjective().to(device)
    opt_g = torch.optim.Adam(model.parameters(), lr=settings["lr"])
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=settings["lr"])
    start, best, best_generator, history = 1, math.inf, None, []
    single_view = "center_frame"
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"], strict=True)
        discriminator.load_state_dict(checkpoint["discriminator"], strict=True)
        opt_g.load_state_dict(checkpoint["optimizer"])
        opt_d.load_state_dict(checkpoint["disc_optimizer"])
        start, best = checkpoint["epoch"] + 1, checkpoint["best"]
        history = checkpoint["history"]
        if history and SPEC["scratch_single_metric"] in history[-1]["val"]:
            single_view = SPEC["scratch_single_metric"]
        best_generator = checkpoint["best_generator"]
        if (best_generator["architecture"] != ARCHITECTURE or best_generator["model_config"] != config
                or not (0 < best_generator["epoch"] < start)):
            raise ValueError("Invalid incumbent generator in resume checkpoint")
        del checkpoint
    output.mkdir(parents=True, exist_ok=True)
    if best_generator is not None:
        atomic_write(output / "generator.pt", best_generator)
    info = dict(architecture=ARCHITECTURE, model_config=config, training_settings=settings, device=str(device),
                epochs=args.epochs, start_epoch=start, train_clips=len(train.dataset), val_clips=len(val.dataset),
                target_images=len(train.dataset.clean_images))
    atomic_write(output / "run_config.json", json.dumps(info, ensure_ascii=False, indent=2))
    print(json.dumps(info, ensure_ascii=False), flush=True)
    for epoch in range(start, args.epochs + 1):
        seed_all(settings["seed"] + epoch)
        fit = epoch_metrics(train, model, objective, device, epoch, settings, discriminator, (opt_g, opt_d))
        seed_all(settings["seed"])
        validation = epoch_metrics(val, model, objective, device, epoch, settings, single_view=single_view)
        score = .5 * (validation["sequence"]["total"] + validation[single_view]["total"])
        row = dict(epoch=epoch, train=fit, val=validation, selection_score=score)
        history.append(row)
        improved = score < best
        if improved:
            best = score
            best_generator = dict(architecture=ARCHITECTURE, model_config=config, epoch=epoch,
                                  model={k: t.detach().to("cpu", copy=True) for k, t in model.state_dict().items()})
        state = dict(architecture=ARCHITECTURE, model_config=config, model=model.state_dict(),
                     discriminator=discriminator.state_dict(), optimizer=opt_g.state_dict(), disc_optimizer=opt_d.state_dict(),
                     training_settings=settings, epoch=epoch, history=history, best=best, best_generator=best_generator)
        atomic_write(output / "last.pt", state)
        if improved:
            atomic_write(output / "generator.pt", best_generator)
        atomic_write(output / "history.jsonl", "".join(json.dumps(item) + "\n" for item in history))
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
