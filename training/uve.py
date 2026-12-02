import argparse
import hashlib
import json
import math
import os
import random
import time
from contextlib import contextmanager
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.layout import SPEC, configured_path, sequence_root, source_mode
from training.losses import ABLATIONS, EnhancementLoss, discriminator_loss
from models.uve import load_checkpoint


SEEDS = (4, 42, 123, 3407, 2024)
DEFAULTS = dict(source="sequence", seed=42, batch_size=8, crop=256, lr=2e-4, workers=0, drop_loss=None,
                max_train_batches=None, max_val_batches=None)
ROOT = Path(__file__).resolve().parents[1]


def arguments():
    parser = argparse.ArgumentParser(description="Train a five-frame reconstruction and refinement model with unpaired clean images.")
    parser.add_argument("--data-root", type=Path, default=ROOT / "LRM",
                        help="Dataset root (default: LRM/ under the repository root)")
    parser.add_argument("--source", metavar="{sequence,stills,stills-split}",
                        help="Train on sequences (default), all still images, or a held-out split of still images")
    parser.add_argument("--input-dir", help="Still-image input directory, relative to --data-root or absolute")
    parser.add_argument("--reference-dir", help="Still-image reference directory, relative to --data-root or absolute")
    parser.add_argument("--sequence-dir", help="Sequence directory containing manifests/, relative to --data-root or absolute")
    parser.add_argument("--style-weights", type=Path,
                        help="Local torchvision vgg16-397923af.pth. Required unless --drop-loss clean_domain")
    parser.add_argument("--drop-loss", choices=ABLATIONS, help="Ablate one loss term for this run")
    parser.add_argument("--output", type=Path, help="Parent for seed-specific directories (default: runs/ under the repository root)")
    parser.add_argument("--resume", type=Path, help="Continue from last.pt; --epochs is the total desired epoch count")
    parser.add_argument("--seed", type=int, choices=SEEDS, help="Run one independent seed (default 42)")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, help="Clips per batch (default 8)")
    parser.add_argument("--crop", type=int, help="Square crop size (default 256)")
    parser.add_argument("--lr", type=float, help="Learning rate for both Adam optimizers (default 0.0002)")
    parser.add_argument("--workers", type=int, help="Data loader processes (default 0)")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--max-train-batches", type=int, help="Limit batches per epoch for a smoke test")
    parser.add_argument("--max-val-batches", type=int, help="Limit validation batches for a smoke test")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    return args


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def build_sequence_datasets(root, crop, sequence_dir=None):
    from data.datasets import SequenceDataset, load_references, protocol_path

    directory = sequence_root(root, sequence_dir) / "manifests"
    references = list(load_references(root, sequence_dir))
    if not references:
        raise ValueError("Empty prepared clean reference pool")
    protocol = json.loads(protocol_path(root).read_text(encoding="utf-8-sig"))
    split_key = SPEC["fields"]["sequence"]
    digests = {split_key: protocol[split_key]}
    identities = [(row["domain"], row["sha256"], row["rgb_sha256"]) for row in protocol["references"]]
    if len(identities) != len(references):
        raise ValueError("Prepared reference inventory and reference loader disagree")
    digests["clean_reference_manifest"] = hashlib.sha256(json.dumps(identities).encode("ascii")).hexdigest()
    train = SequenceDataset(directory / "train.jsonl", references, crop, training=True)
    val = SequenceDataset(directory / "val.jsonl", references, crop, training=False)
    return train, val, digests, len(references)


def prepare_data(root, settings, device):
    from data.datasets import build_still_datasets

    sequence_dir = settings.get("sequence_dir")
    if source_mode(settings["source"]) == "sequence":
        train, val, digests, count = build_sequence_datasets(root, settings["crop"], sequence_dir)
    else:
        train, val, digests, count = build_still_datasets(
            root, settings["source"], settings["crop"], settings.get("input_dir"),
            settings.get("reference_dir"), sequence_dir)
    options = dict(batch_size=settings["batch_size"], num_workers=settings["workers"], pin_memory=device.type == "cuda")
    return DataLoader(train, shuffle=True, **options), DataLoader(val, shuffle=False, **options), digests, count


def run_epoch(model, discriminator, objective, loader, device, limit, optimizers=None):
    training = optimizers is not None
    model.train(training)
    if discriminator is not None:
        discriminator.train(training).requires_grad_(training)
    sums = {}
    clips = 0
    started = time.perf_counter()
    with torch.set_grad_enabled(training):
        batches = min(len(loader), limit) if limit is not None else len(loader)
        for index, batch in enumerate(islice(loader, limit), 1):
            source = batch["observed"].to(device, non_blocking=True)
            clean = batch["clean"].to(device, non_blocking=True)
            if training:
                gen_opt, disc_opt = optimizers
                gen_opt.zero_grad(set_to_none=True)
            output = model(source)
            disc_loss = source.new_zeros(())
            if discriminator is not None:
                if training:
                    disc_opt.zero_grad(set_to_none=True)
                    discriminator.train().requires_grad_(True)
                disc_loss = discriminator_loss(discriminator, output["enhanced"], clean)
                if not torch.isfinite(disc_loss):
                    raise FloatingPointError("Nonfinite discriminator loss")
                if training:
                    disc_loss.backward()
                    torch.nn.utils.clip_grad_norm_(discriminator.parameters(), 1.0, error_if_nonfinite=True)
                    disc_opt.step()
                    discriminator.eval().requires_grad_(False)
            metrics = objective(source, output, clean, discriminator)
            metrics["discriminator"] = disc_loss.detach()
            keys = tuple(metrics)
            values = torch.stack([metrics[k].detach() for k in keys]).cpu().tolist()
            if not all(math.isfinite(v) for v in values):
                raise FloatingPointError(f"Nonfinite losses: {dict(zip(keys, values))}")
            if training:
                metrics["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                gen_opt.step()
            size = len(source)
            for key, value in zip(keys, values):
                sums[key] = sums.get(key, 0.0) + size * value
            clips += size
            if index == 1 or index % 5 == 0 or index == batches:
                phase = "train" if training else "val"
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                seconds_per_batch = (time.perf_counter() - started) / index
                minutes_left = (batches - index) * seconds_per_batch / 60
                print(f"{phase} batch {index}/{batches}, generator loss {values[keys.index('total')]:.5f}, "
                      f"{seconds_per_batch:.2f} s/batch, ~{minutes_left:.1f} min left in {phase}", flush=True)
    if not clips:
        raise ValueError("No sequence batches in epoch")
    return dict(clips=clips, **{key: value / clips for key, value in sums.items()})


def atomic_write(path, value):
    with NamedTemporaryFile(dir=path.parent, delete=False, prefix=path.name + ".", suffix=".tmp") as stream:
        pending = Path(stream.name)
    try:
        if path.suffix == ".pt":
            torch.save(value, pending)
        else:
            pending.write_text(value, encoding="utf-8")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def configure_run(args, architecture, config):
    checkpoint = None
    resume_path = args.resume.expanduser().resolve(strict=True) if args.resume is not None else None
    if resume_path is not None:
        checkpoint = load_checkpoint(resume_path)
        if (checkpoint.get("architecture") != architecture or checkpoint.get("model_config") != config
                or "optimizer" not in checkpoint or "best_generator" not in checkpoint):
            raise ValueError("--resume requires a matching full last.pt checkpoint")
    settings = dict(DEFAULTS)
    if checkpoint is not None:
        settings.update(checkpoint["training_settings"])
    for key in DEFAULTS:
        value = getattr(args, key)
        if value is not None:
            if key == "source" and checkpoint is not None and source_mode(value) == source_mode(settings[key]):
                continue
            if checkpoint is not None and value != settings[key]:
                raise ValueError(f"Resume keeps {key}={settings[key]}; omit the override")
            settings[key] = value
    mode = source_mode(settings["source"])
    root = args.data_root.expanduser().resolve(strict=True)
    roles = {"sequence": ("sequence",), "stills": ("input", "reference", "sequence"),
             "stills-split": ("input", "reference")}[mode]
    for role in ("input", "reference", "sequence"):
        key = role + "_dir"
        supplied = getattr(args, key)
        if role not in roles:
            if supplied is not None:
                raise ValueError(f"--{role}-dir does not apply to --source {mode}")
            continue
        location = configured_path(root, role, supplied if supplied is not None else settings.get(key))
        settings[key] = (location.relative_to(root) if location.is_relative_to(root) else location).as_posix()
    if settings["crop"] < 32 or settings["batch_size"] < 1 or not (0 < settings["lr"] < math.inf) or settings["workers"] < 0:
        raise ValueError("Require crop >= 32, positive batch size, finite positive learning rate and nonnegative workers")
    if any(settings[k] is not None and settings[k] < 1 for k in ("max_train_batches", "max_val_batches")):
        raise ValueError("Batch limits must be positive")
    if checkpoint is not None and args.epochs <= checkpoint["epoch"]:
        raise ValueError(f"--epochs must exceed checkpoint epoch {checkpoint['epoch']}")
    parent = ROOT / "runs" if args.output is None else args.output.expanduser().resolve()
    output = parent / f"seed_{settings['seed']}"
    if resume_path is not None and args.output is None:
        output = resume_path.parent
    return settings, output, checkpoint


@contextmanager
def reserve_run(output, resume_path):
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".training.lock").open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Cannot reserve training directory: {output}") from exc
        if any((output / name).exists() for name in ("last.pt", "best.pt", "history.jsonl")):
            if resume_path != output / "last.pt":
                raise FileExistsError(f"Existing run: {output}. Resume its last.pt or use an unused output directory")
        yield


def main():
    args = arguments()
    from models.uve import ARCHITECTURE, MODEL_CONFIG

    resume_path = args.resume.expanduser().resolve(strict=True) if args.resume is not None else None
    version = resume_path.stat().st_mtime_ns if resume_path else None
    settings, output, checkpoint = configure_run(args, ARCHITECTURE, MODEL_CONFIG)
    if settings["drop_loss"] != "clean_domain" and args.style_weights is None:
        raise ValueError("Pass --style-weights with the local torchvision vgg16-397923af.pth file")
    with reserve_run(output, resume_path):
        if resume_path is not None and resume_path.stat().st_mtime_ns != version:
            raise RuntimeError("The saved run advanced during startup; resume again from the current last.pt")
        train_run(args, settings, output, checkpoint)


def train_run(args, settings, output, checkpoint):
    from models.generator import PatchDiscriminator
    from models.uve import ARCHITECTURE, MODEL_CONFIG, VideoEnhancer

    root = args.data_root.expanduser().resolve(strict=True)
    uses_style = settings["drop_loss"] != "clean_domain"
    style = args.style_weights.expanduser().resolve(strict=True) if uses_style else None
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    seed = settings["seed"]
    seed_all(seed)
    train, val, digests, ref_count = prepare_data(root, settings, device)
    model = VideoEnhancer(**MODEL_CONFIG).to(device)
    discriminator = None if settings["drop_loss"] == "adversarial" else PatchDiscriminator().to(device)
    objective = EnhancementLoss(style, settings["drop_loss"]).eval().to(device)
    style_digest = objective.style.digest if uses_style else None
    gen_opt = torch.optim.Adam(model.parameters(), lr=settings["lr"])
    disc_opt = torch.optim.Adam(discriminator.parameters(), lr=settings["lr"]) if discriminator is not None else None
    start, history, best, best_generator = 1, [], math.inf, None
    if checkpoint is not None:
        if checkpoint["data_digests"] != digests or checkpoint["style_sha256"] != style_digest:
            raise ValueError("Resume requires the same split manifests, clean reference order and style weights")
        model.load_state_dict(checkpoint["model"])
        gen_opt.load_state_dict(checkpoint["optimizer"])
        if discriminator is not None:
            discriminator.load_state_dict(checkpoint["discriminator"])
            disc_opt.load_state_dict(checkpoint["disc_optimizer"])
        start, history = checkpoint["epoch"] + 1, checkpoint["history"]
        best, best_generator = checkpoint["best_score"], checkpoint["best_generator"]
        del checkpoint
    if best_generator is not None:
        atomic_write(output / "best.pt", best_generator)
    info = dict(architecture=ARCHITECTURE, model_config=MODEL_CONFIG, training_settings=settings,
                weights=objective.weights, style_sha256=style_digest, data_digests=digests, device=str(device),
                torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else device.type,
                epochs=args.epochs, start_epoch=start,
                train_clips=len(train.dataset), val_clips=len(val.dataset), clean_images=ref_count,
                validation_score="minimum weighted generator loss excluding the discriminator-dependent term")
    atomic_write(output / "run_config.json", json.dumps(info, ensure_ascii=False, indent=2))
    print(json.dumps(info, ensure_ascii=False), flush=True)
    for epoch in range(start, args.epochs + 1):
        epoch_seed = np.random.SeedSequence([seed, epoch]).generate_state(1, dtype=np.uint64)[0]
        seed_all(int(epoch_seed))
        fit = run_epoch(model, discriminator, objective, train, device, settings["max_train_batches"], (gen_opt, disc_opt))
        seed_all(seed)
        validation = run_epoch(model, discriminator, objective, val, device, settings["max_val_batches"])
        score = validation["selection"]
        improved = score < best
        if improved:
            best = score
            best_generator = dict(architecture=ARCHITECTURE, model_config=MODEL_CONFIG, seed=seed, epoch=epoch,
                                  training_settings=settings, data_digests=digests, style_sha256=style_digest,
                                  validation_score=best, model={key: tensor.detach().to("cpu", copy=True)
                                                                for key, tensor in model.state_dict().items()})
        row = dict(epoch=epoch, train=fit, val=validation, selection_score=score, best_epoch=best_generator["epoch"])
        history.append(row)
        state = dict(architecture=ARCHITECTURE, model_config=MODEL_CONFIG, model=model.state_dict(), epoch=epoch,
                     seed=seed, discriminator=discriminator.state_dict() if discriminator is not None else None,
                     optimizer=gen_opt.state_dict(), disc_optimizer=disc_opt.state_dict() if disc_opt is not None else None,
                     data_digests=digests, style_sha256=style_digest,
                     training_settings=settings, best_score=best, best_generator=best_generator, history=history)
        atomic_write(output / "last.pt", state)
        if improved:
            atomic_write(output / "best.pt", best_generator)
        atomic_write(output / "history.jsonl", "".join(json.dumps(item) + "\n" for item in history))
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
