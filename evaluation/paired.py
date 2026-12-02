import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image

from inference.windows import enhance_sequence
from data.datasets import file_hash, load_heldout_pairs, load_still_evaluation, protocol_path
from data.layout import SPEC, source_mode
from models.uve import ARCHITECTURE, VideoEnhancer, load_checkpoint


SEEDS = (4, 42, 123, 3407, 2024)
METRICS = ("PSNR", "SSIM", "LPIPS")
ALEXNET_SHA256 = "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02"


def arguments():
    parser = argparse.ArgumentParser(description="Evaluate validation-selected generators on the held-out image pairs.")
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[1] / "LRM")
    parser.add_argument("--input-dir", type=Path, help="Input image directory for split stills, relative to --data-root or absolute")
    parser.add_argument("--reference-dir", type=Path, help="Reference directory for split stills, relative to --data-root or absolute")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--runs", type=Path, help="Root with seed_{4,42,123,3407,2024}/best.pt")
    source.add_argument("--checkpoint", type=Path, help="Evaluate one best.pt and report that run individually")
    parser.add_argument("--alexnet-weights", type=Path,
                        help="Local alexnet-owt-7be5be79.pth (default: torchvision's local hub cache)")
    parser.add_argument("--output", type=Path, required=True, help="New directory for per-image CSV and summary JSON")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--tile", type=int, default=256, help="Generator tile edge (0 for a single full-image pass)")
    parser.add_argument("--halo", type=int, default=64, help="Overlapping generator context in pixels")
    args = parser.parse_args()
    if min(args.tile, args.halo) < 0:
        parser.error("Tile and halo must be nonnegative")
    return args


def load_lpips(weights_path, device):
    import lpips

    path = weights_path or Path(torch.hub.get_dir()) / "checkpoints" / "alexnet-owt-7be5be79.pth"
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Pass --alexnet-weights with the local alexnet-owt-7be5be79.pth file. Missing: {path}")
    if file_hash(path) != ALEXNET_SHA256:
        raise ValueError(f"Unexpected AlexNet checkpoint SHA-256: {path}")
    net = lpips.LPIPS(net="alex", version="0.1", pretrained=True, pnet_rand=True, verbose=False)
    state = torch.load(path, map_location="cpu", weights_only=True)
    trunk = {name: state["features." + name.split(".", 1)[1]] for name in net.net.state_dict()}
    net.net.load_state_dict(trunk, strict=True)
    return net.requires_grad_(False).to(device).eval()


def read_rgb(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"), dtype=np.uint8)


def scores(restored, target, perceptual, device):
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    if restored.shape != target.shape or target.ndim != 3 or target.shape[2] != 3:
        raise ValueError(f"Prediction and aligned reference must have equal RGB shapes: {restored.shape}, {target.shape}")
    if min(target.shape[:2]) < 32:
        raise ValueError("LPIPS-AlexNet requires images with both dimensions at least 32")
    with np.errstate(divide="ignore"):
        psnr = float(peak_signal_noise_ratio(target, restored, data_range=255))
    ssim = float(structural_similarity(target, restored, data_range=255, channel_axis=-1))

    def normalized(rgb):
        return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device, torch.float32).div_(127.5).sub_(1)

    lpips_value = float(perceptual(normalized(restored), normalized(target)).item())
    if math.isnan(psnr) or not all(math.isfinite(value) for value in (ssim, lpips_value)):
        raise FloatingPointError("Nonfinite full-reference metric")
    return dict(PSNR=psnr, SSIM=ssim, LPIPS=lpips_value)


def load_run(path, expected_seed, device, data_digests, state=None):
    if state is None:
        state = load_checkpoint(path)
    if "validation_score" not in state:
        raise ValueError(f"Expected a validation-selected best.pt for {ARCHITECTURE}: {path}")
    seed, epoch = state["seed"], state["epoch"]
    if seed not in SEEDS or (expected_seed is not None and seed != expected_seed) or epoch < 1:
        raise ValueError(f"Unexpected training seed or epoch in {path}")
    settings = dict(state["training_settings"])
    settings["source"] = source_mode(settings.get("source", SPEC["legacy_sources"]["sequence"]))
    for name in ("input_dir", "reference_dir", "sequence_dir"):
        settings.pop(name, None)
    if settings.pop("seed") != seed:
        raise ValueError(f"Training settings and checkpoint disagree on seed: {path}")
    digests = dict(state["data_digests"])
    expected = dict(data_digests)
    if "source" in digests:
        digests["source"] = source_mode(digests["source"])
        if digests["source"] != settings["source"]:
            raise ValueError(f"Checkpoint data inventory disagrees with its training settings: {path}")
    if "source" in expected:
        expected["source"] = source_mode(expected["source"])
    if digests != expected:
        raise ValueError(f"The checkpoint training data differ from this evaluation protocol: {path}")
    recipe = dict(settings=settings, model_config=state["model_config"], data_digests=digests,
                  style_sha256=state["style_sha256"])
    model = VideoEnhancer(**state["model_config"])
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval(), seed, epoch, recipe


def json_number(value):
    return "Infinity" if value == math.inf else value


@torch.inference_mode()
def evaluate_run(model, seed, pairs, perceptual, device, tile, halo, temporary):
    rows = []
    for raw_path, ref_path in pairs:
        enhance_sequence(model, [raw_path], temporary, device, tile, halo, preserve_extensions=True)
        prediction = temporary / (raw_path.name + ".png")
        restored, target = read_rgb(prediction), read_rgb(ref_path)
        measured = scores(restored, target, perceptual, device)
        prediction.unlink()
        rows.append(dict(seed=seed, image=raw_path.name, width=target.shape[1], height=target.shape[0], **measured))
    return rows


def evaluation_inputs(root, source, input_dir=None, reference_dir=None):
    mode = source_mode(source)
    if mode == "stills-split":
        return load_still_evaluation(root, input_dir=input_dir, reference_dir=reference_dir, source=source)
    if mode == "stills":
        raise ValueError("Training used the full input pool. Paired evaluation requires a run with a held-out split. "
                         "Use infer.py --mode single for image enhancement.")
    if input_dir is not None or reference_dir is not None:
        raise ValueError("Sequence checkpoints use the paired files recorded in the prepared manifest under --data-root.")
    pairs = load_heldout_pairs(root)
    manifest = protocol_path(root)
    protocol = json.loads(manifest.read_text(encoding="utf-8"))
    identities = [(row["domain"], row["sha256"], row["rgb_sha256"]) for row in protocol["references"]]
    sequence_key = SPEC["fields"]["sequence"]
    data_digests = {sequence_key: protocol[sequence_key],
                    "clean_reference_manifest": hashlib.sha256(json.dumps(identities).encode("ascii")).hexdigest()}
    return pairs, data_digests, file_hash(manifest)


def main():
    args = arguments()
    root = args.data_root.expanduser().resolve(strict=True)
    destination = args.output.expanduser().resolve()
    if destination.exists():
        raise FileExistsError(f"Choose a new output directory: {destination}")
    checkpoints = ([(seed, args.runs.expanduser() / f"seed_{seed}" / "best.pt") for seed in SEEDS]
                   if args.runs else [(None, args.checkpoint.expanduser())])
    for _, path in checkpoints:
        if not path.is_file():
            raise FileNotFoundError(path)
    first_state = load_checkpoint(checkpoints[0][1])
    settings = first_state["training_settings"]
    training_source = settings.get("source", SPEC["legacy_sources"]["sequence"])
    input_dir = args.input_dir or settings.get("input_dir")
    reference_dir = args.reference_dir or settings.get("reference_dir")
    pairs, data_digests, protocol_sha256 = evaluation_inputs(root, training_source, input_dir, reference_dir)
    if len(pairs) != SPEC["splits"]["test_count"]:
        raise ValueError("The number of aligned holdout pairs differs from the evaluation split")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    perceptual = load_lpips(args.alexnet_weights, device)
    destination.parent.mkdir(parents=True, exist_ok=True)
    runs, averages, shared_recipe = [], [], None
    with TemporaryDirectory(dir=destination.parent, prefix=".paired-eval-") as temporary:
        working = Path(temporary)
        report = working / "report"
        report.mkdir()
        with (report / "per_image.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=("seed", "image", "width", "height", *METRICS))
            writer.writeheader()
            for expected, path in checkpoints:
                model, seed, epoch, recipe = load_run(path, expected, device, data_digests, first_state)
                first_state = None
                if shared_recipe is not None and recipe != shared_recipe:
                    raise ValueError("The five runs must share training settings, model configuration, style weights and data manifests")
                shared_recipe = recipe
                rows = evaluate_run(model, seed, pairs, perceptual, device, args.tile, args.halo, working)
                del model
                writer.writerows(rows)
                means = {key: statistics.fmean(row[key] for row in rows) for key in METRICS}
                averages.append(means)
                runs.append(dict(seed=seed, epoch=epoch, images=len(rows), checkpoint_sha256=file_hash(path),
                                 image_mean={k: json_number(v) for k, v in means.items()}))
                print(f"seed {seed}, epoch {epoch}, {len(pairs)} pairs: {means}", flush=True)
        settings = shared_recipe["settings"]
        capped = any(settings.get(key) is not None for key in ("max_train_batches", "max_val_batches"))
        summary = dict(architecture=ARCHITECTURE, images_per_seed=len(pairs), tile=args.tile, halo=args.halo,
                       training_scope="capped smoke test" if capped else "uncapped training, selected epoch reported per run",
                       training_recipe=shared_recipe, evaluation_protocol_sha256=protocol_sha256,
                       generator_input="one RGB exposure repeated five times, center output",
                       image_protocol="native-size rounded uint8 RGB, scikit-image PSNR and channelwise SSIM (7x7), LPIPS AlexNet v0.1",
                       alexnet_sha256=ALEXNET_SHA256, runs=runs)
        if args.runs:
            across = {}
            for key in METRICS:
                values = [row[key] for row in averages]
                across[key] = dict(mean=json_number(statistics.fmean(values)),
                                   sample_std=statistics.stdev(values) if all(map(math.isfinite, values)) else None)
            summary.update(across_seeds=across, standard_deviation_dof=1)
        (report / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        report.rename(destination)
    print(destination, flush=True)


if __name__ == "__main__":
    main()
