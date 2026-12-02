import argparse
import json
from collections import Counter
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from inference.predict import folders_with_duplicate_stems, input_groups, load_model, scene_context
from inference.windows import enhance_sequence
from models.scratch import DirectEnhancer


FLOP_CONVENTION = (
    "Algorithmic forward estimate. Dense convolution and matrix products use 2 FLOPs/MAC "
    "plus bias. Arithmetic, elementary functions and fused activations cost 1 per element, "
    "a two-sided clamp costs 2, and bilinear interpolation costs 7 per output. "
    "Reductions, pooling, normalization and explicit scan arithmetic are included. "
    "Data movement, shape operations and allocations cost 0."
)

DATA_OPS = set("""
    alias as_strided cat chunk clone constant_pad_nd contiguous copy_ detach empty empty_like
    empty_strided expand expand_as flatten flip full full_like lift_fresh movedim new_empty
    new_ones new_zeros ones ones_like pad permute reflect_pad1d reflection_pad2d repeat
    repeat_interleave replication_pad1d replication_pad2d reshape reshape_as resolve_conj
    select slice split split_with_sizes squeeze stack t to transpose unbind unflatten
    unsqueeze view view_as zeros zeros_like _to_copy _unsafe_view
""".split())

ELEMENTWISE = set("""
    abs div erf exp gelu leaky_relu log log1p logit mul neg reciprocal relu rsqrt sigmoid
    silu softplus sqrt square tanh
""".split())


def pooling_flops(name, args, out):
    image = args[0]
    batch_channels = prod(image.shape[:-2])
    if name in ("adaptive_avg_pool2d", "_adaptive_avg_pool2d"):
        axis_totals = []
        for src, dst in zip(image.shape[-2:], out.shape[-2:]):
            axis_totals.append(sum(((i + 1) * src + dst - 1) // dst - i * src // dst
                                   for i in range(dst)))
    else:
        kernel = args[1]
        stride = args[2] if len(args) > 2 and args[2] else kernel
        pad = args[3] if len(args) > 3 else [0, 0]
        def pair(values):
            return list(values) * 2 if len(values) == 1 else values
        axis_totals = []
        for src, dst, k, step, p in zip(image.shape[-2:], out.shape[-2:], pair(kernel), pair(stride), pair(pad)):
            axis_totals.append(sum(min(src, i * step - p + k) - max(0, i * step - p)
                                   for i in range(dst)))
    return batch_channels * prod(axis_totals)


def operation_cost(name, args, kwargs, result):
    if name in DATA_OPS:
        return 0, 0
    out = result[0] if isinstance(result, (tuple, list)) else result
    if not isinstance(out, torch.Tensor):
        return None, 0
    if not out.is_floating_point():
        return 0, 0
    n = out.numel()
    if name.rstrip("_") in ELEMENTWISE:
        return n, 0
    if name in ("add", "add_", "sub", "sub_", "rsub"):
        return n * (1 + (kwargs.get("alpha", 1) != 1)), 0
    if name == "addcmul":
        return n * (2 + (kwargs.get("value", 1) != 1)), 0
    if name == "clamp":
        lower = args[1] if len(args) > 1 else kwargs.get("min")
        upper = args[2] if len(args) > 2 else kwargs.get("max")
        return n * ((lower is not None) + (upper is not None)), 0
    if name in ("conv1d", "conv2d", "convolution", "_convolution") or name.startswith("conv_transpose"):
        x, w = args[:2]
        bias = args[2] if len(args) > 2 else None
        transposed = name.startswith("conv_transpose") or (name in ("convolution", "_convolution") and args[6])
        positions = x.numel() if transposed else n
        macs = positions * prod(w.shape[1:])
        return 2 * macs + (n if bias is not None else 0), macs
    if name == "linear":
        macs = n * args[1].shape[-1]
        return 2 * macs + (n if len(args) > 2 and args[2] is not None else 0), macs
    if name in ("mm", "bmm", "matmul", "mv", "dot"):
        macs = n * args[0].shape[-1]
        return 2 * macs, macs
    if name == "addmm":
        macs = n * args[1].shape[-1]
        extra = (kwargs.get("beta", 1) != 0) + (kwargs.get("alpha", 1) != 1) + (kwargs.get("beta", 1) not in (0, 1))
        return 2 * macs + n * extra, macs
    if name == "einsum" and args[0].replace(" ", "") == "bij,btjhw->btihw":
        macs = n * args[1][0].shape[-1]
        return 2 * macs, macs
    if name in ("mean", "sum"):
        return args[0].numel() if name == "mean" else args[0].numel() - n, 0
    if name in ("avg_pool2d", "adaptive_avg_pool2d", "_adaptive_avg_pool2d"):
        return pooling_flops(name, args, out), 0
    if name in ("layer_norm", "native_layer_norm"):
        groups = n // prod(args[1])
        affine = sum(v is not None for v in args[2:4])
        return (5 + affine) * n + 2 * groups, 0
    if name in ("batch_norm", "native_batch_norm", "_native_batch_norm_legit_no_training"):
        if name != "_native_batch_norm_legit_no_training" and args[5]:
            return None, 0
        affine = sum(v is not None for v in args[1:3])
        return (2 + affine) * n + 2 * args[0].shape[1], 0
    if name == "upsample_bilinear2d":
        return 7 * n, 0
    return None, 0


class ForwardOperationCounter(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.by_operator = Counter()
        self.macs = 0
        self.unsupported = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        namespace, _, name = func._schema.name.partition("::")
        cost, macs = operation_cost(name, args, kwargs, result) if namespace == "aten" else (None, 0)
        self.macs += macs
        if cost is None:
            self.unsupported[str(func)] += 1
        elif cost:
            self.by_operator[name] += cost
        return result


def count_flops(forward):
    with torch.inference_mode(), ForwardOperationCounter() as counter:
        forward()
    return dict(flops=sum(counter.by_operator.values()), macs=counter.macs, by_operator=dict(sorted(counter.by_operator.items())),
                unsupported=dict(sorted(counter.unsupported.items())))


@torch.inference_mode()
def time_images(model, source, device, tile, halo, warmup):
    if min(tile, halo, warmup) < 0:
        raise ValueError("Tile, halo and warmup must be nonnegative")
    device = torch.device(device)
    groups = input_groups(Path(source).expanduser().resolve(strict=True), "single")
    ambiguous = folders_with_duplicate_stems(groups)
    use_context = isinstance(model, DirectEnhancer)
    previous_context = model.scene_override if use_context else None

    def process(group, destination):
        folder, paths = group
        if use_context:
            model.scene_override = scene_context(model, paths, device)
        enhance_sequence(model, paths, destination / folder, device, tile, halo,
                         preserve_extensions=folder in ambiguous)

    try:
        with TemporaryDirectory(prefix="enhancement-timing-") as temporary:
            root = Path(temporary)
            output = root / "output"
            for _ in range(warmup):
                process(groups[0], root / "warmup")
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = perf_counter()
            for group in groups:
                process(group, output)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = perf_counter() - start
            count = sum(1 for file in output.rglob("*.png") if file.is_file())
            if count != len(groups):
                raise RuntimeError(f"Saved {count} predictions for {len(groups)} images")
    finally:
        if use_context:
            model.scene_override = previous_context
    return dict(images=count, total_seconds=elapsed, seconds_per_image=elapsed / count,
                warmup_passes=warmup, tile=tile, halo=halo, output_format="PNG",
                scope="native-resolution single images including read, enhancement and temporary PNG write")


@torch.inference_mode()
def benchmark_model(model, device, height=256, width=256, warmup=5, repeats=20):
    if min(height, width, repeats) < 1 or warmup < 0:
        raise ValueError("Image dimensions and repeats must be positive; warmup must be nonnegative")
    device = torch.device(device)
    image = torch.rand(1, 3, height, width, device=device)
    clip = image.unsqueeze(1).repeat(1, 5, 1, 1, 1)
    if isinstance(model, DirectEnhancer):
        thumb = F.interpolate(image, size=(64, 64), mode="area").unsqueeze(1)

        def forward():
            return model(clip, context=model.scene_features(thumb))["enhanced"][:, 2]
    else:
        def forward():
            return model.enhance(clip)[:, 2]

    operations = count_flops(forward)
    for _ in range(warmup):
        forward()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    for _ in range(repeats):
        forward()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    elapsed = perf_counter() - start
    parameters = sum(p.numel() for p in model.parameters())
    return dict(
        generator_parameters=parameters, generator_params_M=parameters / 1e6,
        image_hw=[height, width], input_tensor_shape=list(clip.shape), output_images_per_call=1,
        estimated_GMACs_per_image=None if operations["unsupported"] else operations["macs"] / 1e9,
        estimated_GFLOPs_per_image=None if operations["unsupported"] else operations["flops"] / 1e9,
        model_seconds_per_image=elapsed / repeats, warmup=warmup, repeats=repeats,
        flop_convention=FLOP_CONVENTION, counted_flops_by_operator=operations["by_operator"],
        uncounted_operators=operations["unsupported"],
    )


def print_table(title, sections):
    rule = "=" * 56
    lines = [rule, title.center(len(rule)), rule]
    for index, rows in enumerate(sections):
        if index:
            lines.append("-" * len(rule))
        lines.extend(f"{label:<27} : {value}" for label, value in rows)
    print("\n".join([*lines, rule]), flush=True)


def print_fixed(report):
    data = report["fixed_size"]
    batch, frames, _, h, w = data["input_tensor_shape"]
    seconds = data["model_seconds_per_image"]
    macs, flops = data.get("estimated_GMACs_per_image"), data["estimated_GFLOPs_per_image"]
    unknown = data.get("uncounted_operators", {})
    unavailable = "unsupported operators" if unknown else "not recorded"
    title = {"DirectEnhancer": "SCRATCH", "VideoEnhancer": "UVE"}.get(report["model"], report["model"])
    print_table(f"{title} BENCHMARK RESULTS", [
        [("Device", report["hardware"]), ("Input Resolution (H x W)", f"{h} x {w}"),
         ("Batch Size", batch), ("Frames per Input Image", frames),
         ("Warm-up Runs", data["warmup"]), ("Timed Runs", data["repeats"])],
        [("Params (M)", f"{data['generator_params_M']:.6f}"),
         ("Dense MACs (G)", unavailable if macs is None else f"{macs:.6f}"),
         ("Estimated FLOPs (G)", unavailable if flops is None else f"{flops:.6f}")],
        [("Average Runtime (s/image)", f"{seconds:.6f}"),
         ("Average Runtime (ms/image)", f"{seconds * 1000:.3f}"), ("FPS (images/s)", f"{1 / seconds:.3f}")],
    ])
    if unknown:
        print("Uncounted operators:", ", ".join(sorted(unknown)), flush=True)


def print_folder(data):
    seconds = data["seconds_per_image"]
    print_table("NATIVE-RESOLUTION FOLDER RESULTS", [
        [("Total Test Images", data["images"]), ("Tile / Halo (px)", f"{data['tile']} / {data['halo']}")],
        [("Total Runtime (s)", f"{data['total_seconds']:.3f}"),
         ("Average Runtime (s/image)", f"{seconds:.6f}"), ("Average Runtime (ms/image)", f"{seconds * 1000:.3f}"),
         ("FPS incl. PNG I/O", f"{1 / seconds:.3f}")],
    ])


def main():
    parser = argparse.ArgumentParser(description="Benchmark single-photo enhancement with a trained generator.")
    parser.add_argument("--checkpoint", type=Path, default=Path(__file__).resolve().parent / "runs/scratch/generator.pt")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--input", type=Path, help="Optional folder for native-resolution end-to-end single-photo timing")
    parser.add_argument("--tile", type=int, default=256)
    parser.add_argument("--halo", type=int, default=64)
    parser.add_argument("--json", type=Path, help="Write the full report including the per-operator breakdown")
    parser.add_argument("--report", type=Path, help="Print a saved benchmark JSON as a table")
    args = parser.parse_args()
    if args.report:
        saved = json.loads(args.report.expanduser().read_text(encoding="utf-8"))
        print_fixed(saved)
        if "folder" in saved:
            print_folder(saved["folder"])
        return
    if min(args.height, args.width, args.repeats) < 1 or min(args.warmup, args.tile, args.halo) < 0:
        parser.error("Use positive dimensions and repeats, and nonnegative tile, halo and warmup")
    if args.input is not None and not args.input.expanduser().exists():
        parser.error(f"Input does not exist: {args.input}")
    name = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(name)
    checkpoint = args.checkpoint.expanduser().resolve(strict=True)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; select --device cpu or use a CUDA-enabled environment")
    model = load_model(checkpoint, device)
    report = dict(checkpoint=str(checkpoint), model=type(model).__name__, device=str(device),
                  hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                  torch_version=str(torch.__version__), cuda_version=torch.version.cuda, dtype="float32",
                  cudnn_allow_tf32=torch.backends.cudnn.allow_tf32, matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32)
    fixed = benchmark_model(model, device, args.height, args.width, args.warmup, args.repeats)
    report["fixed_size"] = fixed
    print_fixed(report)
    if args.input is not None:
        print(f"Timing native-resolution images in {args.input} ...", flush=True)
        photos = time_images(model, args.input, device, args.tile, args.halo, int(args.warmup > 0))
        photos["input"] = str(args.input.expanduser().resolve())
        report["folder"] = photos
        print_folder(photos)
    if args.json:
        path = args.json.expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Report: {path}", flush=True)


if __name__ == "__main__":
    main()
