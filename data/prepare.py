import argparse
import hashlib
import io
import json
import shutil
import struct
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from data.datasets import inspect_splits
from data.layout import ROOT, SPEC, configured_path
from data.sequence import IMAGE_EXTENSIONS


SPLIT = SPEC["splits"]
FIELDS = SPEC["fields"]
DOMAINS = SPEC["domains"]


def image_pool(directory, expected=None):
    directory = directory.resolve(strict=True)
    files = sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if len({p.name.casefold() for p in files}) != len(files):
        raise ValueError(f"Repeated image basename under {directory}")
    if expected is not None and len(files) != expected:
        raise ValueError(f"Expected {expected} images under {directory}; found {len(files)}")
    return {p.name: p for p in files}


def fingerprint(path):
    encoded = path.read_bytes()
    with Image.open(io.BytesIO(encoded)) as image:
        rgb = image.convert("RGB")
        pixels = hashlib.sha256(struct.pack(">II", *rgb.size))
        pixels.update(rgb.tobytes())
        return dict(sha256=hashlib.sha256(encoded).hexdigest(), rgb_sha256=pixels.hexdigest(),
                    width=rgb.width, height=rgb.height)


def inspect_images(images):
    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(zip(images, pool.map(fingerprint, images.values())))


def save_image(staging, path, folder, record):
    dest = staging / folder / path.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, dest)
    if hashlib.sha256(dest.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError(f"Image changed during preparation: {path}")
    return dict(path=(Path("enhancement_manifests") / folder / path.name).as_posix(), **record)


def select_auxiliary(args):
    pool = image_pool(args.aux_dir)
    count, total = SPLIT["aux_train"], SPLIT["aux_total"]
    substitute = f"first {count} of {total}, Unicode filename order; substitute selection"
    if args.aux_list:
        names = [line.strip() for line in args.aux_list.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        selection = "provided list"
        packaged = ROOT / "splits" / SPLIT["aux_list"]
        if packaged.is_file() and sorted(names) == sorted(packaged.read_text(encoding="utf-8-sig").splitlines()):
            selection = substitute
    elif len(pool) == count:
        names = sorted(pool)
        selection = "all supplied images"
    elif args.select_aux and len(pool) == total:
        names = sorted(pool)[:count]
        selection = substitute
    else:
        raise ValueError(f"Found {len(pool)} auxiliary images. Provide {count} training basenames with --aux-list, "
                         f"or use --select-aux-first with the complete {total}-image directory.")
    if len(names) != count or len(set(names)) != count or not set(names) <= pool.keys():
        raise ValueError(f"Auxiliary selection requires {count} distinct existing image basenames")
    return {n: pool[n] for n in sorted(names)}, selection


def select_heldout(args, raw, ref):
    count = SPLIT["test_count"]
    if args.test_raw is not None or args.test_ref is not None:
        if args.test_raw is None or args.test_ref is None or args.test_list:
            raise ValueError("Supply both --test-raw and --test-ref, or only --test-list")
        return image_pool(args.test_raw, count), image_pool(args.test_ref, count)
    path = args.test_list or ROOT / "splits" / SPLIT["test_list"]
    names = [s.strip() for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    if len(names) != count or len(set(names)) != count or not set(names) <= raw.keys() & ref.keys():
        raise ValueError(f"Expected {count} distinct basenames of available raw/reference pairs in {path}")
    return {n: raw[n] for n in names}, {n: ref[n] for n in names}


def build(args, staging):
    split_info = inspect_splits(args.data_root, args.sequence_dir)
    raw, ref = image_pool(args.input_dir, SPLIT["pairs"]), image_pool(args.reference_dir, SPLIT["pairs"])
    test_raw, test_ref = select_heldout(args, raw, ref)
    if raw.keys() != ref.keys() or test_raw.keys() != test_ref.keys() or not test_raw.keys() <= raw.keys():
        raise ValueError("Expected matching raw/reference basenames and a held-out subset of the source pairs")
    auxiliary, selection = select_auxiliary(args)
    raw_stats, ref_stats = inspect_images(raw), inspect_images(ref)
    heldout, forbidden = [], {}
    for name in sorted(test_raw):
        pair = {"name": name}
        for role, subset, full in (("raw", test_raw, raw_stats), ("reference", test_ref, ref_stats)):
            actual = fingerprint(subset[name])
            if actual["rgb_sha256"] != full[name]["rgb_sha256"]:
                raise ValueError(f"Held-out {role} differs from the corresponding source pixels: {name}")
            pair[role] = save_image(staging, subset[name], "heldout/" + role, actual)
            forbidden.setdefault(actual["rgb_sha256"], []).append({"name": name, "role": role})
        if (pair["raw"]["width"], pair["raw"]["height"]) != (pair["reference"]["width"], pair["reference"]["height"]):
            raise ValueError(f"Held-out pair dimensions differ: {name}")
        heldout.append(pair)
    refs, excluded = [], []
    for name in sorted(ref.keys() - test_raw.keys()):
        matches = {}
        for role, stats in (("raw", raw_stats), ("reference", ref_stats)):
            collisions = forbidden.get(stats[name]["rgb_sha256"])
            if collisions:
                matches[role] = collisions
        if matches:
            excluded.append(dict(name=name, matches=matches))
        else:
            domain = DOMAINS["primary"]
            refs.append(dict(domain=domain, **save_image(staging, ref[name], f"references/{domain}", ref_stats[name])))
    for name, record in inspect_images(auxiliary).items():
        if record["rgb_sha256"] in forbidden:
            raise ValueError(f"Auxiliary image duplicates held-out pixels: {name}. Revise --aux-list")
        domain = DOMAINS["aux"]
        refs.append(dict(domain=domain, **save_image(staging, auxiliary[name], f"references/{domain}", record)))
    info = {"version": 1, FIELDS["sequence"]: split_info, FIELDS["aux_selection"]: selection,
            FIELDS["excluded"]: excluded, "references": refs, "heldout": heldout}
    (staging / "protocol.json").write_bytes((json.dumps(info, ensure_ascii=False, indent=2) + "\n").encode())
    for domain in (DOMAINS["primary"], DOMAINS["aux"]):
        names = [Path(r["path"]).name for r in refs if r["domain"] == domain]
        (staging / f"{domain}_train.txt").write_bytes(("\n".join(names) + "\n").encode())
    (staging / SPLIT["test_list"]).write_bytes(("\n".join(p["name"] for p in heldout) + "\n").encode())
    return info


def main():
    parser = argparse.ArgumentParser(description="Prepare clean-domain references and held-out pair manifests from local images.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--sequence-dir", type=Path, help="Video directory relative to data root, or absolute")
    aliases = SPEC["legacy_prepare_options"]
    for role in ("input", "reference", "aux"):
        group = parser.add_mutually_exclusive_group()
        group.add_argument(f"--{role}-dir", type=Path, help="Image directory relative to data root, or absolute")
        group.add_argument(aliases[role], dest=f"{role}_dir",
                           type=lambda value: Path(value).expanduser().resolve(), help=argparse.SUPPRESS)
    parser.add_argument("--test-list", type=Path, help="Pair basename list (defaults to the distributed split)")
    parser.add_argument("--test-raw", type=Path, help="Optional held-out source directory; requires --test-ref")
    parser.add_argument("--test-ref", type=Path, help="Optional held-out reference directory; requires --test-raw")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--aux-list", type=Path, help="UTF-8 text file with one auxiliary training basename per line")
    options.add_argument(aliases["aux_list"], dest="aux_list", type=Path, help=argparse.SUPPRESS)
    options.add_argument("--select-aux-first", dest="select_aux", action="store_true",
                         help="Use the configured number of auxiliary images in Unicode filename order")
    options.add_argument(aliases["select_aux"], dest="select_aux", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.data_root.resolve(strict=True)
    for role in ("input", "reference", "aux"):
        field = f"{role}_dir"
        setattr(args, field, configured_path(root, role, getattr(args, field)))
    out = root / "enhancement_manifests"
    if out.exists():
        parser.error(f"{out} already exists; use the existing preparation or a separate data root")
    with tempfile.TemporaryDirectory(dir=root, prefix=".prepare-uve-") as temp:
        staging = Path(temp) / "enhancement_manifests"
        staging.mkdir()
        info = build(args, staging)
        staging.rename(out)
    print(f"Saved {out}")
    for domain in (DOMAINS["primary"], DOMAINS["aux"]):
        count = sum(row["domain"] == domain for row in info["references"])
        print(f"{domain} training references: {count}")
    print(f"Held-out pairs: {len(info['heldout'])}")
    print(f"Auxiliary selection: {info[FIELDS['aux_selection']]}")
    print(f"Cross-subset duplicate exclusions: {json.dumps(info[FIELDS['excluded']], ensure_ascii=False)}")


if __name__ == "__main__":
    main()
