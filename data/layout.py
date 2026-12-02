import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / "config" / "data.json").read_text(encoding="utf-8"))


def source_mode(value):
    for mode, legacy in SPEC["legacy_sources"].items():
        if value in (mode, legacy):
            return mode
    raise ValueError(f"Unknown training source: {value}")


def configured_path(root, role, override=None):
    root = Path(root).expanduser()
    if override is not None:
        return root / Path(override).expanduser()
    default = root / SPEC["layout"][role]
    legacy = SPEC["legacy_layout"].get(role)
    if not default.exists() and legacy and (root / legacy).is_dir():
        return root / legacy
    return default


def sequence_root(root, sequence_dir=None):
    return configured_path(root, "sequence", sequence_dir)


def still_dirs(root, input_dir=None, reference_dir=None):
    return configured_path(root, "input", input_dir), configured_path(root, "reference", reference_dir)
