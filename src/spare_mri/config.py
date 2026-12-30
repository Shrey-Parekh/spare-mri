"""Load and check config.yaml."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: Path = ROOT / "config.yaml") -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))

    # Joining with an absolute path keeps the absolute path, so other drives work.
    cfg["paths"] = {name: ROOT / p for name, p in cfg["paths"].items()}

    # The contrast-free step must never receive a contrast image.
    shared = set(cfg["inputs"]["contrast_free"]) & set(cfg["inputs"]["contrast"])
    if shared:
        raise ValueError(f"Listed as both contrast-free and contrast: {sorted(shared)}")

    limit = cfg["false_alert_limit"]
    if limit is not None and not 0 < limit < 1:
        raise ValueError(f"false_alert_limit must be between 0 and 1, got {limit}")
    return cfg
