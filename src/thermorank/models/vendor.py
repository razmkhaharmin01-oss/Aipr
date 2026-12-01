"""Access to the vendored official ThermoMPNN code (Kuhlman-Lab/ThermoMPNN).

The vendor checkout is NOT part of this repository (see .gitignore); it is
downloaded by ``scripts/download_data.py`` from the official GitHub repo
via the jsDelivr CDN (byte-identical files). License: MIT (LICENSE file in
the vendor directory).
"""
from __future__ import annotations

import sys
from pathlib import Path

# Aipr/src/thermorank/models/vendor.py -> repo root is parents[3]
REPO_ROOT = Path(__file__).resolve().parents[3]
VENDOR_DEFAULT = REPO_ROOT / "vendor" / "ThermoMPNN"


def ensure_vendor(vendor_dir: str | Path | None = None) -> Path:
    """Make the vendored ThermoMPNN package importable; return its path."""
    vendor = Path(vendor_dir) if vendor_dir else VENDOR_DEFAULT
    if not (vendor / "protein_mpnn_utils.py").is_file():
        raise FileNotFoundError(
            f"vendored ThermoMPNN code not found at {vendor}. "
            "Run scripts/download_data.py first."
        )
    if str(vendor) not in sys.path:
        sys.path.insert(0, str(vendor))
    return vendor


def build_official_config(vendor: Path) -> "object":
    """Reproduce the EXACT model config used by the official custom_inference.py."""
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(vendor / "local.yaml")
    config = {
        "training": {
            "num_workers": 8,
            "learn_rate": 0.001,
            "epochs": 100,
            "lr_schedule": True,
        },
        "model": {
            "hidden_dims": [64, 32],
            "subtract_mut": True,
            "num_final_layers": 2,
            "freeze_weights": True,
            "load_pretrained": True,
            "lightattn": True,
            "lr_schedule": True,
        },
    }
    cfg = OmegaConf.merge(cfg, OmegaConf.create(config))
    cfg.platform.thermompnn_dir = str(vendor)
    return cfg
