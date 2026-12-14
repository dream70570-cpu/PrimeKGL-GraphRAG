"""Shared configuration defaults for the experiments.

All paths can be overridden from the command line or with environment variables.
The repository itself never stores the full PrimeKG download.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
def _find_data_dir() -> Path:
    """Prefer the repository-local data dir, then the surrounding project dir."""
    env = os.environ.get("PRIMEKG_DATA_DIR")
    if env:
        return Path(env)
    for candidate in (PROJECT_ROOT / "data", PROJECT_ROOT.parent / "data", PROJECT_ROOT.parent.parent / "data"):
        if (candidate / "nodes.csv").exists() or (candidate / "nodes.csv.zip").exists():
            return candidate
    return PROJECT_ROOT / "data"


DATA_DIR = _find_data_dir()
RESULTS_DIR = Path(os.environ.get("PRIMEKG_RESULTS_DIR", PROJECT_ROOT / "results"))
FIGURES_DIR = Path(os.environ.get("PRIMEKG_FIGURES_DIR", PROJECT_ROOT / "figures"))

SEEDS = (11, 23, 37, 51, 67, 71, 83, 97, 109, 127)

DEFAULT_CONFIG = {
    # benchmark
    "n_classes": 60,
    "samples_per_class": 40,
    "min_phenotypes": 8,
    "max_phenotypes": 80,
    "obs_fraction": 0.60,
    "min_obs": 3,
    "max_obs": 15,
    "noise_rate": 1.0,
    "obs_dropout": 0.10,
    "kg_coverage": 0.60,
    "split": (0.64, 0.16, 0.20),
    # models
    "hidden_dim": 64,
    "gnn_layers": 2,
    "epochs": 60,
    "patience": 12,
    "batch_size": 64,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "top_k": 20,
    "max_tokens": 24,
}
