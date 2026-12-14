"""PrimeKG-PhenoDx: a reproducible KG-grounded diagnostic proxy benchmark."""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

from .primekg import ClinicalKG


@dataclass
class Benchmark:
    X: np.ndarray                 # [N, P] binary phenotype indicators
    y: np.ndarray                 # [N] class index
    obs: list[np.ndarray]         # observed local phenotype indices per sample
    split: np.ndarray             # [N] 0 train, 1 val, 2 test
    phenotype_names: list[str]
    disease_names: list[str]
    metadata: dict


def _stratified_split(y: np.ndarray, split: tuple[float, float, float], rng: np.random.Generator) -> np.ndarray:
    n = len(y)
    out = np.full(n, 2, dtype=np.int64)
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_train = max(1, int(round(split[0] * len(idx))))
        n_val = max(1, int(round(split[1] * len(idx))))
        if n_train + n_val >= len(idx):
            n_train = max(1, len(idx) - 2)
            n_val = 1
        out[idx[:n_train]] = 0
        out[idx[n_train:n_train + n_val]] = 1
        out[idx[n_train + n_val:]] = 2
    return out


def build_benchmark(
    kg: ClinicalKG,
    samples_per_class: int = 40,
    obs_fraction: float = 0.60,
    min_obs: int = 3,
    max_obs: int = 15,
    noise_rate: float = 1.0,
    obs_dropout: float = 0.10,
    split: tuple[float, float, float] = (0.64, 0.16, 0.20),
    seed: int = 42,
) -> Benchmark:
    """Sample simulated patients from the *complete* disease-phenotype profiles.

    The model-facing knowledge graph is ``kg.kg_disease_phenotype`` (a masked
    view), whereas observations are sampled from ``kg.full_disease_phenotype``.
    This mimics a real setting in which the KG is incomplete relative to the
    patient's full clinical picture.
    """
    rng = np.random.default_rng(seed)
    C = len(kg.disease_ids)
    phenotype_compact = kg.phenotype_ids
    p_local = {int(cid): i for i, cid in enumerate(phenotype_compact)}
    P = len(phenotype_compact)

    full_dp = kg.full_disease_phenotype
    disease_to_pheno: dict[int, list[int]] = {c: [] for c in range(C)}
    for d_compact, p_compact in zip(full_dp[0], full_dp[1]):
        # compact disease ids are the first nodes of the graph; map to class index
        # by their position in kg.disease_ids
        d_local = int(np.where(kg.disease_ids == d_compact)[0][0])
        disease_to_pheno[d_local].append(p_local[int(p_compact)])
    for c in disease_to_pheno:
        disease_to_pheno[c] = sorted(set(disease_to_pheno[c]))

    all_pheno = np.arange(P, dtype=np.int64)
    X_rows: list[np.ndarray] = []
    y_rows: list[int] = []
    obs_rows: list[np.ndarray] = []
    for c in range(C):
        true_p = np.asarray(disease_to_pheno[c], dtype=np.int64)
        if len(true_p) == 0:
            raise ValueError(f"disease class {c} has no phenotypes")
        for _ in range(samples_per_class):
            k = int(round(obs_fraction * len(true_p)))
            k = max(min_obs, min(max_obs, k, len(true_p)))
            obs = rng.choice(true_p, size=k, replace=False)
            if obs_dropout > 0:
                keep = rng.random(len(obs)) >= obs_dropout
                if keep.sum() == 0:
                    keep[0] = True
                obs = obs[keep]
            n_noise = int(rng.poisson(noise_rate))
            if n_noise:
                noise_pool = np.setdiff1d(all_pheno, true_p, assume_unique=False)
                if len(noise_pool):
                    obs = np.concatenate([obs, rng.choice(noise_pool, size=min(n_noise, len(noise_pool)), replace=False)])
            obs = np.unique(obs)
            row = np.zeros(P, dtype=np.float32)
            row[obs] = 1.0
            X_rows.append(row)
            y_rows.append(c)
            obs_rows.append(obs.astype(np.int64))

    X = np.stack(X_rows)
    y = np.asarray(y_rows, dtype=np.int64)
    split_arr = _stratified_split(y, split, rng)
    metadata = {
        "n_samples": int(len(y)),
        "n_classes": int(C),
        "n_phenotypes": int(P),
        "samples_per_class": int(samples_per_class),
        "obs_fraction": float(obs_fraction),
        "noise_rate": float(noise_rate),
        "obs_dropout": float(obs_dropout),
        "kg_coverage": float(kg.kg_coverage),
        "split_sizes": {name: int((split_arr == i).sum()) for i, name in enumerate(("train", "val", "test"))},
        "seed": int(seed),
        "disease_names": list(kg.disease_names),
        "phenotype_names": list(kg.phenotype_names),
    }
    return Benchmark(X=X, y=y, obs=obs_rows, split=split_arr,
                     phenotype_names=list(kg.phenotype_names),
                     disease_names=list(kg.disease_names),
                     metadata=metadata)


def save_benchmark(bench: Benchmark, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(bench, f, protocol=pickle.HIGHEST_PROTOCOL)
    meta_path = path.with_suffix(".json")
    meta_path.write_text(json.dumps(bench.metadata, ensure_ascii=False, indent=2), encoding="utf-8")


def load_benchmark(path: str | Path) -> Benchmark:
    with Path(path).open("rb") as f:
        return pickle.load(f)
