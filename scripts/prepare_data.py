"""Prepare the PrimeKG clinical subgraph and the PrimeKG-PhenoDx benchmark."""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.benchmark import build_benchmark, save_benchmark
from src.primekg import (
    build_clinical_kg,
    load_primekg,
    phenotype_counts,
    save_clinical_kg,
    select_disease_classes,
)


def ensure_csv(zip_path: Path, csv_name: str) -> Path:
    target = zip_path.parent / csv_name
    if target.exists():
        return target
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(zip_path.parent)
    if not target.exists():
        raise FileNotFoundError(f"{csv_name} not found after extracting {zip_path}")
    return target


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--out-dir", default=str(ROOT / "data"))
    ap.add_argument("--n-classes", type=int, default=60)
    ap.add_argument("--min-phenotypes", type=int, default=8)
    ap.add_argument("--max-phenotypes", type=int, default=80)
    ap.add_argument("--samples-per-class", type=int, default=40)
    ap.add_argument("--obs-fraction", type=float, default=0.60)
    ap.add_argument("--min-obs", type=int, default=3)
    ap.add_argument("--max-obs", type=int, default=15)
    ap.add_argument("--noise-rate", type=float, default=1.0)
    ap.add_argument("--obs-dropout", type=float, default=0.10)
    ap.add_argument("--kg-coverage", type=float, default=0.60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pattern", default="")
    ap.add_argument("--exclude-pattern", default="")
    ap.add_argument("--inspect-only", action="store_true")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    nodes_csv = ensure_csv(data_dir / "nodes.csv.zip", "nodes.csv")
    edges_csv = ensure_csv(data_dir / "edges.csv.zip", "edges.csv")
    print(f"loading {nodes_csv} and {edges_csv}", flush=True)
    nodes, edges = load_primekg(nodes_csv, edges_csv)
    print(f"PrimeKG: {len(nodes)} nodes, {len(edges)} edges", flush=True)
    print(edges["relation"].value_counts().head(20).to_string(), flush=True)

    counts = phenotype_counts(nodes, edges)
    selection = select_disease_classes(
        nodes, edges, n_classes=args.n_classes,
        min_phenotypes=args.min_phenotypes, max_phenotypes=args.max_phenotypes,
        pattern=args.pattern or None, exclude_pattern=args.exclude_pattern or None,
    )
    selection.to_csv(out_dir / "disease_selection.csv", index=False)
    print(selection.head(20).to_string(index=False), flush=True)
    if args.inspect_only:
        return

    kg = build_clinical_kg(nodes, edges, selection, kg_coverage=args.kg_coverage, seed=args.seed)
    save_clinical_kg(kg, out_dir / "clinical_kg.npz")
    bench = build_benchmark(
        kg,
        samples_per_class=args.samples_per_class,
        obs_fraction=args.obs_fraction,
        min_obs=args.min_obs,
        max_obs=args.max_obs,
        noise_rate=args.noise_rate,
        obs_dropout=args.obs_dropout,
        seed=args.seed,
    )
    save_benchmark(bench, out_dir / "phenodx_benchmark.pkl")
    summary = {
        "primekg_nodes": int(len(nodes)),
        "primekg_edges": int(len(edges)),
        "primekg_relation_counts": edges["relation"].value_counts().to_dict(),
        "selected_diseases": int(len(selection)),
        "clinical_kg_nodes": int(len(kg.node_index)),
        "clinical_kg_edges": int(kg.edge_index.shape[1] // 2),
        "clinical_kg_relations": kg.relation_names,
        "disease_phenotype_edges_full": int(kg.full_disease_phenotype.shape[1]),
        "disease_phenotype_edges_kg": int(kg.kg_disease_phenotype.shape[1]),
        "kg_coverage": float(kg.kg_coverage),
        "benchmark": bench.metadata,
    }
    (out_dir / "preparation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("primekg_nodes", "primekg_edges", "clinical_kg_nodes",
                                               "clinical_kg_edges", "disease_phenotype_edges_kg")}, indent=2), flush=True)
    print(bench.metadata, flush=True)


if __name__ == "__main__":
    main()
