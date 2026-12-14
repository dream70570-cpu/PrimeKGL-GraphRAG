"""Noise and knowledge-graph-coverage robustness experiments."""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.benchmark import build_benchmark
from src.graphrag import RAGRetriever
from src.primekg import build_clinical_kg, load_primekg, save_clinical_kg, build_clinical_kg
from src.train_eval import train_graph_encoder, train_gtlm, train_mlp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--selection", default=str(ROOT / "data" / "disease_selection.csv"))
    ap.add_argument("--out", default=str(ROOT / "results" / "robustness"))
    ap.add_argument("--seeds", default="11,23,37")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    for name in ("nodes.csv", "edges.csv"):
        if not (data_dir / name).exists():
            with zipfile.ZipFile(data_dir / (name + ".zip")) as zf:
                zf.extractall(data_dir)
    nodes, edges = load_primekg(data_dir / "nodes.csv", data_dir / "edges.csv")
    selection = pd.read_csv(args.selection)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if args.device == "auto" else args.device))
    seeds = [int(s) for s in args.seeds.split(",")]
    config = {"epochs": 50, "patience": 10, "batch_size": 64, "hidden_dim": 64,
              "gnn_layers": 2, "top_k": 20}
    conditions = [
        {"name": "coverage_1.0", "kg_coverage": 1.0, "noise_rate": 1.0},
        {"name": "coverage_0.6", "kg_coverage": 0.6, "noise_rate": 1.0},
        {"name": "coverage_0.3", "kg_coverage": 0.3, "noise_rate": 1.0},
        {"name": "noise_0", "kg_coverage": 0.6, "noise_rate": 0.0},
        {"name": "noise_2", "kg_coverage": 0.6, "noise_rate": 2.0},
    ]
    rows = []
    for cond in conditions:
        print("condition", cond, flush=True)
        kg = build_clinical_kg(nodes, edges, selection, kg_coverage=cond["kg_coverage"], seed=42)
        bench = build_benchmark(
            kg, samples_per_class=10, obs_fraction=0.2, min_obs=2, max_obs=3,
            noise_rate=cond["noise_rate"], obs_dropout=0.15, seed=42,
        )
        retriever = RAGRetriever(kg, top_k=20, max_tokens=24)
        for seed in seeds:
            for model in ("mlp", "rgcn", "gtlm"):
                if model == "mlp":
                    result = train_mlp(bench, config, seed, device)
                elif model == "rgcn":
                    result = train_graph_encoder(kg, bench, config, seed, device, kind="rgcn")
                else:
                    result = train_gtlm(retriever, bench, config, seed, device)
                rows.append({"condition": cond["name"], "kg_coverage": cond["kg_coverage"],
                             "noise_rate": cond["noise_rate"], "model": model, "seed": seed,
                             **result.metrics})
                print(f"  {cond['name']} {model} seed {seed}: {result.metrics['accuracy']:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(out_dir / "summary.csv", index=False)


if __name__ == "__main__":
    main()
