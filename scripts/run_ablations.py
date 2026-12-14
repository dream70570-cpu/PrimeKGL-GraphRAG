"""Ablation runs for the retrieval agent and the graph-token model."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.benchmark import load_benchmark
from src.graphrag import RAGRetriever
from src.primekg import load_clinical_kg
from src.train_eval import train_gtlm


ABLATIONS = {
    "no_shared": (
        {"direct": 1.0, "shared": 0.0, "disease": 0.3, "gene": 0.3, "drug": 0.2},
        {"direct", "gene", "drug", "disease"},
    ),
    "no_disease": (
        {"direct": 1.0, "shared": 0.6, "disease": 0.0, "gene": 0.3, "drug": 0.2},
        {"direct", "shared", "gene", "drug"},
    ),
    "no_gene_drug": (
        {"direct": 1.0, "shared": 0.6, "disease": 0.3, "gene": 0.0, "drug": 0.0},
        {"direct", "shared", "disease"},
    ),
    "direct_only": (
        {"direct": 1.0, "shared": 0.0, "disease": 0.0, "gene": 0.0, "drug": 0.0},
        {"direct"},
    ),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg", default=str(ROOT / "data" / "clinical_kg.npz"))
    ap.add_argument("--bench", default=str(ROOT / "data" / "phenodx_benchmark.pkl"))
    ap.add_argument("--out", default=str(ROOT / "results" / "ablation"))
    ap.add_argument("--seeds", default="11,23,37,51,67")
    ap.add_argument("--variants", default=",".join(ABLATIONS))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=24)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    kg = load_clinical_kg(args.kg)
    bench = load_benchmark(args.bench)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if args.device == "auto" else args.device))
    seeds = [int(s) for s in args.seeds.split(",")]
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    config = {
        "epochs": args.epochs, "patience": 12, "batch_size": 64,
        "hidden_dim": 64, "gnn_layers": 2, "top_k": args.top_k,
    }
    test_idx = np.where(bench.split == 2)[0]
    np.save(out_dir / "test_indices.npy", test_idx)
    np.save(out_dir / "test_labels.npy", bench.y[test_idx])
    rows = []
    for variant in variants:
        weights, token_types = ABLATIONS[variant]
        retriever = RAGRetriever(kg, top_k=args.top_k, max_tokens=args.max_tokens,
                                 weights=weights, token_types=token_types)
        for seed in seeds:
            pred_path = out_dir / "predictions" / f"{variant}_seed{seed}.npz"
            metric_path = out_dir / "metrics" / f"{variant}_seed{seed}.json"
            if pred_path.exists() and metric_path.exists() and not args.force:
                continue
            result = train_gtlm(retriever, bench, config, seed, device)
            (out_dir / "predictions").mkdir(exist_ok=True)
            (out_dir / "metrics").mkdir(exist_ok=True)
            np.savez_compressed(pred_path, probs=result.probs.astype(np.float32),
                                y=bench.y[test_idx].astype(np.int64), index=test_idx)
            metric_path.write_text(json.dumps({
                "model": variant, "seed": seed, "metrics": result.metrics,
                "params": result.params, "seconds": result.seconds, "history": result.history,
            }, ensure_ascii=False, indent=2), encoding="utf-8")
            rows.append({"model": variant, "seed": seed, **result.metrics,
                         "params": result.params, "seconds": result.seconds})
            print(f"{variant} seed {seed}: " + " ".join(f"{k}={v:.4f}" for k, v in result.metrics.items()), flush=True)
    if rows:
        pd.DataFrame(rows).to_csv(out_dir / "summary.csv", index=False)


if __name__ == "__main__":
    main()
