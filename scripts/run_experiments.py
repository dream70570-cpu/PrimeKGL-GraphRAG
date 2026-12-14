"""Run the main model comparison on a prepared benchmark."""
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
from src.train_eval import compute_metrics, train_gtlm, train_graph_encoder, train_mlp, train_primekgl
from src.config import SEEDS


def rag_retrieval_probs(bench, retriever: RAGRetriever, temperature: float = 8.0) -> np.ndarray:
    rows = []
    for i in np.where(bench.split == 2)[0]:
        vec = retriever.patient_vectors(bench.obs[i])
        logits = vec["combined"] * temperature
        logits = logits - logits.max()
        p = np.exp(logits)
        p = p / p.sum()
        rows.append(p)
    return np.stack(rows).astype(np.float32)


def run_xgboost(bench, seed: int) -> tuple[np.ndarray, dict, int, float]:
    from xgboost import XGBClassifier
    t0 = time.time()
    tr = np.where(bench.split == 0)[0]
    te = np.where(bench.split == 2)[0]
    clf = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.3,
        min_child_weight=0.1,
        subsample=1.0,
        colsample_bytree=1.0,
        reg_lambda=0.0,
        objective="multi:softprob",
        eval_metric="mlogloss",
        tree_method="exact",
        random_state=seed,
        n_jobs=8,
        verbosity=0,
    )
    clf.fit(bench.X[tr], bench.y[tr])
    probs = clf.predict_proba(bench.X[te])
    # Normalise columns if a class was not sampled (should not happen here).
    if probs.shape[1] != len(bench.disease_names):
        out = np.zeros((len(te), len(bench.disease_names)), dtype=np.float32)
        out[:, clf.classes_] = probs
        probs = out
    metrics = compute_metrics(bench.y[te], probs)
    # A rough parameter proxy: number of trees x number of leaves.
    n_leaves = 2 ** 6
    params = int(clf.n_estimators * n_leaves)
    return probs.astype(np.float32), metrics, params, time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg", default=str(ROOT / "data" / "clinical_kg.npz"))
    ap.add_argument("--bench", default=str(ROOT / "data" / "phenodx_benchmark.pkl"))
    ap.add_argument("--out", default=str(ROOT / "results" / "main"))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--models", default="mlp,xgboost,primekgl,sage,rgcn,rag,gtlm")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=64)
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
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    print(f"device={device} seeds={seeds} models={models}", flush=True)

    test_idx = np.where(bench.split == 2)[0]
    np.save(out_dir / "test_indices.npy", test_idx)
    np.save(out_dir / "test_labels.npy", bench.y[test_idx])
    config = {
        "epochs": args.epochs,
        "patience": args.patience,
        "batch_size": 64,
        "hidden_dim": args.hidden,
        "gnn_layers": 2,
        "top_k": args.top_k,
    }

    retriever = RAGRetriever(kg, top_k=args.top_k, max_tokens=args.max_tokens)
    rows = []
    for seed in seeds:
        for model in models:
            pred_path = out_dir / "predictions" / f"{model}_seed{seed}.npz"
            metric_path = out_dir / "metrics" / f"{model}_seed{seed}.json"
            if pred_path.exists() and metric_path.exists() and not args.force:
                print(f"skip {model} seed {seed}", flush=True)
                continue
            t0 = time.time()
            if model == "mlp":
                result = train_mlp(bench, config, seed, device)
                probs, metrics, params, seconds, history = result.probs, result.metrics, result.params, result.seconds, result.history
            elif model == "xgboost":
                probs, metrics, params, seconds = run_xgboost(bench, seed)
                history = []
            elif model in ("sage", "rgcn"):
                result = train_graph_encoder(kg, bench, config, seed, device, kind=model)
                probs, metrics, params, seconds, history = result.probs, result.metrics, result.params, result.seconds, result.history
            elif model == "primekgl":
                result = train_primekgl(kg, bench, config, seed, device)
                probs, metrics, params, seconds, history = result.probs, result.metrics, result.params, result.seconds, result.history
            elif model == "rag":
                probs = rag_retrieval_probs(bench, retriever)
                metrics = compute_metrics(bench.y[test_idx], probs)
                params, seconds, history = 0, time.time() - t0, []
            elif model == "gtlm":
                result = train_gtlm(retriever, bench, config, seed, device)
                probs, metrics, params, seconds, history = result.probs, result.metrics, result.params, result.seconds, result.history
            else:
                raise ValueError(model)
            (out_dir / "predictions").mkdir(exist_ok=True)
            (out_dir / "metrics").mkdir(exist_ok=True)
            np.savez_compressed(pred_path, probs=probs.astype(np.float32),
                                y=bench.y[test_idx].astype(np.int64), index=test_idx)
            metric_path.write_text(json.dumps({
                "model": model, "seed": seed, "metrics": metrics,
                "params": int(params), "seconds": float(seconds), "history": history,
            }, ensure_ascii=False, indent=2), encoding="utf-8")
            row = {"model": model, "seed": seed, "params": int(params), "seconds": float(seconds),
                   **metrics}
            rows.append(row)
            print(f"{model:8s} seed {seed}: " +
                  " ".join(f"{k}={v:.4f}" for k, v in metrics.items() if isinstance(v, float)) +
                  f" params={params} time={seconds:.1f}s", flush=True)
    if rows:
        df = pd.DataFrame(rows)
        summary_path = out_dir / "summary.csv"
        if summary_path.exists():
            old = pd.read_csv(summary_path)
            df = pd.concat([old, df], ignore_index=True).drop_duplicates(subset=["model", "seed"], keep="last")
        df.sort_values(["model", "seed"]).to_csv(summary_path, index=False)
        print(f"saved {summary_path}", flush=True)


if __name__ == "__main__":
    main()
