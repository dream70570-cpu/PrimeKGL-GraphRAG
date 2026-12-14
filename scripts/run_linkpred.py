"""DistMult link-prediction analysis on the clinical KG (supporting analysis)."""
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

from src.models import DistMult, seed_everything
from src.primekg import load_clinical_kg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg", default=str(ROOT / "data" / "clinical_kg.npz"))
    ap.add_argument("--out", default=str(ROOT / "results" / "linkpred"))
    ap.add_argument("--seeds", default="11,23,37")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    kg = load_clinical_kg(args.kg)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if args.device == "auto" else args.device))
    # unique directed triples
    trip = np.stack([kg.edge_index[0], kg.edge_type, kg.edge_index[1]], axis=1)
    trip = np.unique(trip, axis=0)
    N = len(kg.node_index)
    rows = []
    for seed in [int(s) for s in args.seeds.split(",")]:
        seed_everything(seed)
        rng = np.random.default_rng(seed)
        train_parts, val_parts, test_parts = [], [], []
        for r in range(len(kg.relation_names)):
            sub = trip[trip[:, 1] == r]
            rng.shuffle(sub)
            n = len(sub)
            n_train = int(0.8 * n)
            n_val = int(0.1 * n)
            train_parts.append(sub[:n_train]); val_parts.append(sub[n_train:n_train + n_val])
            test_parts.append(sub[n_train + n_val:])
        train = np.concatenate(train_parts); val = np.concatenate(val_parts); test = np.concatenate(test_parts)
        all_known = {int(r): set() for r in range(len(kg.relation_names))}
        for h, r, t in np.concatenate([train, val, test]):
            all_known[int(r)].add((int(h), int(t)))
        dm = DistMult(N, len(kg.relation_names), dim=128).to(device)
        opt = torch.optim.AdamW(dm.parameters(), lr=1e-2, weight_decay=1e-5)
        bce = torch.nn.BCEWithLogitsLoss()
        for epoch in range(args.epochs):
            perm = rng.permutation(len(train))
            for start in range(0, len(perm), 512):
                b = perm[start:start + 512]
                h = torch.as_tensor(train[b, 0], device=device)
                r = torch.as_tensor(train[b, 1], device=device)
                t = torch.as_tensor(train[b, 2], device=device)
                pos = dm.score(h, r, t)
                neg_t = torch.randint(0, N, (len(b), 5), device=device)
                neg = dm.score(h.unsqueeze(1).expand(-1, 5), r.unsqueeze(1).expand(-1, 5), neg_t)
                loss = bce(pos, torch.ones_like(pos)) + bce(neg, torch.zeros_like(neg))
                opt.zero_grad(); loss.backward(); opt.step()
        dm.eval()
        E = dm.ent.weight.detach()
        R = dm.rel.weight.detach()
        with torch.no_grad():
            th = torch.as_tensor(test[:, 0], device=device)
            tr = torch.as_tensor(test[:, 1], device=device)
            tt = torch.as_tensor(test[:, 2], device=device)
            scores = (E[th] * R[tr]) @ E.T
            mask = torch.zeros_like(scores, dtype=torch.bool)
            for i, (h, r, t) in enumerate(test):
                for (h2, t2) in all_known[int(r)]:
                    if h2 == int(h):
                        mask[i, t2] = True
                mask[i, int(t)] = False
            scores = scores.masked_fill(mask, -1e9)
            ranks = (scores > scores.gather(1, tt.unsqueeze(1))).sum(dim=1) + 1
            ranks = ranks.float().cpu().numpy()
        rows.append({
            "seed": seed, "n_test": len(test),
            "mrr": float(np.mean(1.0 / ranks)),
            "hits1": float(np.mean(ranks <= 1)),
            "hits10": float(np.mean(ranks <= 10)),
        })
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(out / "distmult_summary.csv", index=False)


if __name__ == "__main__":
    main()
