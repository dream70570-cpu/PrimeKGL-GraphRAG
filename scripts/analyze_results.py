"""Aggregate main results, paired tests, and patient-level checks."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.train_eval import compute_metrics

METRICS = ["accuracy", "macro_f1", "macro_precision", "macro_recall", "macro_auc", "top3_accuracy"]
MODEL_ORDER = ["mlp", "xgboost", "primekgl", "sage", "rgcn", "rag", "gtlm"]
MODEL_LABELS = {
    "mlp": "MLP",
    "xgboost": "XGBoost",
    "primekgl": "PrimeKGL-style",
    "sage": "GraphSAGE",
    "rgcn": "R-GCN",
    "rag": "GraphRAG (retrieval)",
    "gtlm": "GraphRAG+GTLM (ours)",
}


def bootstrap_ci(values: np.ndarray, n: int = 10000, seed: int = 2026) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = np.asarray(values, dtype=float)
    idx = rng.integers(0, len(vals), size=(n, len(vals)))
    means = vals[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def holm(pvals: list[float]) -> list[float]:
    order = np.argsort(pvals)
    m = len(pvals)
    out = [0.0] * m
    prev = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * pvals[i])
        prev = max(prev, val)
        out[i] = prev
    return out


def load_all(results_dir: Path) -> pd.DataFrame:
    rows = []
    for p in sorted((results_dir / "metrics").glob("*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        rows.append({
            "model": data["model"], "seed": data["seed"],
            **{m: data["metrics"].get(m, np.nan) for m in METRICS},
            "params": data.get("params", 0), "seconds": data.get("seconds", 0.0),
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results" / "main"))
    ap.add_argument("--out", default=str(ROOT / "results" / "analysis"))
    ap.add_argument("--proposed", default="gtlm")
    args = ap.parse_args()
    results_dir, out_dir = Path(args.results), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_all(results_dir)
    if df.empty:
        raise SystemExit("no metrics found")
    present = [m for m in MODEL_ORDER if m in set(df["model"])]

    # summary mean / sd / 95% CI
    summary_rows = []
    for model in present:
        sub = df[df["model"] == model].sort_values("seed")
        for metric in METRICS:
            vals = sub[metric].to_numpy(float)
            lo, hi = bootstrap_ci(vals)
            summary_rows.append({
                "model": model, "model_label": MODEL_LABELS.get(model, model),
                "metric": metric, "n": len(vals), "mean": float(vals.mean()),
                "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                "ci_low": lo, "ci_high": hi,
            })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_dir / "summary_mean_sd.csv", index=False)

    # paired patient-level and seed-level tests
    test_idx = np.load(results_dir / "test_indices.npy")
    test_labels = np.load(results_dir / "test_labels.npy")
    preds = {}
    for model in present:
        for p in (results_dir / "predictions").glob(f"{model}_seed*.npz"):
            seed = int(p.stem.split("seed")[1])
            data = np.load(p)
            preds[(model, seed)] = data["probs"]

    # model ensemble across seeds, used only for a secondary patient-level check
    ensemble = {m: np.mean([v for (k, _), v in preds.items() if k == m], axis=0) for m in present}
    mcnemar_rows = []
    for baseline in present:
        if baseline == args.proposed:
            continue
        c_prop = ensemble[args.proposed].argmax(1) == test_labels
        c_base = ensemble[baseline].argmax(1) == test_labels
        b = int(np.sum(c_prop & ~c_base))
        c = int(np.sum(~c_prop & c_base))
        p = float(binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue) if b + c > 0 else 1.0
        mcnemar_rows.append({
            "proposed": args.proposed, "baseline": baseline,
            "prop_only_correct": b, "baseline_only_correct": c,
            "delta_accuracy": float(c_prop.mean() - c_base.mean()),
            "p_value": p,
        })
    pd.DataFrame(mcnemar_rows).to_csv(out_dir / "patient_mcnemar_ensemble.csv", index=False)

    # seed-level paired tests
    paired_rows = []
    for baseline in present:
        if baseline == args.proposed:
            continue
        for metric in METRICS:
            prop = df[df.model == args.proposed].sort_values("seed")[metric].to_numpy(float)
            base = df[df.model == baseline].sort_values("seed")[metric].to_numpy(float)
            if len(prop) != len(base) or len(prop) < 2:
                continue
            diff = prop - base
            t_p = float(stats.ttest_rel(prop, base).pvalue)
            if np.allclose(diff, 0):
                w_p = 1.0
            else:
                try:
                    w_p = float(stats.wilcoxon(diff).pvalue)
                except ValueError:
                    w_p = 1.0
            lo, hi = bootstrap_ci(diff)
            paired_rows.append({
                "proposed": args.proposed, "baseline": baseline, "metric": metric,
                "n": len(diff), "mean_diff": float(diff.mean()),
                "sd_diff": float(diff.std(ddof=1)), "ci_low": lo, "ci_high": hi,
                "ttest_p": t_p, "wilcoxon_p": w_p,
            })
    paired = pd.DataFrame(paired_rows)
    if paired.empty:
        paired = pd.DataFrame(columns=[
            "proposed", "baseline", "metric", "n", "mean_diff", "sd_diff",
            "ci_low", "ci_high", "ttest_p", "wilcoxon_p", "wilcoxon_holm",
        ])
    # Holm correction within each metric family.
    if not paired.empty:
        for metric in METRICS:
            mask = paired["metric"] == metric
            if mask.any():
                paired.loc[mask, "wilcoxon_holm"] = holm(paired.loc[mask, "wilcoxon_p"].tolist())
    paired.to_csv(out_dir / "paired_seed_tests.csv", index=False)

    # LaTeX main table
    lines = [
        r"\begin{tabular}{l" + "c" * len(METRICS) + r"}",
        r"\toprule",
        r"Method & Acc & Macro-F1 & Macro-P & Macro-R & Macro-AUC & Top-3 \\",
        r"\midrule",
    ]
    for model in present:
        sub = summary[(summary.model == model) & (summary.metric.isin(METRICS))]
        vals = []
        for metric in METRICS:
            row = sub[sub.metric == metric].iloc[0]
            vals.append(f"{row['mean']*100:.2f}$\\pm${row['std']*100:.2f}")
        lines.append(f"{MODEL_LABELS.get(model, model)} & " + " & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out_dir / "main_table.tex").write_text("\n".join(lines), encoding="utf-8")

    # LaTeX paired table (accuracy / macro-F1)
    lines = [
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Baseline & Metric & $\Delta$ (95\% CI) & Holm $p$ \\",
        r"\midrule",
    ]
    for baseline in present:
        if baseline == args.proposed:
            continue
        for metric in ["accuracy", "macro_f1"]:
            sub = paired[(paired.baseline == baseline) & (paired.metric == metric)]
            if sub.empty:
                continue
            r = sub.iloc[0]
            metric_label = {"accuracy": "Accuracy", "macro_f1": "Macro-F1"}.get(metric, metric)
            lines.append(
                f"{MODEL_LABELS.get(baseline, baseline)} & {metric_label} & "
                f"{r.mean_diff*100:+.2f} ({r.ci_low*100:+.2f}, {r.ci_high*100:+.2f}) & "
                f"{r.wilcoxon_holm:.4f} \\\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out_dir / "paired_table.tex").write_text("\n".join(lines), encoding="utf-8")
    print(summary.to_string(index=False))
    print(paired.to_string(index=False))
    print(pd.DataFrame(mcnemar_rows).to_string(index=False))


if __name__ == "__main__":
    main()
