"""Extra tables used by the experiment-record attachment."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    out = ROOT / "results" / "attachment_tables"
    out.mkdir(parents=True, exist_ok=True)

    # per-seed accuracy
    df = pd.read_csv(ROOT / "results" / "main" / "summary.csv")
    acc = df.pivot(index="seed", columns="model", values="accuracy").sort_index()
    order = ["mlp", "xgboost", "primekgl", "sage", "rgcn", "rag", "gtlm"]
    acc = acc.reindex(columns=[m for m in order if m in acc.columns])
    lines = [r"\begin{tabular}{r" + "c" * len(acc.columns) + "}",
             r"\toprule",
             "Seed & " + " & ".join(m.upper() for m in acc.columns) + r" \\",
             r"\midrule"]
    for seed, row in acc.iterrows():
        lines.append(f"{int(seed)} & " + " & ".join(f"{v*100:.1f}" for v in row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "seed_accuracy_table.tex").write_text("\n".join(lines), encoding="utf-8")

    # full paired table
    p = pd.read_csv(ROOT / "results" / "analysis" / "paired_seed_tests.csv")
    p = p[p.metric.isin(["accuracy", "macro_f1", "macro_auc"])]
    labels = {"mlp": "MLP", "xgboost": "XGBoost", "primekgl": "PrimeKGL",
              "sage": "GraphSAGE", "rgcn": "R-GCN", "rag": "GraphRAG"}
    lines = [r"\begin{tabular}{llcccc}", r"\toprule",
             r"Baseline & Metric & $\Delta$ & 95\% CI & $t$-test $p$ & Wilcoxon Holm $p$ \\",
             r"\midrule"]
    metric_labels = {"accuracy": "Accuracy", "macro_f1": "Macro-F1", "macro_auc": "Macro-AUC"}
    for _, r in p.iterrows():
        lines.append(
            f"{labels.get(r.baseline, r.baseline)} & {metric_labels.get(r.metric, r.metric)} & {r.mean_diff*100:+.2f} & "
            f"[{r.ci_low*100:+.2f}, {r.ci_high*100:+.2f}] & {r.ttest_p:.2e} & {r.wilcoxon_holm:.4f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "full_paired_table.tex").write_text("\n".join(lines), encoding="utf-8")

    # disease list (two per row)
    sel = pd.read_csv(ROOT.parent.parent / "data" / "disease_selection.csv")
    # The prepared benchmark lives one level above the repository in the
    # original workspace; fall back to the repo-local copy if present.
    if "node_name" not in sel.columns:
        raise SystemExit("disease_selection.csv not found")
    rows = []
    for i in range(0, len(sel), 2):
        left = sel.iloc[i]
        right = sel.iloc[i + 1] if i + 1 < len(sel) else None
        rows.append((str(left.node_name).replace("_", r"\_"), int(left.phenotype_count),
                     "" if right is None else str(right.node_name).replace("_", r"\_"),
                     "" if right is None else int(right.phenotype_count)))
    lines = [r"\begin{tabular}{p{0.40\linewidth}r p{0.40\linewidth}r}",
             r"\toprule",
             r"Disease & \#P & Disease & \#P \\",
             r"\midrule"]
    for a, b, c, d in rows:
        lines.append(f"{a} & {b} & {c} & {d} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "disease_list_table.tex").write_text("\n".join(lines), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
