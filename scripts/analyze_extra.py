"""Summarise ablation and robustness results into tables."""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    seeds = [11, 23, 37, 51, 67]
    rows = []
    for p in glob.glob(str(ROOT / "results" / "ablation" / "metrics" / "*.json")):
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        rows.append({"variant": d["model"], "seed": d["seed"], **d["metrics"]})
    for p in glob.glob(str(ROOT / "results" / "main" / "metrics" / "gtlm_seed*.json")):
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        rows.append({"variant": "full", "seed": d["seed"], **d["metrics"]})
    df = pd.DataFrame(rows)
    df = df[df.seed.isin(seeds)]
    labels = {
        "full": "Full GTLM",
        "no_shared": "w/o shared-phenotype",
        "no_disease": "w/o disease-disease",
        "no_gene_drug": "w/o gene+drug",
        "direct_only": "direct evidence only",
    }
    summary = df.groupby("variant")[["accuracy", "macro_f1", "macro_auc"]].agg(["mean", "std"]).round(4)
    summary.to_csv(ROOT / "results" / "ablation" / "ablation_summary.csv")
    lines = [r"\begin{tabular}{lccc}", r"\toprule",
             r"Variant & Acc & Macro-F1 & Macro-AUC \\", r"\midrule"]
    for v in ["full", "no_shared", "no_disease", "no_gene_drug", "direct_only"]:
        sub = df[df.variant == v]
        lines.append(
            f"{labels[v]} & {sub.accuracy.mean()*100:.2f}$\\pm${sub.accuracy.std()*100:.2f} & "
            f"{sub.macro_f1.mean()*100:.2f}$\\pm${sub.macro_f1.std()*100:.2f} & "
            f"{sub.macro_auc.mean()*100:.2f}$\\pm${sub.macro_auc.std()*100:.2f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (ROOT / "results" / "ablation" / "ablation_table.tex").write_text("\n".join(lines), encoding="utf-8")

    # paired tests vs full for ablation
    paired = []
    for v in ["no_shared", "no_disease", "no_gene_drug", "direct_only"]:
        for metric in ["accuracy", "macro_f1"]:
            a = df[df.variant == v].sort_values("seed")[metric].to_numpy(float)
            b = df[df.variant == "full"].sort_values("seed")[metric].to_numpy(float)
            diff = a - b
            p = float(stats.ttest_rel(a, b).pvalue)
            wp = 1.0 if np.allclose(diff, 0) else float(stats.wilcoxon(diff).pvalue)
            paired.append({"variant": v, "metric": metric, "mean_diff": diff.mean(),
                           "ttest_p": p, "wilcoxon_p": wp})
    pd.DataFrame(paired).to_csv(ROOT / "results" / "ablation" / "ablation_paired.csv", index=False)

    # robustness
    rob_path = ROOT / "results" / "robustness" / "summary.csv"
    if rob_path.exists():
        rob = pd.read_csv(rob_path)
        agg = rob.groupby(["condition", "model"])[["accuracy", "macro_f1", "macro_auc"]].agg(["mean", "std"]).round(4)
        agg.to_csv(ROOT / "results" / "robustness" / "robustness_summary.csv")
        lines = [r"\begin{tabular}{llccc}", r"\toprule",
                 r"Condition & Model & Acc & Macro-F1 & Macro-AUC \\", r"\midrule"]
        cond_labels = {
            "coverage_1.0": r"$\rho=1.0$",
            "coverage_0.6": r"$\rho=0.6$",
            "coverage_0.3": r"$\rho=0.3$",
            "noise_0": r"$\lambda=0$",
            "noise_2": r"$\lambda=2$",
        }
        model_labels = {"mlp": "MLP", "rgcn": "R-GCN", "gtlm": "GTLM"}
        for cond in rob["condition"].unique():
            for model in ["mlp", "rgcn", "gtlm"]:
                sub = rob[(rob.condition == cond) & (rob.model == model)]
                if sub.empty:
                    continue
                lines.append(
                    f"{cond_labels.get(cond, cond)} & {model_labels.get(model, model)} & {sub.accuracy.mean()*100:.2f}$\\pm${sub.accuracy.std()*100:.2f} & "
                    f"{sub.macro_f1.mean()*100:.2f}$\\pm${sub.macro_f1.std()*100:.2f} & "
                    f"{sub.macro_auc.mean()*100:.2f}$\\pm${sub.macro_auc.std()*100:.2f} \\\\"
                )
        lines += [r"\bottomrule", r"\end{tabular}"]
        (ROOT / "results" / "robustness" / "robustness_table.tex").write_text("\n".join(lines), encoding="utf-8")
    print("done")


if __name__ == "__main__":
    main()
