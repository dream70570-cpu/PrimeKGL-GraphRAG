"""Create result figures from the saved metrics."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 160,
})

LABELS = {
    "mlp": "MLP", "xgboost": "XGBoost", "primekgl": "PrimeKGL",
    "sage": "GraphSAGE", "rgcn": "R-GCN", "rag": "GraphRAG\n(retrieval)",
    "gtlm": "Ours\n(RAG+GTLM)",
}
COLORS = {
    "mlp": "#7F7F7F", "xgboost": "#A6A6A6", "primekgl": "#8C6BB1",
    "sage": "#4C72B0", "rgcn": "#2F6DB3", "rag": "#F0A04B", "gtlm": "#C0392B",
}


def save(fig, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def main_results() -> None:
    df = pd.read_csv(ROOT / "results" / "analysis" / "summary_mean_sd.csv")
    models = ["mlp", "xgboost", "primekgl", "sage", "rgcn", "rag", "gtlm"]
    fig, ax = plt.subplots(figsize=(7.4, 3.3))
    x = np.arange(len(models))
    width = 0.38
    for j, (metric, label, color) in enumerate([
        ("accuracy", "Accuracy", "#2F6DB3"), ("macro_f1", "Macro-F1", "#E67E22")
    ]):
        sub = df[df.metric == metric].set_index("model").reindex(models)
        ax.bar(x + (j - 0.5) * width, sub["mean"] * 100,
               yerr=sub["std"] * 100, width=width, label=label, color=color,
               capsize=2, error_kw={"lw": 0.8})
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[m] for m in models], fontsize=7.5)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, ncol=2, loc="upper right")
    ax.grid(axis="y", alpha=0.2)
    ax.set_title("Main results (mean ± SD over 10 seeds)", fontsize=9)
    save(fig, "fig_main_results")


def learning_curves() -> None:
    models = ["mlp", "rgcn", "sage", "gtlm"]
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    for model in models:
        curves = []
        for p in sorted((ROOT / "results" / "main" / "metrics").glob(f"{model}_seed*.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            hist = d.get("history", [])
            if not hist:
                continue
            vals = [h.get("accuracy", h.get("val_accuracy", np.nan)) for h in hist]
            curves.append(vals)
        if not curves:
            continue
        min_len = min(len(v) for v in curves)
        arr = np.array([v[:min_len] for v in curves], dtype=float)
        mean, std = arr.mean(axis=0), arr.std(axis=0)
        ax.plot(np.arange(1, min_len + 1), mean * 100, label=LABELS[model].replace("\n", " "),
                color=COLORS[model], lw=1.5)
        ax.fill_between(np.arange(1, min_len + 1), (mean - std) * 100, (mean + std) * 100,
                        color=COLORS[model], alpha=0.12)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation accuracy (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=7.5)
    ax.grid(alpha=0.2)
    ax.set_title("Validation accuracy during training", fontsize=9)
    save(fig, "fig_learning_curves")


def ablation() -> None:
    df = pd.read_csv(ROOT / "results" / "ablation" / "ablation_summary.csv", header=[0, 1], index_col=0)
    # rebuild from raw to avoid MultiIndex column parsing headaches
    rows = []
    for p in (ROOT / "results" / "ablation" / "metrics").glob("*.json"):
        d = json.loads(p.read_text(encoding="utf-8"))
        rows.append({"variant": d["model"], "seed": d["seed"], **d["metrics"]})
    for p in (ROOT / "results" / "main" / "metrics").glob("gtlm_seed*.json"):
        d = json.loads(p.read_text(encoding="utf-8"))
        rows.append({"variant": "full", "seed": d["seed"], **d["metrics"]})
    df = pd.DataFrame(rows)
    df = df[df.seed.isin([11, 23, 37, 51, 67])]
    labels = {"full": "Full", "no_shared": "w/o shared", "no_disease": "w/o dis.-dis.",
              "no_gene_drug": "w/o gene+drug", "direct_only": "direct only"}
    order = ["full", "no_shared", "no_disease", "no_gene_drug", "direct_only"]
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    x = np.arange(len(order))
    for j, (metric, color, label) in enumerate([("accuracy", "#2F6DB3", "Accuracy"),
                                                ("macro_f1", "#E67E22", "Macro-F1")]):
        means = [df[df.variant == v][metric].mean() * 100 for v in order]
        stds = [df[df.variant == v][metric].std() * 100 for v in order]
        ax.bar(x + (j - 0.5) * 0.38, means, yerr=stds, width=0.38, label=label,
               color=color, capsize=2, error_kw={"lw": 0.8})
    ax.set_xticks(x)
    ax.set_xticklabels([labels[v] for v in order], fontsize=7.2)
    ax.set_ylim(0, 80)
    ax.set_ylabel("Score (%)")
    ax.legend(frameon=False, ncol=2)
    ax.grid(axis="y", alpha=0.2)
    ax.set_title("Ablation of the retrieval agent", fontsize=9)
    save(fig, "fig_ablation")


def robustness() -> None:
    df = pd.read_csv(ROOT / "results" / "robustness" / "summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))
    # coverage
    cov = df[df.condition.str.startswith("coverage")].copy()
    for model in ["mlp", "rgcn", "gtlm"]:
        sub = cov[cov.model == model].groupby("kg_coverage")["accuracy"].agg(["mean", "std"]).reset_index()
        axes[0].plot(sub.kg_coverage, sub["mean"] * 100, marker="o", ms=3, label=LABELS[model].replace("\n", " "),
                     color=COLORS[model])
        axes[0].errorbar(sub.kg_coverage, sub["mean"] * 100, yerr=sub["std"] * 100, fmt="none", ecolor=COLORS[model], capsize=2, lw=0.8)
    axes[0].set_xlabel("Knowledge coverage $\\rho$")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(0, 100)
    axes[0].invert_xaxis()
    axes[0].grid(alpha=0.2)
    axes[0].set_title("(a) KG coverage", fontsize=8.5)
    # noise
    noise_vals = {"noise_0": 0.0, "coverage_0.6": 1.0, "noise_2": 2.0}
    for model in ["mlp", "rgcn", "gtlm"]:
        sub = df[df.condition.isin(noise_vals)].copy()
        sub["noise"] = sub.condition.map(noise_vals)
        sub = sub[sub.model == model].groupby("noise")["accuracy"].agg(["mean", "std"]).reset_index()
        axes[1].plot(sub.noise, sub["mean"] * 100, marker="s", ms=3, label=LABELS[model].replace("\n", " "),
                     color=COLORS[model])
        axes[1].errorbar(sub.noise, sub["mean"] * 100, yerr=sub["std"] * 100, fmt="none", ecolor=COLORS[model], capsize=2, lw=0.8)
    axes[1].set_xlabel("Noise rate $\\lambda$")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 100)
    axes[1].grid(alpha=0.2)
    axes[1].set_title("(b) Observation noise", fontsize=8.5)
    axes[1].legend(frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout()
    save(fig, "fig_robustness")


def cost_bubble() -> None:
    df = pd.read_csv(ROOT / "results" / "main" / "summary.csv")
    agg = df.groupby("model").agg(acc=("accuracy", "mean"), f1=("macro_f1", "mean"),
                                  sec=("seconds", "mean"), params=("params", "mean")).reset_index()
    # Distinguishable colours + marker shapes for overlapping low-cost models.
    cost_colors = {
        "mlp": "#A6A6A6", "xgboost": "#4D4D4D", "primekgl": "#8E44AD",
        "sage": "#2E8B57", "rgcn": "#1F5FA8", "rag": "#E69F00", "gtlm": "#C0392B",
    }
    cost_markers = {
        "mlp": "o", "xgboost": "s", "primekgl": "D", "sage": "^",
        "rgcn": "v", "rag": "P", "gtlm": "o",
    }
    fig, ax = plt.subplots(figsize=(6.1, 3.4))
    handles, labels = [], []
    for _, r in agg.iterrows():
        size = max(30, (r.params / 1000.0) * 8)
        ax.scatter(max(r.sec, 0.01), r.f1 * 100, s=size, color=cost_colors[r.model],
                   marker=cost_markers[r.model], alpha=0.68, edgecolor="white", linewidth=0.9)
        handles.append(Line2D([0], [0], marker=cost_markers[r.model], linestyle="None",
                              markerfacecolor=cost_colors[r.model], markeredgecolor="white",
                              markersize=6))
        labels.append(LABELS[r.model].replace("\n", " "))
    ax.set_xscale("log")
    ax.set_xlabel("Training time per seed (s, log scale)")
    ax.set_ylabel("Macro-F1 (%)")
    ax.set_ylim(0, 70)
    ax.grid(alpha=0.2)
    ax.legend(handles, labels, frameon=False, fontsize=6.2, loc="upper left", ncol=2,
              handletextpad=0.2, columnspacing=0.6, borderaxespad=0.2)
    ax.set_title("Performance vs. training cost (bubble = #parameters)", fontsize=9)
    save(fig, "fig_cost")


def knowledge_stats() -> None:
    types = {"Disease": 50, "Phenotype": 677, "Gene/protein": 265, "Drug": 118}
    rels = {"disease-phenotype": 913, "disease-gene": 1000, "indication": 208,
            "contraindication": 109, "disease-disease": 16, "drug-gene": 204}
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8))
    axes[0].bar(list(types.keys()), list(types.values()), color=["#2F6DB3", "#E67E22", "#8C6BB1", "#2E7D4F"])
    axes[0].set_ylabel("Nodes")
    axes[0].set_title("(a) Clinical KG nodes", fontsize=8.5)
    axes[0].tick_params(axis="x", rotation=20, labelsize=7.5)
    axes[1].bar(list(rels.keys()), list(rels.values()), color="#4C72B0")
    axes[1].set_ylabel("Edges")
    axes[1].set_title("(b) Relation-typed edges", fontsize=8.5)
    axes[1].tick_params(axis="x", rotation=35, labelsize=7)
    fig.tight_layout()
    save(fig, "fig_knowledge_stats")


if __name__ == "__main__":
    main_results()
    learning_curves()
    ablation()
    robustness()
    cost_bubble()
    knowledge_stats()
    print("figures written to", FIG)
