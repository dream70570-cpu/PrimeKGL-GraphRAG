"""PrimeKG loading, disease selection, and clinical subgraph construction."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

REL_DISEASE_PHENO = "disease_phenotype_positive"
REL_DISEASE_DISEASE = "disease_disease"
REL_DISEASE_GENE = "disease_protein"
REL_INDICATION = "indication"
REL_CONTRAINDICATION = "contraindication"
REL_DRUG_GENE = "drug_protein"

NODE_TYPES = {
    "disease": 0,
    "effect/phenotype": 1,
    "gene/protein": 2,
    "drug": 3,
}
TYPE_NAMES = {v: k for k, v in NODE_TYPES.items()}


def load_primekg(nodes_csv: str | Path, edges_csv: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the node and edge tables of PrimeKG v2.1."""
    nodes = pd.read_csv(nodes_csv)
    edges = pd.read_csv(edges_csv)
    nodes["node_index"] = nodes["node_index"].astype(np.int64)
    edges["x_index"] = edges["x_index"].astype(np.int64)
    edges["y_index"] = edges["y_index"].astype(np.int64)
    return nodes, edges


def phenotype_counts(nodes: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    """Count positive phenotype annotations for every disease."""
    dp = edges[edges["relation"] == REL_DISEASE_PHENO]
    disease_ids = nodes.loc[nodes["node_type"] == "disease", ["node_index", "node_name", "node_source"]]
    counts = (
        dp.groupby("x_index")["y_index"]
        .nunique()
        .rename("phenotype_count")
        .reset_index()
        .rename(columns={"x_index": "node_index"})
    )
    out = disease_ids.merge(counts, on="node_index", how="left")
    out["phenotype_count"] = out["phenotype_count"].fillna(0).astype(int)
    return out


def select_disease_classes(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    n_classes: int = 60,
    min_phenotypes: int = 8,
    max_phenotypes: int = 80,
    exclude_terms: Iterable[str] = ("disease", "syndrome", "disorder", "abnormality"),
    pattern: str | None = None,
    exclude_pattern: str | None = None,
) -> pd.DataFrame:
    """Select well-annotated disease classes for the proxy benchmark.

    Diseases with very few phenotypes are uninformative; extremely broad terms
    are avoided so that the benchmark is not dominated by generic phenotype
    profiles.  The selection is deterministic (ordered by phenotype count and
    name) and is written to disk as a manifest by the preparation script.
    """
    counts = phenotype_counts(nodes, edges)
    counts = counts[(counts["phenotype_count"] >= min_phenotypes) &
                    (counts["phenotype_count"] <= max_phenotypes)]
    counts["node_name"] = counts["node_name"].astype(str)
    # Drop obvious root/grouping concepts.
    mask = ~counts["node_name"].str.lower().isin([t.lower() for t in exclude_terms])
    counts = counts[mask].copy()
    if pattern:
        counts = counts[counts["node_name"].str.contains(pattern, case=False, regex=True, na=False)]
    if exclude_pattern:
        counts = counts[~counts["node_name"].str.contains(exclude_pattern, case=False, regex=True, na=False)]
    counts = counts.sort_values(["phenotype_count", "node_name"], ascending=[False, True])
    return counts.head(n_classes).reset_index(drop=True)


@dataclass
class ClinicalKG:
    """A compact, type-aware subgraph induced by the selected diseases."""

    node_index: np.ndarray          # global PrimeKG node_index, compact order
    node_name: np.ndarray
    node_type: np.ndarray           # local type id (0 disease, 1 phenotype, 2 gene, 3 drug)
    node_type_name: list[str]
    edge_index: np.ndarray          # [2, E] compact ids, both directions
    edge_type: np.ndarray           # [E] relation id
    relation_names: list[str]
    disease_ids: np.ndarray         # compact ids of the disease classes
    disease_names: list[str]
    phenotype_ids: np.ndarray       # compact ids of all phenotypes in the KG
    phenotype_names: list[str]
    full_disease_phenotype: np.ndarray  # [2, E_dp] compact ids
    kg_disease_phenotype: np.ndarray    # [2, E_dp_kg] compact ids (masked view)
    disease_gene_edges: np.ndarray
    disease_drug_edges: np.ndarray
    indication_edges: np.ndarray
    contraindication_edges: np.ndarray
    disease_disease_edges: np.ndarray
    drug_gene_edges: np.ndarray
    seed: int
    kg_coverage: float


def _directed_edges(edges: pd.DataFrame, x_name: str, y_name: str) -> np.ndarray:
    if edges.empty:
        return np.empty((2, 0), dtype=np.int64)
    return np.stack([edges[x_name].to_numpy(np.int64), edges[y_name].to_numpy(np.int64)])


def build_clinical_kg(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    selected_diseases: pd.DataFrame,
    kg_coverage: float = 0.6,
    seed: int = 42,
) -> ClinicalKG:
    """Build a clinical subgraph for the selected disease classes.

    The graph keeps the six relation families that are useful for knowledge-
    guided diagnosis: disease-phenotype, disease-disease, disease-gene,
    drug-disease (indication/contraindication), and drug-gene.  Only a fraction
    ``kg_coverage`` of disease-phenotype edges is exposed to the models; the
    complete set is retained separately to simulate partially observed
    patients (the benchmark generator samples observations from it).
    """
    if not 0 < kg_coverage <= 1:
        raise ValueError("kg_coverage must be in (0, 1]")
    rng = np.random.default_rng(seed)
    selected = selected_diseases.copy()
    selected["node_index"] = selected["node_index"].astype(np.int64)
    disease_global = set(selected["node_index"].tolist())

    # ---- phenotype set -------------------------------------------------
    dp_all = edges[edges["relation"] == REL_DISEASE_PHENO]
    dp_sel = dp_all[dp_all["x_index"].isin(disease_global)].copy()
    phenotype_global = set(dp_sel["y_index"].tolist())
    # keep only phenotype-type endpoints, as expected by the schema
    phenotype_global &= set(nodes.loc[nodes["node_type"] == "effect/phenotype", "node_index"].tolist())

    # ---- auxiliary nodes ----------------------------------------------
    dg = edges[edges["relation"] == REL_DISEASE_GENE]
    dg_sel = dg[dg["x_index"].isin(disease_global)].copy()
    gene_global = set(dg_sel["y_index"].tolist())

    indication_all = edges[edges["relation"] == REL_INDICATION]
    indication_sel = indication_all[indication_all["y_index"].isin(disease_global)]
    contraindication_all = edges[edges["relation"] == REL_CONTRAINDICATION]
    contraindication_sel = contraindication_all[contraindication_all["y_index"].isin(disease_global)]
    drug_global = set(indication_sel["x_index"].tolist()) | set(contraindication_sel["x_index"].tolist())

    # drug-gene edges only if both endpoints survive
    dger = edges[edges["relation"] == REL_DRUG_GENE]
    dger_sel = dger[dger["x_index"].isin(drug_global) & dger["y_index"].isin(gene_global)]

    disease_disease = edges[edges["relation"] == REL_DISEASE_DISEASE]
    ddisease_sel = disease_disease[disease_disease["x_index"].isin(disease_global) &
                                    disease_disease["y_index"].isin(disease_global)]
    # edges.csv stores both directions of each undirected relation; keep one
    # canonical direction for disease-disease edges (the graph adds the
    # reverse direction below).
    _a = ddisease_sel["x_index"].to_numpy(np.int64)
    _b = ddisease_sel["y_index"].to_numpy(np.int64)
    ddisease_sel = ddisease_sel.assign(
        x_index=np.minimum(_a, _b), y_index=np.maximum(_a, _b)
    ).drop_duplicates(subset=["x_index", "y_index"])

    # ---- compact node table -------------------------------------------
    selected_ids = list(selected["node_index"])
    all_ids = selected_ids + sorted(phenotype_global) + sorted(gene_global) + sorted(drug_global)
    # remove duplicates while preserving order (in case of overlap; types are disjoint)
    seen: set[int] = set()
    unique_ids: list[int] = []
    for i in all_ids:
        if int(i) not in seen:
            seen.add(int(i))
            unique_ids.append(int(i))
    node_index = np.asarray(unique_ids, dtype=np.int64)
    g2c = {int(g): i for i, g in enumerate(node_index)}
    node_table = nodes.set_index("node_index").reindex(node_index)
    node_name = node_table["node_name"].astype(str).to_numpy()
    node_type_name = node_table["node_type"].astype(str).to_numpy()
    node_type = np.asarray([NODE_TYPES.get(t, 4) for t in node_type_name], dtype=np.int64)

    disease_ids = np.asarray([g2c[int(i)] for i in selected["node_index"]], dtype=np.int64)
    disease_names = [str(x) for x in selected["node_name"]]
    phenotype_ids = np.asarray([g2c[int(i)] for i in sorted(phenotype_global)], dtype=np.int64)
    _node_name_map = nodes.set_index("node_index")["node_name"].astype(str).to_dict()
    phenotype_names = [_node_name_map[int(i)] for i in sorted(phenotype_global)]

    # ---- disease-phenotype edges --------------------------------------
    dp_arrays = _directed_edges(dp_sel, "x_index", "y_index")
    # map to compact ids
    dp_compact = np.stack([np.asarray([g2c[int(i)] for i in dp_arrays[0]]),
                           np.asarray([g2c[int(i)] for i in dp_arrays[1]])])
    # apply coverage mask at the edge level, keeping at least two edges per disease
    n_dp = dp_compact.shape[1]
    keep = rng.random(n_dp) < kg_coverage
    # ensure every disease keeps at least min(2, degree) edges
    for c in disease_ids:
        idx = np.where(dp_compact[0] == c)[0]
        if len(idx) == 0:
            continue
        if keep[idx].sum() < min(2, len(idx)):
            chosen = rng.choice(idx, size=min(2, len(idx)), replace=False)
            keep[chosen] = True
    dp_kg = dp_compact[:, keep]

    # ---- auxiliary edge lists -----------------------------------------
    dg_compact = _directed_edges(dg_sel, "x_index", "y_index")
    dg_compact = np.stack([np.asarray([g2c[int(i)] for i in dg_compact[0]]),
                           np.asarray([g2c[int(i)] for i in dg_compact[1]])]) if dg_compact.size else np.empty((2, 0), dtype=np.int64)

    def _compact(frame: pd.DataFrame) -> np.ndarray:
        arr = _directed_edges(frame, "x_index", "y_index")
        if arr.shape[1] == 0:
            return np.empty((2, 0), dtype=np.int64)
        return np.stack([np.asarray([g2c[int(i)] for i in arr[0]]),
                         np.asarray([g2c[int(i)] for i in arr[1]])])

    indication_compact = _compact(indication_sel)
    contraindication_compact = _compact(contraindication_sel)
    ddisease_compact = _compact(ddisease_sel)
    dger_compact = _compact(dger_sel)

    # assign relation ids
    rel_names: list[str] = []
    rel_id: dict[str, int] = {}
    def rid(name: str) -> int:
        if name not in rel_id:
            rel_id[name] = len(rel_names)
            rel_names.append(name)
        return rel_id[name]

    src: list[np.ndarray] = []
    dst: list[np.ndarray] = []
    rtype: list[np.ndarray] = []

    def add(edge_pairs: np.ndarray, relation: str) -> None:
        if edge_pairs.shape[1] == 0:
            return
        src.append(edge_pairs[0]); dst.append(edge_pairs[1])
        rtype.append(np.full(edge_pairs.shape[1], rid(relation), dtype=np.int64))

    add(dp_kg, REL_DISEASE_PHENO)
    add(dg_compact, REL_DISEASE_GENE)
    add(indication_compact, REL_INDICATION)
    add(contraindication_compact, REL_CONTRAINDICATION)
    add(ddisease_compact, REL_DISEASE_DISEASE)
    add(dger_compact, REL_DRUG_GENE)
    if src:
        edge_index = np.stack([np.concatenate(src), np.concatenate(dst)])
        edge_type = np.concatenate(rtype)
    else:
        edge_index = np.empty((2, 0), dtype=np.int64)
        edge_type = np.empty(0, dtype=np.int64)
    # undirected graph: add reverse edges
    edge_index = np.concatenate([edge_index, edge_index[::-1]], axis=1)
    edge_type = np.concatenate([edge_type, edge_type])

    return ClinicalKG(
        node_index=node_index,
        node_name=node_name,
        node_type=node_type,
        node_type_name=list(node_type_name),
        edge_index=edge_index,
        edge_type=edge_type,
        relation_names=rel_names,
        disease_ids=disease_ids,
        disease_names=disease_names,
        phenotype_ids=phenotype_ids,
        phenotype_names=phenotype_names,
        full_disease_phenotype=dp_compact,
        kg_disease_phenotype=dp_kg,
        disease_gene_edges=dg_compact,
        disease_drug_edges=np.concatenate([indication_compact, contraindication_compact], axis=1),
        indication_edges=indication_compact,
        contraindication_edges=contraindication_compact,
        disease_disease_edges=ddisease_compact,
        drug_gene_edges=dger_compact,
        seed=seed,
        kg_coverage=kg_coverage,
    )


def save_clinical_kg(kg: ClinicalKG, path: str | Path) -> None:
    """Persist a ClinicalKG as a compressed npz file plus metadata json."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        node_index=kg.node_index,
        node_name=np.asarray(kg.node_name, dtype=object),
        node_type=kg.node_type,
        node_type_name=np.asarray(kg.node_type_name, dtype=object),
        edge_index=kg.edge_index,
        edge_type=kg.edge_type,
        relation_names=np.asarray(kg.relation_names, dtype=object),
        disease_ids=kg.disease_ids,
        disease_names=np.asarray(kg.disease_names, dtype=object),
        phenotype_ids=kg.phenotype_ids,
        phenotype_names=np.asarray(kg.phenotype_names, dtype=object),
        full_disease_phenotype=kg.full_disease_phenotype,
        kg_disease_phenotype=kg.kg_disease_phenotype,
        disease_gene_edges=kg.disease_gene_edges,
        disease_drug_edges=kg.disease_drug_edges,
        indication_edges=kg.indication_edges,
        contraindication_edges=kg.contraindication_edges,
        disease_disease_edges=kg.disease_disease_edges,
        drug_gene_edges=kg.drug_gene_edges,
        seed=np.asarray(kg.seed),
        kg_coverage=np.asarray(kg.kg_coverage),
    )


def load_clinical_kg(path: str | Path) -> ClinicalKG:
    data = np.load(path, allow_pickle=True)
    return ClinicalKG(
        node_index=data["node_index"],
        node_name=data["node_name"],
        node_type=data["node_type"],
        node_type_name=list(data["node_type_name"]),
        edge_index=data["edge_index"],
        edge_type=data["edge_type"],
        relation_names=list(data["relation_names"]),
        disease_ids=data["disease_ids"],
        disease_names=[str(x) for x in data["disease_names"]],
        phenotype_ids=data["phenotype_ids"],
        phenotype_names=[str(x) for x in data["phenotype_names"]],
        full_disease_phenotype=data["full_disease_phenotype"],
        kg_disease_phenotype=data["kg_disease_phenotype"],
        disease_gene_edges=data["disease_gene_edges"],
        disease_drug_edges=data["disease_drug_edges"],
        indication_edges=data["indication_edges"],
        contraindication_edges=data["contraindication_edges"],
        disease_disease_edges=data["disease_disease_edges"],
        drug_gene_edges=data["drug_gene_edges"],
        seed=int(data["seed"]),
        kg_coverage=float(data["kg_coverage"]),
    )
