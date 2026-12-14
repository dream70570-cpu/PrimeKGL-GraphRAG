"""Deterministic GraphRAG agent and evidence-token construction."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .primekg import (
    ClinicalKG,
    REL_DISEASE_DISEASE,
    REL_DISEASE_GENE,
    REL_DISEASE_PHENO,
    REL_INDICATION,
    REL_CONTRAINDICATION,
)
from .benchmark import Benchmark


@dataclass
class RAGCase:
    candidates: np.ndarray        # [K] class ids
    cand_nodes: np.ndarray        # [K] compact node ids
    label_pos: int
    token_node: np.ndarray        # [K, L]
    token_rel: np.ndarray
    token_type: np.ndarray
    token_value: np.ndarray
    token_mask: np.ndarray
    features: np.ndarray          # [K, F]
    query_node: np.ndarray        # [O]
    query_value: np.ndarray
    query_mask: np.ndarray


class RAGRetriever:
    """Multi-query graph retrieval over PrimeKG disease/phenotype/gene/drug paths.

    The retrieval "agent" decomposes a patient query into five evidence
    queries: direct phenotype evidence, shared-phenotype evidence,
    disease-disease evidence, shared-gene evidence, and drug evidence.  The
    weighted combination is used to retrieve candidate diseases; the evidence
    paths are then converted into graph tokens for the Graph-Token Transformer.
    """

    TOKEN_TYPES = {
        "query": 0,
        "candidate": 1,
        "direct": 2,
        "shared": 3,
        "gene": 4,
        "drug": 5,
        "disease": 6,
    }
    FEATURE_NAMES = [
        "retrieval", "direct", "shared", "disease", "gene", "drug",
        "n_direct", "n_shared", "n_gene", "n_drug", "n_disease",
    ]

    def __init__(
        self,
        kg: ClinicalKG,
        top_k: int = 20,
        max_tokens: int = 24,
        weights: dict[str, float] | None = None,
        token_types: set[str] | None = None,
    ):
        self.kg = kg
        self.top_k = int(top_k)
        self.max_tokens = int(max_tokens)
        self.max_evidence = self.max_tokens - 2
        self.weights = {
            "direct": 1.0,
            "shared": 0.6,
            "disease": 0.3,
            "gene": 0.3,
            "drug": 0.2,
        }
        if weights:
            self.weights.update(weights)
        self.token_types = set(token_types) if token_types is not None else {"direct", "shared", "gene", "drug", "disease"}

        self.C = len(kg.disease_ids)
        self.P = len(kg.phenotype_ids)
        self.N = len(kg.node_index)
        self.d2class = {int(cid): i for i, cid in enumerate(kg.disease_ids)}
        self.p2local = {int(cid): i for i, cid in enumerate(kg.phenotype_ids)}
        self.class_dnode = np.asarray([int(x) for x in kg.disease_ids], dtype=np.int64)
        self.phenotype_cids = np.asarray([int(x) for x in kg.phenotype_ids], dtype=np.int64)
        self.gene_cids = np.where(kg.node_type == 2)[0].astype(np.int64)
        self.drug_cids = np.where(kg.node_type == 3)[0].astype(np.int64)
        self.g2local = {int(cid): i for i, cid in enumerate(self.gene_cids)}
        self.r2local = {int(cid): i for i, cid in enumerate(self.drug_cids)}
        self.rel_id = {name: i for i, name in enumerate(kg.relation_names)}
        self.rel_dp = self.rel_id.get(REL_DISEASE_PHENO, 0)
        self.rel_dd = self.rel_id.get(REL_DISEASE_DISEASE, 0)
        self.rel_dg = self.rel_id.get(REL_DISEASE_GENE, 0)
        self.rel_ind = self.rel_id.get(REL_INDICATION, 0)
        self.rel_con = self.rel_id.get(REL_CONTRAINDICATION, 0)

        self.A_dp = np.zeros((self.C, self.P), dtype=np.float32)
        for d, p in zip(kg.kg_disease_phenotype[0], kg.kg_disease_phenotype[1]):
            self.A_dp[self.d2class[int(d)], self.p2local[int(p)]] = 1.0

        self.A_dd = np.zeros((self.C, self.C), dtype=np.float32)
        for a, b in zip(kg.disease_disease_edges[0], kg.disease_disease_edges[1]):
            if int(a) in self.d2class and int(b) in self.d2class:
                self.A_dd[self.d2class[int(a)], self.d2class[int(b)]] = 1.0
        self.A_dd = np.maximum(self.A_dd, self.A_dd.T)

        self.A_dg = np.zeros((self.C, max(1, len(self.gene_cids))), dtype=np.float32)
        for d, g in zip(kg.disease_gene_edges[0], kg.disease_gene_edges[1]):
            if int(d) in self.d2class and int(g) in self.g2local:
                self.A_dg[self.d2class[int(d)], self.g2local[int(g)]] = 1.0

        R = max(1, len(self.drug_cids))
        self.A_dr = np.zeros((self.C, R), dtype=np.float32)
        self.A_dr_ind = np.zeros((self.C, R), dtype=np.float32)
        self.A_dr_con = np.zeros((self.C, R), dtype=np.float32)
        for frame, target in ((kg.indication_edges, self.A_dr_ind), (kg.contraindication_edges, self.A_dr_con)):
            for drug, disease in zip(frame[0], frame[1]):
                if int(drug) in self.r2local and int(disease) in self.d2class:
                    target[self.d2class[int(disease)], self.r2local[int(drug)]] = 1.0
        self.A_dr = np.clip(self.A_dr_ind + self.A_dr_con, 0, 1) if self.drug_cids.size else np.zeros((self.C, 1), dtype=np.float32)

        self.df = self.A_dp.sum(axis=0)
        self.idf = np.log((self.C + 1.0) / (self.df + 1.0)) + 1.0
        self.node_degree = np.zeros(self.N, dtype=np.float32)
        np.add.at(self.node_degree, kg.edge_index[0], 1.0)

    # ------------------------------------------------------------------
    def _normalise(self, v: np.ndarray) -> np.ndarray:
        v = np.log1p(np.asarray(v, dtype=np.float32))
        m = float(v.max())
        return v / m if m > 0 else v

    def patient_vectors(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        obs = np.asarray(obs, dtype=np.int64)
        x = np.zeros(self.P, dtype=np.float32)
        x[obs] = self.idf[obs]
        total = float(x.sum())
        if total > 0:
            x = x / total
        direct = self.A_dp @ x
        shared_p = self.A_dp.T @ direct
        shared = self.A_dp @ shared_p
        disease = self.A_dd @ direct
        gene_support = self.A_dg.T @ direct
        gene = self.A_dg @ gene_support
        drug_support = self.A_dr.T @ direct
        drug = self.A_dr @ drug_support
        scores = {
            "x": x,
            "direct": direct,
            "shared": shared,
            "shared_p": shared_p,
            "disease": disease,
            "gene": gene,
            "gene_support": gene_support,
            "drug": drug,
            "drug_support": drug_support,
        }
        combined = (
            self.weights["direct"] * self._normalise(direct)
            + self.weights["shared"] * self._normalise(shared)
            + self.weights["disease"] * self._normalise(disease)
            + self.weights["gene"] * self._normalise(gene)
            + self.weights["drug"] * self._normalise(drug)
        )
        scores["combined"] = combined / max(1e-6, float(combined.max()))
        return scores

    def retrieve(self, obs: np.ndarray, k: int | None = None) -> np.ndarray:
        k = self.top_k if k is None else int(k)
        vec = self.patient_vectors(obs)
        return np.argsort(-vec["combined"], kind="stable")[:k]

    # ------------------------------------------------------------------
    def _count(self, arr: np.ndarray, mask: np.ndarray | None = None) -> int:
        if mask is not None:
            arr = arr[mask]
        return int(arr.size)

    def evidence(self, obs: np.ndarray, c: int, vec: dict[str, np.ndarray]) -> tuple[list[int], list[int], list[int], list[float]]:
        """Return (node ids, relation ids, token types, values) for one candidate."""
        obs = np.asarray(obs, dtype=np.int64)
        node_ids: list[int] = []
        rel_ids: list[int] = []
        types: list[int] = []
        values: list[float] = []
        budget = self.max_evidence

        # 1) direct phenotype evidence
        direct_obs = obs[self.A_dp[c, obs] > 0]
        direct_obs = sorted(direct_obs.tolist(), key=lambda p: -self.idf[p])
        if "direct" in self.token_types:
            for p in direct_obs[:6]:
                if len(node_ids) >= budget:
                    break
                node_ids.append(int(self.phenotype_cids[p]))
                rel_ids.append(self.rel_dp)
                types.append(self.TOKEN_TYPES["direct"])
                values.append(float(self.idf[p] / max(1e-6, self.idf.max())))

        # 2) shared-phenotype evidence (phenotype neighbourhood of the candidate)
        cand_phenos = np.where(self.A_dp[c] > 0)[0]
        cand_phenos = cand_phenos[~np.isin(cand_phenos, direct_obs)]
        shared_score = vec["shared_p"][cand_phenos] if len(cand_phenos) else np.array([])
        if "shared" in self.token_types:
            for p in [int(x) for x in np.argsort(-shared_score)[:4]] if len(cand_phenos) else []:
                if len(node_ids) >= budget:
                    break
                if shared_score[p] <= 0:
                    continue
                node_ids.append(int(self.phenotype_cids[cand_phenos[p]]))
                rel_ids.append(self.rel_dp)
                types.append(self.TOKEN_TYPES["shared"])
                values.append(float(self._normalise(shared_score)[p]))

        # 3) gene evidence
        cand_genes = np.where(self.A_dg[c] > 0)[0]
        if len(cand_genes) and "gene" in self.token_types:
            gs = vec["gene_support"][cand_genes]
            for p in [int(x) for x in np.argsort(-gs)[:3]]:
                if len(node_ids) >= budget:
                    break
                if gs[p] <= 0:
                    continue
                node_ids.append(int(self.gene_cids[cand_genes[p]]))
                rel_ids.append(self.rel_dg)
                types.append(self.TOKEN_TYPES["gene"])
                values.append(float(self._normalise(gs)[p]))

        # 4) drug evidence
        cand_drugs = np.where(self.A_dr[c] > 0)[0]
        if len(cand_drugs) and "drug" in self.token_types:
            rs = vec["drug_support"][cand_drugs]
            for p in [int(x) for x in np.argsort(-rs)[:3]]:
                if len(node_ids) >= budget:
                    break
                if rs[p] <= 0:
                    continue
                node_ids.append(int(self.drug_cids[cand_drugs[p]]))
                rel_ids.append(self.rel_ind if self.A_dr_ind[c, cand_drugs[p]] > 0 else self.rel_con)
                types.append(self.TOKEN_TYPES["drug"])
                values.append(float(self._normalise(rs)[p]))

        # 5) disease-disease evidence
        cand_dd = np.where(self.A_dd[c] > 0)[0]
        if len(cand_dd) and "disease" in self.token_types:
            ds = vec["direct"][cand_dd]
            for p in [int(x) for x in np.argsort(-ds)[:3]]:
                if len(node_ids) >= budget:
                    break
                if ds[p] <= 0:
                    continue
                node_ids.append(int(self.class_dnode[cand_dd[p]]))
                rel_ids.append(self.rel_dd)
                types.append(self.TOKEN_TYPES["disease"])
                values.append(float(self._normalise(ds)[p]))
        return node_ids, rel_ids, types, values

    def features(self, c: int, obs: np.ndarray, vec: dict[str, np.ndarray]) -> np.ndarray:
        direct_obs = int((self.A_dp[c, np.asarray(obs)] > 0).sum())
        cand_phenos = np.where(self.A_dp[c] > 0)[0]
        shared_obs = int((vec["shared_p"][cand_phenos] > 0).sum()) if len(cand_phenos) and "shared" in self.token_types else 0
        n_gene = int((vec["gene_support"][self.A_dg[c] > 0] > 0).sum()) if self.A_dg[c].sum() > 0 and "gene" in self.token_types else 0
        n_drug = int((vec["drug_support"][self.A_dr[c] > 0] > 0).sum()) if self.A_dr[c].sum() > 0 and "drug" in self.token_types else 0
        n_dd = int((vec["direct"][self.A_dd[c] > 0] > 0).sum()) if self.A_dd[c].sum() > 0 and "disease" in self.token_types else 0
        values = np.asarray([
            vec["combined"][c],
            self._normalise(vec["direct"])[c] if "direct" in self.token_types else 0.0,
            self._normalise(vec["shared"])[c] if "shared" in self.token_types else 0.0,
            self._normalise(vec["disease"])[c] if "disease" in self.token_types else 0.0,
            self._normalise(vec["gene"])[c] if "gene" in self.token_types else 0.0,
            self._normalise(vec["drug"])[c] if "drug" in self.token_types else 0.0,
            np.log1p(direct_obs),
            np.log1p(shared_obs),
            np.log1p(n_gene),
            np.log1p(n_drug),
            np.log1p(n_dd),
        ], dtype=np.float32)
        return values

    # ------------------------------------------------------------------
    def build_case(self, obs: np.ndarray, candidates: Sequence[int], true_label: int | None) -> RAGCase:
        obs = np.asarray(obs, dtype=np.int64)
        vec = self.patient_vectors(obs)
        candidates = list(candidates)
        label_pos = -1
        if true_label is not None:
            if true_label in candidates:
                label_pos = candidates.index(true_label)
            else:
                candidates.append(int(true_label))
                label_pos = len(candidates) - 1
        K = len(candidates)
        L = self.max_evidence
        token_node = np.zeros((K, L), dtype=np.int64)
        token_rel = np.zeros((K, L), dtype=np.int64)
        token_type = np.zeros((K, L), dtype=np.int64)
        token_value = np.zeros((K, L), dtype=np.float32)
        token_mask = np.zeros((K, L), dtype=bool)
        features = np.stack([self.features(c, obs, vec) for c in candidates])
        for i, c in enumerate(candidates):
            nodes, rels, types, values = self.evidence(obs, c, vec)
            n = min(len(nodes), L)
            token_node[i, :n] = nodes[:n]
            token_rel[i, :n] = rels[:n]
            token_type[i, :n] = types[:n]
            token_value[i, :n] = values[:n]
            token_mask[i, :n] = True
        query_node = self.phenotype_cids[obs]
        query_value = self.idf[obs].astype(np.float32)
        query_value = query_value / max(1e-6, float(query_value.sum()))
        query_mask = np.ones(len(obs), dtype=bool)
        return RAGCase(
            candidates=np.asarray(candidates, dtype=np.int64),
            cand_nodes=self.class_dnode[np.asarray(candidates, dtype=np.int64)],
            label_pos=int(label_pos),
            token_node=token_node, token_rel=token_rel, token_type=token_type,
            token_value=token_value, token_mask=token_mask, features=features,
            query_node=query_node, query_value=query_value, query_mask=query_mask,
        )

    def build_split(
        self,
        bench: Benchmark,
        split_id: int,
        include_label: bool = True,
        top_k: int | None = None,
    ) -> dict[str, np.ndarray]:
        """Pre-compute padded retrieval cases for one split."""
        top_k = self.top_k if top_k is None else int(top_k)
        idx = np.where(bench.split == split_id)[0]
        Kmax = top_k + (1 if include_label else 0)
        Omax = max(1, max(len(bench.obs[i]) for i in idx)) if len(idx) else 1
        L = self.max_evidence
        F = len(self.FEATURE_NAMES)
        out = {
            "index": idx,
            "cand_classes": np.full((len(idx), Kmax), -1, dtype=np.int64),
            "cand_nodes": np.zeros((len(idx), Kmax), dtype=np.int64),
            "cand_mask": np.zeros((len(idx), Kmax), dtype=bool),
            "label_pos": np.full(len(idx), -1, dtype=np.int64),
            "labels": bench.y[idx].astype(np.int64),
            "token_node": np.zeros((len(idx), Kmax, L), dtype=np.int64),
            "token_rel": np.zeros((len(idx), Kmax, L), dtype=np.int64),
            "token_type": np.zeros((len(idx), Kmax, L), dtype=np.int64),
            "token_value": np.zeros((len(idx), Kmax, L), dtype=np.float32),
            "token_mask": np.zeros((len(idx), Kmax, L), dtype=bool),
            "features": np.zeros((len(idx), Kmax, F), dtype=np.float32),
            "query_node": np.zeros((len(idx), Omax), dtype=np.int64),
            "query_value": np.zeros((len(idx), Omax), dtype=np.float32),
            "query_mask": np.zeros((len(idx), Omax), dtype=bool),
        }
        for row, i in enumerate(idx):
            obs = bench.obs[i]
            top = self.retrieve(obs, top_k)
            case = self.build_case(obs, top, int(bench.y[i]) if include_label else None)
            k = len(case.candidates)
            out["cand_classes"][row, :k] = case.candidates
            out["cand_nodes"][row, :k] = case.cand_nodes
            out["cand_mask"][row, :k] = True
            out["label_pos"][row] = case.label_pos
            out["token_node"][row, :k] = case.token_node
            out["token_rel"][row, :k] = case.token_rel
            out["token_type"][row, :k] = case.token_type
            out["token_value"][row, :k] = case.token_value
            out["token_mask"][row, :k] = case.token_mask
            out["features"][row, :k] = case.features
            o = len(obs)
            out["query_node"][row, :o] = case.query_node
            out["query_value"][row, :o] = case.query_value
            out["query_mask"][row, :o] = case.query_mask
        return out
