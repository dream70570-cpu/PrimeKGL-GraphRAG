"""Neural modules: MLP, homogeneous/relational GNN encoders, and the Graph-Token Transformer."""
from __future__ import annotations

import math
import random
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv, SAGEConv


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class MLPClassifier(nn.Module):
    """Phenotype-only baseline with two hidden layers."""

    def __init__(self, in_dim: int, n_classes: int, hidden: int = 256, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GraphEncoder(nn.Module):
    """A 2-layer R-GCN or GraphSAGE encoder over the clinical KG.

    The encoded phenotype embeddings are pooled for each patient and mapped to
    a disease label.  This is the "Relational GCN" family that the project
    replaces with retrieval-augmented graph reasoning.
    """

    def __init__(
        self,
        num_nodes: int,
        num_relations: int,
        node_type: np.ndarray,
        n_classes: int,
        hidden: int = 64,
        layers: int = 2,
        kind: str = "rgcn",
        dropout: float = 0.2,
    ):
        super().__init__()
        self.kind = kind
        self.node_emb = nn.Embedding(num_nodes, hidden)
        self.type_emb = nn.Embedding(int(node_type.max()) + 1, hidden)
        self.register_buffer("node_type", torch.as_tensor(node_type, dtype=torch.long))
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(layers):
            if kind == "rgcn":
                self.convs.append(RGCNConv(hidden, hidden, num_relations=num_relations))
            elif kind == "sage":
                self.convs.append(SAGEConv(hidden, hidden))
            else:
                raise ValueError(f"unknown graph encoder {kind}")
            self.norms.append(nn.LayerNorm(hidden))
        self.dropout = dropout
        self.classifier = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def encode(self, edge_index: torch.Tensor, edge_type: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.node_emb.weight + self.type_emb(self.node_type)
        for i, conv in enumerate(self.convs):
            if self.kind == "rgcn":
                x = conv(x, edge_index, edge_type)
            else:
                x = conv(x, edge_index)
            x = self.norms[i](x)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x

    def patient_logits(
        self,
        encoded: torch.Tensor,
        obs_nodes: torch.Tensor,
        obs_mask: torch.Tensor,
    ) -> torch.Tensor:
        # obs_nodes: [B, O] global compact node ids; masks for padding
        h = encoded[obs_nodes]                      # [B, O, D]
        m = obs_mask.unsqueeze(-1).float()
        pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        return self.classifier(pooled)


class GraphTokenTransformer(nn.Module):
    """A compact graph language model over retrieved evidence tokens.

    For one (patient, candidate disease) pair the input is a set of graph
    evidence tokens.  Each token is a node embedding plus the relation that
    links it to the candidate plus a token-type embedding and a scalar support
    value.  A Transformer encoder reasons over the token sequence; the final
    score is a bilinear combination of the pooled evidence, the patient query
    summary, the candidate embedding, and numeric retrieval features.
    """

    def __init__(
        self,
        num_nodes: int,
        num_relations: int,
        num_token_types: int,
        feature_dim: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        max_tokens: int = 24,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_tokens = max_tokens
        self.node_emb = nn.Embedding(num_nodes, d_model)
        self.rel_emb = nn.Embedding(num_relations + 1, d_model)  # 0 = padding
        self.type_emb = nn.Embedding(num_token_types, d_model)
        self.value_proj = nn.Linear(1, d_model)
        self.pos_emb = nn.Embedding(max_tokens + 2, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.feature_norm = nn.LayerNorm(feature_dim)
        self.pool_score = nn.Linear(d_model, 1)
        self.head = nn.Sequential(
            nn.Linear(3 * d_model + feature_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(
        self,
        query_node_ids: torch.Tensor,     # [B, O]
        query_values: torch.Tensor,       # [B, O]
        query_mask: torch.Tensor,         # [B, O] bool
        cand_ids: torch.Tensor,           # [B]
        token_node_ids: torch.Tensor,     # [B, L]
        token_rel_ids: torch.Tensor,      # [B, L]
        token_type_ids: torch.Tensor,     # [B, L]
        token_values: torch.Tensor,       # [B, L]
        token_mask: torch.Tensor,         # [B, L] bool
        features: torch.Tensor,           # [B, F]
    ) -> torch.Tensor:
        B = cand_ids.shape[0]
        q_vals = query_values * query_mask.float()
        q = (self.node_emb(query_node_ids) * q_vals.unsqueeze(-1)).sum(dim=1)
        q = q / q_vals.sum(dim=1, keepdim=True).clamp_min(1e-6)
        q = q + self.type_emb.weight[0]
        cand = self.node_emb(cand_ids) + self.type_emb.weight[1]

        safe_node = token_node_ids.clamp_min(0)
        safe_rel = token_rel_ids.clamp_min(0)
        safe_type = token_type_ids.clamp_min(0)
        tok = (
            self.node_emb(safe_node)
            + self.rel_emb(safe_rel)
            + self.type_emb(safe_type)
            + self.value_proj(token_values.unsqueeze(-1))
        )
        seq = torch.cat([q.unsqueeze(1), cand.unsqueeze(1), tok], dim=1)
        mask = torch.cat(
            [torch.ones(B, 2, dtype=torch.bool, device=mask_device(token_mask)), token_mask], dim=1
        )
        seq = seq + self.pos_emb.weight[: seq.size(1)].unsqueeze(0)
        seq = self.encoder(seq, src_key_padding_mask=~mask)
        scores = self.pool_score(seq).squeeze(-1)
        scores = scores.masked_fill(~mask, -1e9)
        weights = torch.softmax(scores, dim=1)
        pooled = (seq * weights.unsqueeze(-1)).sum(dim=1)
        feat = self.feature_norm(features)
        return self.head(torch.cat([pooled, q, cand, feat], dim=-1)).squeeze(-1)


def mask_device(mask: torch.Tensor) -> torch.device:
    return mask.device


class DistMult(nn.Module):
    """DistMult knowledge-graph embedding used for the link-prediction analysis."""

    def __init__(self, num_nodes: int, num_relations: int, dim: int = 128):
        super().__init__()
        self.ent = nn.Embedding(num_nodes, dim)
        self.rel = nn.Embedding(num_relations, dim)
        nn.init.xavier_uniform_(self.ent.weight)
        nn.init.xavier_uniform_(self.rel.weight)

    def score(self, h: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return (self.ent(h) * self.rel(r) * self.ent(t)).sum(dim=-1)
