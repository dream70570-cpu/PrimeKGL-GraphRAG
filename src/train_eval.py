"""Training and evaluation loops for all model families."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch_geometric.utils import remove_self_loops

from .benchmark import Benchmark
from .graphrag import RAGRetriever
from .models import GraphEncoder, GraphTokenTransformer, MLPClassifier, seed_everything
from .models import DistMult
from .primekg import ClinicalKG


@dataclass
class RunResult:
    probs: np.ndarray
    metrics: dict
    history: list[dict]
    params: int
    seconds: float


def count_params(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    pred = probs.argmax(axis=1)
    out = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "macro_precision": float(precision_score(y_true, pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, pred, average="macro", zero_division=0)),
    }
    try:
        out["macro_auc"] = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    except ValueError:
        out["macro_auc"] = float("nan")
    order = np.argsort(-probs, axis=1)
    out["top3_accuracy"] = float(np.mean([y_true[i] in order[i, :3] for i in range(len(y_true))]))
    return out


def _obs_tensors(bench: Benchmark, kg: ClinicalKG, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    max_o = max(len(o) for o in bench.obs)
    ids = np.zeros((len(bench.obs), max_o), dtype=np.int64)
    mask = np.zeros((len(bench.obs), max_o), dtype=bool)
    for i, o in enumerate(bench.obs):
        ids[i, :len(o)] = kg.phenotype_ids[o]
        mask[i, :len(o)] = True
    return torch.as_tensor(ids, device=device), torch.as_tensor(mask, device=device)


def _eval_mlp(model, X, idx, device):
    model.eval()
    with torch.no_grad():
        logits = model(X[idx])
        return torch.softmax(logits, dim=1).cpu().numpy()


def train_mlp(
    bench: Benchmark,
    config: dict,
    seed: int,
    device: torch.device,
    hidden: int = 256,
) -> RunResult:
    seed_everything(seed)
    t0 = time.time()
    X = torch.as_tensor(bench.X, dtype=torch.float32, device=device)
    y = torch.as_tensor(bench.y, dtype=torch.long, device=device)
    tr = torch.as_tensor(np.where(bench.split == 0)[0], device=device)
    va = torch.as_tensor(np.where(bench.split == 1)[0], device=device)
    te = torch.as_tensor(np.where(bench.split == 2)[0], device=device)
    model = MLPClassifier(X.shape[1], len(bench.disease_names), hidden=hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best_f1, best_state, history, bad = -1.0, None, [], 0
    for epoch in range(config["epochs"]):
        model.train()
        perm = tr[torch.randperm(len(tr), device=device)]
        total_loss = 0.0
        for start in range(0, len(perm), config["batch_size"]):
            b = perm[start:start + config["batch_size"]]
            opt.zero_grad()
            logits = model(X[b])
            loss = F.cross_entropy(logits, y[b])
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * len(b)
        val_probs = _eval_mlp(model, X, va, device)
        val_metrics = compute_metrics(bench.y[va.cpu().numpy()], val_probs)
        history.append({"epoch": epoch + 1, "loss": total_loss / len(tr), **val_metrics})
        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= config["patience"]:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    test_probs = _eval_mlp(model, X, te, device)
    metrics = compute_metrics(bench.y[te.cpu().numpy()], test_probs)
    return RunResult(test_probs, metrics, history, count_params(model), time.time() - t0)


def train_graph_encoder(
    kg: ClinicalKG,
    bench: Benchmark,
    config: dict,
    seed: int,
    device: torch.device,
    kind: str = "rgcn",
) -> RunResult:
    seed_everything(seed)
    t0 = time.time()
    edge_index = torch.as_tensor(kg.edge_index, dtype=torch.long, device=device)
    edge_type = torch.as_tensor(kg.edge_type, dtype=torch.long, device=device)
    # remove self loops if any; R-GCN handles them but this keeps the graph clean
    edge_index, edge_type = remove_self_loops(edge_index, edge_type)
    obs_nodes, obs_mask = _obs_tensors(bench, kg, device)
    y = torch.as_tensor(bench.y, dtype=torch.long, device=device)
    tr = torch.as_tensor(np.where(bench.split == 0)[0], device=device)
    va = torch.as_tensor(np.where(bench.split == 1)[0], device=device)
    te = torch.as_tensor(np.where(bench.split == 2)[0], device=device)
    model = GraphEncoder(
        num_nodes=len(kg.node_index),
        num_relations=len(kg.relation_names),
        node_type=kg.node_type,
        n_classes=len(bench.disease_names),
        hidden=config["hidden_dim"],
        layers=config["gnn_layers"],
        kind=kind,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=5e-4)
    best_f1, best_state, history, bad = -1.0, None, [], 0

    def forward(idx, train: bool):
        encoded = model.encode(edge_index, edge_type)
        logits = model.patient_logits(encoded, obs_nodes[idx], obs_mask[idx])
        return logits

    for epoch in range(config["epochs"]):
        model.train()
        opt.zero_grad()
        logits = forward(tr, True)
        loss = F.cross_entropy(logits, y[tr])
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            val_logits = forward(va, False)
            val_probs = torch.softmax(val_logits, dim=1).cpu().numpy()
        val_metrics = compute_metrics(bench.y[va.cpu().numpy()], val_probs)
        history.append({"epoch": epoch + 1, "loss": float(loss.item()), **val_metrics})
        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= config["patience"]:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_probs = torch.softmax(forward(te, False), dim=1).cpu().numpy()
    metrics = compute_metrics(bench.y[te.cpu().numpy()], test_probs)
    return RunResult(test_probs, metrics, history, count_params(model), time.time() - t0)


def _to_device_split(split: dict, device: torch.device) -> dict:
    out = {}
    for k, v in split.items():
        if k == "index":
            out[k] = torch.as_tensor(v, dtype=torch.long, device=device)
        elif v.dtype.kind in "iu":
            out[k] = torch.as_tensor(v, dtype=torch.long, device=device)
        elif v.dtype.kind == "f":
            out[k] = torch.as_tensor(v, dtype=torch.float32, device=device)
        else:
            out[k] = torch.as_tensor(v, dtype=torch.bool, device=device)
    return out


def _gtlm_forward_split(model, split: dict, batch_idx: np.ndarray, device: torch.device) -> torch.Tensor:
    b = torch.as_tensor(batch_idx, dtype=torch.long, device=device)
    K = split["cand_classes"].shape[1]
    cand_mask = split["cand_mask"][b]                    # [B,K]
    cand_nodes = split["cand_nodes"][b].reshape(-1)
    token_node = split["token_node"][b].reshape(-1, split["token_node"].shape[2])
    token_rel = split["token_rel"][b].reshape(-1, split["token_rel"].shape[2])
    token_type = split["token_type"][b].reshape(-1, split["token_type"].shape[2])
    token_value = split["token_value"][b].reshape(-1, split["token_value"].shape[2])
    token_mask = split["token_mask"][b].reshape(-1, split["token_mask"].shape[2])
    features = split["features"][b].reshape(-1, split["features"].shape[2])
    qn = split["query_node"][b].repeat_interleave(K, dim=0)
    qv = split["query_value"][b].repeat_interleave(K, dim=0)
    qm = split["query_mask"][b].repeat_interleave(K, dim=0)
    logits = model(qn, qv, qm, cand_nodes, token_node, token_rel, token_type,
                   token_value, token_mask, features)
    logits = logits.reshape(-1, K)
    logits = logits.masked_fill(~cand_mask, -1e9)
    return logits


def train_gtlm(
    retriever: RAGRetriever,
    bench: Benchmark,
    config: dict,
    seed: int,
    device: torch.device,
    top_k_train: int | None = None,
    use_all_classes_eval: bool = True,
) -> RunResult:
    seed_everything(seed)
    t0 = time.time()
    top_k_train = config["top_k"] if top_k_train is None else top_k_train
    tr_split = _to_device_split(retriever.build_split(bench, 0, include_label=True), device)
    # For evaluation use all classes so that macro-AUC is comparable with the
    # closed-set classifiers.  Building all-class cases is still small.
    eval_k = len(bench.disease_names) if use_all_classes_eval else config["top_k"]
    va_split = _to_device_split(retriever.build_split(bench, 1, include_label=False, top_k=eval_k), device)
    te_split = _to_device_split(retriever.build_split(bench, 2, include_label=False, top_k=eval_k), device)
    model = GraphTokenTransformer(
        num_nodes=len(retriever.kg.node_index),
        num_relations=len(retriever.kg.relation_names),
        num_token_types=8,
        feature_dim=len(retriever.FEATURE_NAMES),
        d_model=config["hidden_dim"],
        nhead=4,
        num_layers=2,
        dim_feedforward=2 * config["hidden_dim"],
        max_tokens=retriever.max_tokens,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    n_train = len(tr_split["index"])
    best_acc, best_state, history, bad = -1.0, None, [], 0
    for epoch in range(config["epochs"]):
        model.train()
        perm = np.random.permutation(n_train)
        total_loss, nb = 0.0, 0
        for start in range(0, n_train, config["batch_size"]):
            batch = perm[start:start + config["batch_size"]]
            logits = _gtlm_forward_split(model, tr_split, batch, device)
            target = tr_split["label_pos"][torch.as_tensor(batch, device=device)]
            loss = F.cross_entropy(logits, target)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total_loss += float(loss.item())
            nb += 1
        model.eval()
        with torch.no_grad():
            val_logits = _gtlm_forward_split(model, va_split, np.arange(len(va_split["index"])), device)
            true_pos = _true_positions(va_split)
            val_pred = val_logits.argmax(dim=1).cpu().numpy()
            val_acc = float(np.mean([val_pred[i] == true_pos[i] for i in range(len(true_pos))]))
            val_probs = torch.softmax(val_logits, dim=1).cpu().numpy()
        history.append({"epoch": epoch + 1, "loss": total_loss / max(1, nb), "val_accuracy": val_acc})
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= config["patience"]:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_logits = _gtlm_forward_split(model, te_split, np.arange(len(te_split["index"])), device)
        test_probs = torch.softmax(test_logits, dim=1).cpu().numpy()
        # Map candidate scores back to class ids (eval built with all classes, so
        # this is a permutation of 0..C-1).
        cand_classes = te_split["cand_classes"].cpu().numpy()
        full_probs = np.zeros((len(cand_classes), len(bench.disease_names)), dtype=np.float32)
        for row in range(len(cand_classes)):
            valid = cand_classes[row] >= 0
            full_probs[row, cand_classes[row, valid]] = test_probs[row, valid]
    metrics = compute_metrics(bench.y[te_split["index"].cpu().numpy()], full_probs)
    return RunResult(full_probs, metrics, history, count_params(model), time.time() - t0)


def train_primekgl(
    kg: ClinicalKG,
    bench: Benchmark,
    config: dict,
    seed: int,
    device: torch.device,
    embed_dim: int = 128,
    kge_epochs: int = 30,
    negatives: int = 5,
) -> RunResult:
    """A PrimeKGL-style baseline: DistMult embeddings + pooled patient classifier.

    This mirrors the original PrimeKGL recipe (pre-train DistMult on the full
    graph, retrieve the patient's entity embeddings, fuse them into a
    classifier) without the multimodal MRI branch.  It is a strong
    knowledge-embedding baseline for the graph-reasoning comparison.
    """
    seed_everything(seed)
    t0 = time.time()
    N = len(kg.node_index)
    edge_index = torch.as_tensor(kg.edge_index, dtype=torch.long, device=device)
    edge_type = torch.as_tensor(kg.edge_type, dtype=torch.long, device=device)
    dm = DistMult(N, len(kg.relation_names), dim=embed_dim).to(device)
    opt = torch.optim.AdamW(dm.parameters(), lr=1e-2, weight_decay=1e-5)
    n_edges = edge_index.shape[1]
    bce = torch.nn.BCEWithLogitsLoss()
    for epoch in range(kge_epochs):
        perm = torch.randperm(n_edges, device=device)
        for start in range(0, n_edges, 512):
            b = perm[start:start + 512]
            h = edge_index[0, b]
            r = edge_type[b]
            t = edge_index[1, b]
            pos = dm.score(h, r, t)
            neg_t = torch.randint(0, N, (len(b), negatives), device=device)
            neg = dm.score(h.unsqueeze(1).expand(-1, negatives),
                           r.unsqueeze(1).expand(-1, negatives), neg_t)
            loss = bce(pos, torch.ones_like(pos)) + bce(neg, torch.zeros_like(neg))
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        E = dm.ent.weight.detach()
    obs_nodes, obs_mask = _obs_tensors(bench, kg, device)
    # Mean-pool the frozen DistMult representation of the observed phenotypes.
    h = E[obs_nodes]
    m = obs_mask.unsqueeze(-1).float()
    X = (h * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
    y = torch.as_tensor(bench.y, dtype=torch.long, device=device)
    tr = torch.as_tensor(np.where(bench.split == 0)[0], device=device)
    va = torch.as_tensor(np.where(bench.split == 1)[0], device=device)
    te = torch.as_tensor(np.where(bench.split == 2)[0], device=device)
    clf = torch.nn.Sequential(
        torch.nn.Linear(embed_dim, 128), torch.nn.ReLU(), torch.nn.Dropout(0.2),
        torch.nn.Linear(128, len(bench.disease_names)),
    ).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-4)
    best_f1, best_state, history, bad = -1.0, None, [], 0
    for epoch in range(config["epochs"]):
        clf.train()
        perm = tr[torch.randperm(len(tr), device=device)]
        total_loss = 0.0
        for start in range(0, len(perm), config["batch_size"]):
            b = perm[start:start + config["batch_size"]]
            logits = clf(X[b])
            loss = F.cross_entropy(logits, y[b])
            opt.zero_grad(); loss.backward(); opt.step()
            total_loss += float(loss.item()) * len(b)
        clf.eval()
        with torch.no_grad():
            val_probs = torch.softmax(clf(X[va]), dim=1).cpu().numpy()
        val_metrics = compute_metrics(bench.y[va.cpu().numpy()], val_probs)
        history.append({"epoch": epoch + 1, "loss": total_loss / len(tr), **val_metrics})
        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in clf.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= config["patience"]:
                break
    if best_state is not None:
        clf.load_state_dict(best_state)
    clf.eval()
    with torch.no_grad():
        test_probs = torch.softmax(clf(X[te]), dim=1).cpu().numpy()
    metrics = compute_metrics(bench.y[te.cpu().numpy()], test_probs)
    params = count_params(dm) + count_params(clf)
    return RunResult(test_probs, metrics, history, params, time.time() - t0)


def _true_positions(split: dict) -> np.ndarray:
    labels = split["labels"].cpu().numpy()
    cand = split["cand_classes"].cpu().numpy()
    out = np.full(len(labels), -1, dtype=np.int64)
    for i in range(len(labels)):
        where = np.where(cand[i] == labels[i])[0]
        if len(where):
            out[i] = int(where[0])
    return out
