# PrimeKGL-GraphRAG

### Replacing relational message passing with graph-agent retrieval and a graph-token language model for PrimeKG-guided diagnosis

This repository is the code, data-preparation pipeline, experiment log, and
figure source for a course project on **knowledge-guided learning** with
**GraphRAG / graph agents / graph language models**.  It takes the closed
project track of the course: start from the PrimeKG + DemRKGL/PrimeKGL line of
work, keep the clinical knowledge graph and the patient-diagnosis protocol, and
replace the relational-GCN reasoning module with a retrieval-augmented graph
agent plus a lightweight graph-token Transformer (GTLM).

> **Important scope note.**  The official ADNI/AIBL/NACC/PPMI cohorts used by
> the original PrimeKGL notebooks are access-controlled and are not bundled
> here.  We therefore provide a fully reproducible **proxy benchmark**,
> PrimeKG-PhenoDx, built from real PrimeKG disease-phenotype, gene, drug, and
> disease-disease relations with simulated partial/noisy patient observations.
> Absolute numbers in this repository are **not** comparable to the official
> ADNI/AIBL/NACC/PPMI results.  The benchmark is designed to compare model
> families under a controlled, CPU/GPU-reproducible protocol.

## What is in this repository

| Path | Content |
| --- | --- |
| `src/primekg.py` | PrimeKG loading, disease selection, clinical subgraph construction, KG coverage masking |
| `src/benchmark.py` | PrimeKG-PhenoDx patient simulation and stratified split |
| `src/graphrag.py` | Multi-query graph retrieval agent and graph-token construction |
| `src/models.py` | MLP, R-GCN, GraphSAGE, Graph-Token Transformer, DistMult |
| `src/train_eval.py` | Training/evaluation loops and metrics |
| `scripts/prepare_data.py` | Build the clinical KG and the benchmark |
| `scripts/run_experiments.py` | Run all model families over multiple seeds |
| `scripts/analyze_results.py` | Mean/SD, paired tests, Holm correction, McNemar tests |
| `scripts/make_architecture.py` | Generate the framework figure (PDF/PNG/SVG) and an editable PowerPoint version |
| `data/` | Local PrimeKG downloads and prepared artifacts (ignored by git) |
| `results/` | Metrics, predictions, analysis tables and LaTeX snippets |
| `figures/` | Result figures |
| `docs/` | Framework diagram, editable `.pptx`, and the experiment-record document |

## Method at a glance

1. **Clinical subgraph.**  We keep six relation families from PrimeKG v2.1:
   disease-phenotype-positive, disease-disease, disease-gene,
   indication, contraindication, and drug-gene.  A fraction of
   disease-phenotype edges is exposed to the models (default 60%) while the
   complete profiles are used to sample patients, simulating an incomplete
   knowledge base.  The primary benchmark focuses on 50 cognitive /
   neurodegenerative disease classes and 500 simulated patients in a
   few-shot, sparse-observation setting (10 examples per class, 2-3
   observed phenotypes per patient, Poisson noise 1, 15% phenotype
   dropout).
2. **GraphRAG agent.**  For a patient observation, the agent runs five
   graph queries: direct phenotype evidence, shared-phenotype paths,
   disease-disease neighbourhood, shared-gene evidence, and drug evidence.
   The weighted merge produces top-K candidate diseases and evidence tokens.
3. **Graph-Token Transformer (GTLM).**  Each candidate is represented by a
   short sequence of graph tokens: query token, candidate token, evidence
   tokens (node + relation + token type + support value), and numeric
   retrieval features.  A two-layer Transformer encoder with attention
   pooling and a listwise reranker produces the final score.
4. **Baselines.**  MLP (phenotypes only), XGBoost (tabular SOTA), a
   PrimeKGL-style DistMult + pooling baseline, GraphSAGE, and R-GCN.
5. **Statistics.**  Ten seeds, paired t-test / Wilcoxon signed-rank test on
   seed-level metric differences, bootstrap 95% confidence intervals, Holm
   correction across baselines, and a patient-level McNemar check on the
   seed-ensemble predictions.

## Data

PrimeKG v2.1 is distributed by Harvard Dataverse under a CC0 licence:

<https://doi.org/10.7910/DVN/IXA7BM>

The two files used here are `nodes.csv` and `edges.csv` (the same tables as
`nodes.csv.zip` and `edges.csv.zip` in the mirror).  The submitted package
already contains the prepared `data/clinical_kg.npz`,
`data/phenodx_benchmark.pkl`, `data/disease_selection.csv`, and the two
compressed raw tables.  Place or keep the zipped files in `data/`:

```text
data/
  nodes.csv.zip
  edges.csv.zip
```

`scripts/prepare_data.py` extracts them automatically.  The raw PrimeKG files
are ignored by git; the submitted course package includes them so the
prepared benchmark can be rebuilt offline.

## Reproduce

Tested with Python 3.11, CUDA 13.0, PyTorch 2.14, PyG 2.8, scikit-learn 1.9.
The code also runs on CPU (`--device cpu`).

```bash
# 1. Rebuild the dementia-focused PrimeKG-PhenoDx benchmark used in the report
bash scripts/prepare_dementia.sh          # Windows: powershell -File scripts/prepare_dementia.ps1
# (a generic 60-disease variant can also be built with
#  python scripts/prepare_data.py --n-classes 60)

# 2. Main comparison (seven methods x ten seeds)
python scripts/run_experiments.py \
  --kg data/clinical_kg.npz \
  --bench data/phenodx_benchmark.pkl \
  --out results/main \
  --models mlp,xgboost,primekgl,sage,rgcn,rag,gtlm

# 3. Aggregate, paired tests, McNemar, and LaTeX tables
python scripts/analyze_results.py --results results/main --out results/analysis

# 4. Ablations, robustness, link prediction, tables and figures
python scripts/run_ablations.py
python scripts/run_robustness.py
python scripts/run_linkpred.py
python scripts/analyze_extra.py
python scripts/make_figures.py
python scripts/make_architecture.py
```

Generated artifacts are deterministic given the seeds in `src/config.py`
(`11, 23, 37, 51, 67, 71, 83, 97, 109, 127`).

## Results

Mean ± standard deviation over ten seeds on the dementia-focused
PrimeKG-PhenoDx benchmark:

| Method | Accuracy | Macro-F1 | Macro-AUC |
| --- | ---: | ---: | ---: |
| MLP | 28.80 ± 2.70 | 25.95 ± 2.75 | 80.32 ± 1.65 |
| XGBoost | 25.00 ± 0.00 | 22.81 ± 0.00 | 77.35 ± 0.00 |
| PrimeKGL-style (DistMult) | 44.20 ± 3.65 | 38.94 ± 4.27 | 88.36 ± 1.63 |
| GraphSAGE | 37.80 ± 4.02 | 35.21 ± 4.29 | 87.45 ± 1.17 |
| R-GCN | 37.60 ± 5.06 | 35.84 ± 4.26 | 88.52 ± 1.44 |
| GraphRAG (retrieval only) | 31.00 ± 0.00 | 27.11 ± 0.00 | 92.34 ± 0.00 |
| **GraphRAG + GTLM (ours)** | **54.00 ± 3.37** | **49.99 ± 3.62** | **90.73 ± 0.76** |

The full mean ± standard deviation table is produced by
`scripts/analyze_results.py` in `results/analysis/main_table.tex`.  The
accompanying report contains ablations, robustness curves, paired tests,
patient-level McNemar checks, and cost analysis.  Because the benchmark is a
proxy, all numbers should be read as **relative model-family comparisons on
PrimeKG-PhenoDx**, not as clinical SOTA claims.  In particular, the
patient-level McNemar test on the 100-case test set is significant against
MLP, XGBoost, and retrieval-only GraphRAG, but not against
R-GCN/GraphSAGE/PrimeKGL; seed-level paired tests are significant against all
baselines.

## Figures and editable diagrams

- `docs/framework.pdf` / `.png` / `.svg`: the overall architecture.
- `docs/framework_editable.pptx`: a fully editable version made from native
  PowerPoint shapes (the course asks for an editable scheme diagram; redraw
  in Visio if a Visio-native file is required).
- `docs/benchmark.pdf`: benchmark construction and evaluation protocol.
- `figures/`: main results, ablation, robustness, cost bubble, knowledge
  graph statistics, and learning curves.

## Limitations and responsible use

- The benchmark is synthetic in its patient sampling.  It uses real PrimeKG
  relations, but it is not a substitute for a clinical cohort.
- The original PrimeKGL multimodal MRI/EHR branch is not reproduced because
  the cohorts are access-controlled and no clinical data may be redistributed.
- No external LLM API is required.  GTLM is a compact, trainable graph-token
  language model.  An LLM-backed agent can be plugged into the same
  candidate/evidence interface, but it is intentionally not required for
  reproduction.
- This is a course research prototype, not a medical device or clinical
  decision-support system.
- The test set has only 100 cases (2 per class); patient-level significance
  is limited for the strongest graph baselines.  The knowledge-coverage
  ablation also shows that the method degrades sharply when the KG exposes
  only 30% of disease-phenotype edges.

## Citation

If you use PrimeKG, please cite:

> Chandak, P., Huang, K., & Zitnik, M. (2023). Building a knowledge graph to
> enable precision medicine. *Scientific Data*, 10, 67.

The DemRKGL/PrimeKGL reference implementation is at
<https://github.com/GoqiTea018/DemRKG-model/tree/clinicalKG-PrimeKGL>.

## Project link

GitHub: `https://github.com/dream70570-cpu/PrimeKGL-GraphRAG`
