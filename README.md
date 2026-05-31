# DiagnosisL10: Retrieval-Aware L10 Token Evidence

Investigating whether BGE's Layer 10 token stream contains retrieval-relevant information despite its CLS token being retrieval-inert.

## Key Findings

| Method | dim | nDCG@10 | Storage (GiB) |
|--------|-----|---------|---------------|
| L10 CLS | 768 | 0.0031 | 7.5 |
| PCA-128 | 128 | 0.4675 | 83.2 |
| **Distill-64** | **64** | **0.6521** | **41.6** |
| Distill-128 | 128 | 0.6574 | 83.2 |
| Distill-192 | 192 | 0.6575 | 124.8 |
| L12 CLS | 768 | 0.7238 | 7.5 |

**Key conclusions:**
1. L10 raw CLS fails, but L10 token stream supports strong multi-vector retrieval
2. 64d is the sweet spot (128d→192d Δ=0.0001, CI crosses zero)
3. Search-depth robustness: nDCG@10 range 0.6440–0.6521 (Δ=0.0081)
4. L10 token evidence excels on lexical-overlap queries; L12 CLS excels on lexical-gap queries

## Project Structure

```
├── encode_l10.py              # L10 token encoding + index building
├── retrieve_l10.py            # L10 token-level retrieval + evaluation
├── train_proj.py              # Projection head training (PCA/distill)
├── generate_l12_cls_run.py    # L12 CLS baseline generation
├── run_distill64_search_sweep.py  # Search-depth ablation (E4)
├── query_level_paired_analysis.py # Query-level paired analysis (E6)
├── bootstrap_ci_ndcg.py       # Paired bootstrap CI for nDCG@10
├── standardize_l12_baseline.py # Paper tables/figures with fixed L12=0.7238
├── plot_paper_figures.py      # Paper figure generation
├── run_all_experiments.py     # Automated E4→E5→E6 pipeline
│
├── hotpotqa/                  # Dataset (corpus excluded, see below)
│   ├── qrels/test.tsv
│   └── queries.jsonl
│
├── bge-base-en-v1.5/          # Model (excluded, download separately)
│
├── index*/                    # FAISS indexes (excluded, rebuild with scripts)
│
├── results/                   # Experiment results
│   ├── results.jsonl
│   └── distill64_search_sweep.jsonl
│
├── runs/                      # Per-query run files
│
├── analysis/                  # Paired analysis + bootstrap CI
│
├── paper_tables/              # Paper-facing tables (L12=0.7238)
└── paper_figures/             # Paper figures
```

## Setup

### 1. Download model
```bash
# From HuggingFace
git clone https://huggingface.co/BAAI/bge-base-en-v1.5
# Or use sentence-transformers auto-download
```

### 2. Prepare HotpotQA dataset
Place in `hotpotqa/`:
- `corpus.jsonl` — 5.2M documents (from BEIR HotpotQA)
- `queries.jsonl` — 7,405 test queries
- `qrels/test.tsv` — relevance judgments

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Rebuild indexes
```bash
# L10 PCA-128
python encode_l10.py --index-dir index --proj-method pca --proj-dim 128

# L10 Distill-64
python train_proj.py --proj-dim 64 --method distill
python encode_l10.py --index-dir index_distill_64 --proj-method distill --proj-dim 64 --proj-weights distilled_proj_64.npz

# L12 CLS flat index
python generate_l12_cls_run.py --project-root .
```

### 5. Run retrieval + evaluation
```bash
python retrieve_l10.py --index-dir index_distill_64 --pq-m 32 --nprobe 256 --tok-topk 192 --max-cand 1024
```

### 6. Generate paper outputs
```bash
# Paper tables (L12=0.7238)
python standardize_l12_baseline.py --project-root . --l12-ndcg 0.7238 --make-figures

# Bootstrap CI
python bootstrap_ci_ndcg.py --project-root . --n-boot 10000 --seed 13 --fixed-l12-aggregate 0.7238

# Query-level paired analysis
python query_level_paired_analysis.py --project-root . --compare distill64:L12_CLS
```

## Experiments

| ID | Name | Status |
|----|------|--------|
| E1 | PCA-128 search-depth sweep | ✅ |
| E2 | Distill dimension sweep (64/128/192) | ✅ |
| E3 | Distill-128 training + retrieval | ✅ |
| E4 | Distill-64 search-depth robustness | ✅ (4/5 configs) |
| E5 | L12 CLS full-corpus baseline | ✅ |
| E6 | Query-level paired analysis | ✅ |

## Citation

```bibtex
@article{diagnosis_l10,
  title={DiagnosisL10: Retrieval-Aware Compressed L10 Token Embeddings for Approximate Multi-Vector Retrieval},
  year={2026}
}
```
