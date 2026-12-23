# ViUnifiedKG for Vietnamese medical information extraction: experiment code

Code for building ViUnifiedKG and for the information extraction experiments that use it. It covers graph embeddings, named entity recognition (NER), relation extraction (RE), the joint NER–RE model, entity linking (EL), the data translation pipeline and the analyses.

## Directory structure

| Directory | Content |
|---|---|
| [`kg_construction/`](kg_construction/) | Construction of the graph: collection from Wikipedia, Wikidata and VietMedKG, linking to UMLS, merging and quality control, expansion through UMLS, relation normalisation, validation with VANILLA |
| [`kg_embedding/`](kg_embedding/) | Node embeddings (R-GCN, ComplEx), combination, whitening, term vectors for soft matching |
| [`ner/`](ner/) | Span-based NER, KG feature fusion (KGF) and the term encoder f_φ |
| [`re/`](re/) | Supervised RE with KG mechanisms, zero-shot RE with a large language model, placebo control, hybrid model |
| [`joint/`](joint/) | Joint NER–RE model, used for n2c2 2010 and all translated datasets, with separate identity and relational channels |
| [`el/`](el/) | EL by string matching, bi-encoder and LLM reranking |
| [`datasets/`](datasets/) | Preparation and translation of n2c2 2018, BC5CDR, ADE corpus, NCBI-disease and DDI into Vietnamese |
| [`analysis/`](analysis/) | Analyses from saved results: graph statistics, KG edges in related and unrelated pairs, joint model with and without the KG, dose-response, LLM controls |

Each directory has its own README describing its scripts, inputs and usage.

## Installation

- Python 3.12.7 and an NVIDIA GPU (an RTX A6000 with 48 GB was used).
- `pip install -r requirements.txt` (pinned versions).
- Java 8 or later and VnCoreNLP (word segmentation) placed in `$PROJECT_ROOT/resources/vncorenlp` (used through the `py_vncorenlp` package).
- Large language models:
  - Qwen3.8-27B (FP8 quantisation) served with vLLM 0.28.0, in a separate environment, through an OpenAI-compatible interface at `http://localhost:8003`. It is used for data translation, EL reranking, zero-shot RE, the placebo control and the hybrid models (`re/configs/llm_runs.sh`).
  - GLM-5.2 through an API for graph construction (`kg_construction/`). Set `LLM_API_KEY` and, if needed, `LLM_API_URL`.

## Data and environment variables

The code contains no data. All data, model and result paths are relative to the directory `PROJECT_ROOT`, with the following layout:

```
$PROJECT_ROOT/
  UnifiedKG/ViUnifiedKG/                       the graph (nodes.jsonl, edges.jsonl) and its embeddings (emb_uofam/)
  UnifiedKG/ViUnifiedKG_before_ner_terms/      the graph before terms from the NER data were added
  UnifiedKG/kg_quality/mesh2cui.tsv            MeSH -> CUI mapping (from the UMLS MRCONSO table)
  experiments/<dataset>/                       NER/RE data (ViMedNER, ViMQ, n2c2, n2c2_2018, bc5cdr, ade, ncbi_disease, ddi)
  models/phobert_kgi_warmstart_contrastive/    term encoder f_φ
  resources/                                   vncorenlp/, umls_cui2def.pkl, umls_cui2sty.pkl, kg_cui_adjacency.pkl
  outputs/                                     logs and intermediate results
```

| Variable | Meaning |
|---|---|
| `PROJECT_ROOT` | root directory of data, models and results (required) |
| `PYTHON` | interpreter used for subprocesses (default `python`) |
| `GPU`, `GPUS` | GPUs used by the batch scripts |
| `LLM_API_KEY`, `LLM_API_URL` | API key and endpoint of GLM-5.2 for graph construction |
| `PYTHONHASHSEED=0`, `CUBLAS_WORKSPACE_CONFIG=:4096:8` | required for determinism. The batch scripts set them |

**Data licences.** n2c2 2010 and n2c2 2018 (MIMIC-III) may only be used under the n2c2 data use agreement and may not be redistributed, including translations. UMLS requires a UMLS Metathesaurus licence. BC5CDR, NCBI-disease, DDI and the ADE corpus are downloaded from the original release of each dataset.

## Order of reproduction

1. `kg_construction/` (see its README), the graph. Requires a UMLS licence.
2. `kg_embedding/configs/commands.sh`, node embeddings.
3. `ner/`, training f_φ, then `make_plan.py` + `scheduler.py` for all NER runs.
4. `re/configs/paper_runs.sh` for supervised RE and `re/configs/llm_runs.sh` for RE with an LLM and the hybrid models.
5. `datasets/run_translation.sh <dataset>`, translated data.
6. `joint/configs/paper_runs.sh`, the joint model on all datasets.
7. `el/configs/paper_runs.sh`, EL.
8. `analysis/run_all.sh`, analyses.

## Determinism

Every training script fixes the seeds of all random number generators and enables the deterministic modes of PyTorch and cuDNN, so the same configuration gives identical results across runs. Results are averaged over three seeds (NER: 7, 42, 88. RE and the joint model: 42, 7, 123).

## Licence

The code is released under the MIT licence (`LICENSE`). Data and graph files are covered by their own licences, described in `../data/README.md` and `../kg/README.md`.
