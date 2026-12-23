#!/bin/bash
# Rows of the EL table: string matching, bi-encoder f_phi, and f_phi + LLM reranking on ViMedNER, BC5CDR and
# NCBI-disease, plus the control with candidate names only. The reranking step calls Qwen3.8-27B through an
# OpenAI-compatible vLLM server (http://localhost:8003). Requires PROJECT_ROOT and a UMLS installation. Optional PYTHON, GPU.
set -e
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}; G=${GPU:-0}
E=$PROJECT_ROOT/experiments/el
mkdir -p $E $PROJECT_ROOT/outputs/data
$PY build_mesh2cui.py $PROJECT_ROOT/UMLS/downloads/MRCONSO.RRF $PROJECT_ROOT/UnifiedKG/kg_quality/mesh2cui.tsv
$PY eval_el_kg_llm_rerank_videf.py --gpu $G --topk 10 > $E/vimedner.log 2>&1
for d in ncbi bc5cdr; do
  $PY eval_el_translated.py --dataset $d --stage cand --gpu $G
  $PY eval_el_translated.py --dataset $d --stage llm
  $PY eval_el_translated.py --dataset $d --stage report
done
$PY eval_el_namesonly.py
$PY ../analysis/el_string_match.py
