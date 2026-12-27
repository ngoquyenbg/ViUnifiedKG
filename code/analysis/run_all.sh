#!/bin/bash
# Analyses of the article from saved results (no training, no LLM calls). Run after the configurations of
# ner/, re/, joint/, el/, re/configs/llm_runs.sh and kg_construction/validation. Requires PROJECT_ROOT. Optional PYTHON.
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python}
mkdir -p $PROJECT_ROOT/outputs/data
$PY kg_stats.py
$PY diag_kg.py
$PY eq4_table.py
$PY identity_ablation_table.py
$PY joint_dose.py $PROJECT_ROOT/outputs/data/joint_dose.json
$PY re_error_ceiling.py $PROJECT_ROOT/UnifiedKG/ViUnifiedKG
$PY llm_controls.py
$PY hybrid_same_threshold.py $PROJECT_ROOT/outputs/data/llm_pp_edge_examples.json
$PY llm_ddi_errors.py
