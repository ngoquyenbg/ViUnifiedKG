#!/bin/bash
# RE with a large language model (zero-shot LLM table, placebo control and hybrid models).
# Requires PROJECT_ROOT and a vLLM server for Qwen3.8-27B at http://localhost:8003, started for example with
#   vllm serve Qwen/Qwen3.8-27B --port 8003 --quantization fp8 --max-model-len 8192 \
#       --served-model-name Qwen/Qwen3.6-27B-FP8 --gpu-memory-utilization 0.72 --max-num-seqs 32
# (the scripts address the model by its served name). Optional PYTHON. Run from the re/ directory.
# The hybrid models need the per-pair test and development predictions of the supervised models
# (dump_re_preds.py) and of the joint model without the KG (joint/, seed 42).
set -e
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}

# n2c2 2010: three KG conditions on the test and development sets, then the placebo control
for sp in test dev; do for c in none identity relation; do
  $PY re_llm_qwen_kg.py --cond $c --split $sp --workers 8
done; done
$PY re_llm_qwen_placebo.py --workers 8
$PY re_llm_qwen_kg.py --report
$PY compare_llm.py
$PY hybrid_dev.py

# n2c2 2018, BC5CDR, DDI
for sp in test dev; do for ds in n2c2_2018_full bc5cdr ddi; do for c in none identity relation; do
  $PY re_llm_qwen_multi.py --ds $ds --cond $c --split $sp --workers 6
done; done; done
$PY re_llm_qwen_multi.py --report
$PY hybrid_multi.py

# Analyses: dose-response with the placebo control, hybrid models at the same threshold
$PY ../analysis/llm_controls.py
$PY ../analysis/hybrid_same_threshold.py $PROJECT_ROOT/outputs/llm_pp_edge_examples.json
