#!/bin/bash
# Translate five English datasets into Vietnamese. The LLM is served with vLLM at http://localhost:8003.
# The original files of each dataset must be placed under $PROJECT_ROOT/experiments/<dataset>/ (see datasets/README.md).
# Usage: bash run_translation.sh ade|n2c2_2018|bc5cdr|ncbi_disease|ddi
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python}; W=${WORKERS:-12}
stages() { for st in gen retry verify build; do $PY $1 --stage $st --split $2 --workers $W; done; }

case "$1" in
  ade)
    $PY ade/translate_ade_vi.py --stage prep
    for st in gen retry verify build; do $PY ade/translate_ade_vi.py --stage $st --workers $W; done ;;
  n2c2_2018)
    $PY n2c2_2018/prep_full.py
    for sp in full_test_ent full_train_ent full_test_noent full_train_noent; do stages n2c2_2018/translate_n2c2_2018_vi.py $sp; done
    for sp in train test; do
      cat $PROJECT_ROOT/experiments/n2c2_2018/n2c2_2018_full_${sp}_ent_vi_wseg.jsonl \
          $PROJECT_ROOT/experiments/n2c2_2018/n2c2_2018_full_${sp}_noent_vi_wseg.jsonl \
          > $PROJECT_ROOT/experiments/n2c2_2018/n2c2_2018_full_${sp}_vi_wseg.jsonl
    done ;;
  bc5cdr)
    $PY bc5cdr/prep_bc5cdr.py
    for sp in train dev test; do stages bc5cdr/translate_bc5cdr_vi.py $sp; done
    $PY bc5cdr/make_windows.py ;;
  ncbi_disease)
    $PY ncbi_disease/prep_ncbi.py
    for sp in test dev train; do stages ncbi_disease/translate_ncbi_vi.py $sp; done ;;
  ddi)
    $PY ddi/prep_ddi.py
    for sp in test train; do stages ddi/translate_ddi_vi.py $sp; done ;;
  *) echo "unknown dataset: $1"; exit 1 ;;
esac
