#!/bin/bash
# Joint NER--RE model. Runs of the end-to-end RE table (n2c2 2010), the generality table (EQ4),
# the KG channel ablation table and the identity channel ablation table. Requires PROJECT_ROOT. Optional PYTHON, GPUS (default 0).
set -e
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}; G=${GPUS:-0}
RUN="$PY run_joint_arms.py --gpus $G"

# n2c2 2010
$RUN --schema n2c2           --prefix n2c2_2010j --arms nokg,kg                                --seeds 42,7,123
# n2c2 2018 (whole documents)
$RUN --schema n2c2_2018_full --prefix n2c2full   --arms nokg,kg,kgemb,kgfam --seeds 42,7,123
# BC5CDR
$RUN --schema bc5cdr         --prefix bc5cdr     --arms nokg,kg,kgemb,kgfam --seeds 42,7,123
# DDI
$RUN --schema ddi            --prefix ddi        --arms nokg,kg,kgemb,kgfam                --seeds 42,7,123
# NCBI-disease (NER only)
$RUN --schema ncbi           --prefix ncbi       --arms nokg,kg                                  --seeds 42,7,123

# ADE corpus, 10-fold cross-validation, seed 42
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
for f in 0 1 2 3 4 5 6 7 8 9; do
  $PY joint_ner_re.py --schema ade --fold $f --seed 42 --gpu ${G%%,*} --tag ade_nokg_f${f}_s42
  $PY joint_ner_re.py --schema ade --fold $f --seed 42 --gpu ${G%%,*} --tag ade_kg_f${f}_s42 --kg \
      --kg_snap $PROJECT_ROOT/UnifiedKG/ViUnifiedKG \
      --kg_emb $PROJECT_ROOT/UnifiedKG/ViUnifiedKG/emb_uofam/combo_rgcn2_d256+complex_d512_s42.npz
done

# Joint model without the KG, seed 42, with development predictions for the hybrid models (re/hybrid_multi.py)
for s in n2c2_2018_full:n2c2full bc5cdr:bc5cdr ddi:ddi; do
  $PY joint_ner_re.py --schema ${s%%:*} --seed 42 --gpu ${G%%,*} --tag ${s##*:}_nokgprob_s42 --dump_dev
done

# Identity channel ablation (node vector of the identity channel replaced, see kg_embedding/build_joint_identity_npz.py)
for s in n2c2_2018_full:n2c2full bc5cdr:bc5cdr ddi:ddi; do
  $RUN --schema ${s%%:*} --prefix ${s##*:} --arms idflag,idsemtype,idrandnode,idtext,idcomplex --seeds 42,7,123
done
