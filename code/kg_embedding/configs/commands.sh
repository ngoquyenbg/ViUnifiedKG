#!/bin/bash
# Graph embeddings used in the article. umls_other edges are kept by meaning family (--umls_other_mode family).
# Requires PROJECT_ROOT. Optional PYTHON, GPU.
set -e
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}; G=${GPU:-0}
SNAP=$PROJECT_ROOT/UnifiedKG/ViUnifiedKG
EMB=$SNAP/emb_uofam
IDX=$SNAP/kg_cui_index_xlmrbase_terms.npz
mkdir -p $EMB
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8

# R-GCN (seed 42 is used in the tables, 7 and 123 measure the variation across embedding seeds) and ComplEx
for s in 42 7 123; do
  $PY build_kg_emb.py --snap $SNAP --index $IDX --model rgcn2 --dim 256 --seed $s --gpu $G --batch 8192 \
      --umls_other_mode family --out $EMB/rgcn2_d256_s$s.npz
done
$PY build_kg_emb.py --snap $SNAP --index $IDX --model complex --dim 512 --seed 42 --gpu $G \
    --umls_other_mode family --out $EMB/complex_d512_s42.npz

# Combine R-GCN + ComplEx according to configs/selection.json
$PY -c "import json, combine_emb as C; from pathlib import Path; C.EMB = Path('$EMB'); C.combine(json.load(open('configs/selection.json')), 42)"

# Whitened variants used by the deep injection mechanism of RE
$PY whiten_emb.py $EMB/rgcn2_d256_s42.npz   $EMB/rgcn2_d256_s42_pcaw80.npz          --k 80
$PY whiten_emb.py $EMB/complex_d512_s42.npz $EMB/complex_d512_s42_dpc1_pcaw128.npz  --k 128 --drop_top 1

# Term vectors for soft matching (encoder: the contrastively trained KGI model)
$PY build_soft_kg_termvecs.py --kg_emb $EMB/rgcn2_d256_s42.npz --encoder $PROJECT_ROOT/models/phobert_kgi_warmstart_contrastive \
    --gpu $G --out $EMB/soft_kg_termvecs_contrastive.npz

# Node embedding variants with identity knowledge only (random vector per concept, per semantic type)
mkdir -p $SNAP/emb_identity_ablation
$PY build_identity_npz.py

# Node vector variants for the identity channel of the joint model (identity channel ablation)
$PY build_joint_identity_npz.py
