"""Soft-matching threshold selection, step 1. Rebuilds the KG features of train_span.py for KGF (exact matching,
5-fold cross-fitting, soft matching) on the training, development and test sets, and stores for every soft-matched
word its score, the matched graph row and whether the word is inside a gold entity.

  python dump_soft.py --ds vimedner|vimq|envimedner --gpu 0
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import argparse, copy, json, os, random, sys
from collections import defaultdict
CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import patch_env
import numpy as np
import config as C
from data import load_split, load_kg_embeddings, attach_kg_emb_features, fill_kg_soft_match

ROOT = f'{PROJECT_ROOT}'
S = f'{ROOT}/UnifiedKG/ViUnifiedKG/emb'
NPZ = {'old': f'{S}/soft_kg_termvecs_contrastive_uofam.npz', 'new': f'{S}/soft_kg_termvecs_contrastive_uofam.npz'}
KG_EMB = f'{S}/rgcn2_d256_s42_uofam.npz'
OUT = f'{ROOT}/outputs/soft_threshold'

ap = argparse.ArgumentParser(); ap.add_argument('--ds', required=True); ap.add_argument('--gpu', type=int, default=1)
ap.add_argument('--crossfit', type=int, default=5); a = ap.parse_args()
PR = os.environ['PROJECT_ROOT']
sp = C.DATASETS[a.ds]
recs = {k: load_split(sp[k]) for k in ('train', 'dev', 'test')}
term2kgidx, _, _ = load_kg_embeddings(KG_EMB)
mx = max((len(t.split()) for t in term2kgidx), default=1)
nrm = lambda s: ' '.join(str(s).replace('_', ' ').lower().split())
raw = [json.loads(l) for s in ('train', 'dev') for l in open(sp[s], encoding='utf-8')]
assert len(raw) == len(recs['train']) + len(recs['dev'])
rng = random.Random(2026); fold_all = [rng.randrange(a.crossfit) for _ in raw]
folds = {'train': fold_all[:len(recs['train'])], 'dev': fold_all[len(recs['train']):], 'test': None}
occ = defaultdict(set)
for r, f in zip(raw, fold_all):
    for e in r.get('entities', []):
        occ[nrm(e.get('vi_term', ''))].add(f)
pre = set()
for line in open(f'{PR}/UnifiedKG/ViUnifiedKG_before_ner_terms/nodes.jsonl', encoding='utf-8'):
    for t_ in json.loads(line).get('vi_terms') or []:
        pre.add(nrm(t_))
excl = {tid: next(iter(occ[nrm(t_)])) for t_, tid in term2kgidx.items()
        if nrm(t_) in occ and nrm(t_) not in pre and len(occ[nrm(t_)]) == 1}
print(f'excl={len(excl)}', flush=True)
for k in recs:
    attach_kg_emb_features(recs[k], term2kgidx, mx, excl=excl if k != 'test' else None, folds=folds[k])
out = {}
for v, npz in NPZ.items():
    for k in recs:
        rr = copy.deepcopy(recs[k])
        zero = [(ri, wi) for ri, r in enumerate(rr) for wi, t in enumerate(r['kg_term_id_feat']) if t == 0]
        fill_kg_soft_match(rr, npz, gpu=a.gpu, excl=excl if k != 'test' else None, folds=folds[k])
        out[f'{v}_{k}_row'] = np.array([rr[ri]['kg_term_id_feat'][wi] - 1 for ri, wi in zero])
        out[f'{v}_{k}_score'] = np.array([rr[ri]['kg_score_feat'][wi] for ri, wi in zero], dtype=np.float32)
        if v == 'old':
            out[f'{k}_word'] = np.array([rr[ri]['words'][wi] for ri, wi in zero], dtype=object)
            out[f'{k}_inent'] = np.array([rr[ri]['bio'][wi] != 'O' for ri, wi in zero])
            out[f'{k}_sent'] = np.array([ri for ri, wi in zero])
np.savez_compressed(f'{OUT}/soft_{a.ds}.npz', **out)
print('XONG', a.ds, flush=True)
