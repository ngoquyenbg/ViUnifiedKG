#!/usr/bin/env python3
"""KG diagnostics on the evaluation datasets, with the entity linking of the joint model: proportion of gold
entities that exactly match a graph term, proportion of positive and negative candidate pairs with a direct edge, and
gold labels of the pairs per relation family. Writes outputs/data/diag_newkg.json.
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'joint'))
import joint_ner_re as J
U = f'{PROJECT_ROOT}/UnifiedKG/ViUnifiedKG'
J.SNAP, J.KG_EMB = Path(U), Path(U + '/emb_uofam/combo_rgcn2_d256+complex_d512_s42.npz')
out = {}
for sc in ('n2c2', 'n2c2_2018_full', 'bc5cdr', 'ddi', 'ade', 'ncbi'):
    raw = J.set_schema(sc, 0, 10)
    recs = {k: J.load(v) for k, v in raw.items()}
    allr = [r for v in recs.values() for r in v]
    kg = J.KG(allr, 12)
    test = recs['test'] if sc != 'ade' else allr
    ents = [(r, e) for r in test for e in r['ents']]
    match = sum((e[0], e[1]) in r['kg'] for r, e in ents) / max(1, len(ents))
    pos = neg = pe = ne = 0; fam = defaultdict(Counter)
    for r in test:
        for a in r['ents']:
            for b in r['ents']:
                if a == b or (a[2], b[2]) not in J.TP_ALLOWED: continue
                if J.UNDIRECTED and (b[0], b[1]) < (a[0], a[1]): continue
                na, nb = r['kg'].get((a[0], a[1])), r['kg'].get((b[0], b[1]))
                lab = r['rels'].get((a, b))
                m = (kg.fam.get((na, nb), 0) | kg.fam.get((nb, na), 0)) if na and nb else 0
                if lab: pos += 1; pe += bool(m)
                else: neg += 1; ne += bool(m)
                for i, f in enumerate(J.FAMS):
                    if (m >> i) & 1: fam[f][lab or 'no-relation'] += 1
    out[sc] = {'entities': len(ents), 'match %': round(100 * match, 1), 'positive pairs': pos, 'positive with edge %': round(100 * pe / max(1, pos), 1),
               'negative pairs': neg, 'negative with edge %': round(100 * ne / max(1, neg), 1), 'families': {f: dict(c.most_common(4)) for f, c in fam.items()}}
    print(sc, json.dumps(out[sc], ensure_ascii=False), flush=True)
json.dump(out, open(f'{PROJECT_ROOT}/outputs/data/diag_newkg.json', 'w'), ensure_ascii=False, indent=1)
