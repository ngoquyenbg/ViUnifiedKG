#!/usr/bin/env python3
"""Compare the three LLM conditions on n2c2 2010 on the same pair set with a paired bootstrap over sentences
(1,000 iterations, one-sided p), together with the supervised model without the KG (3 seeds).
"""
import os
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '.')
import json, random, importlib, sys
from collections import Counter, defaultdict
from pathlib import Path
H = Path(PROJECT_ROOT, 'experiments/n2c2/re/llm_kg'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
M = importlib.import_module('train_vi_bert_path_gnn_attnpool')
exs = M.load_examples_vi(M.BASE_DIR / 'n2c2_2010_test_vi_fixed_nogloss_wseg.jsonl', M.BASE_DIR / 'n2c2_2010_test_en.jsonl', Counter())
sid = [e['sent_id'] for e in exs]
P = {}
for c in ('none', 'identity', 'relation'):
    d = {}
    for l in open(H / f're_qwen_{c}.jsonl'):
        r = json.loads(l)
        for k, g, p in zip(r['idx'], r['gold'], r['pred']): d[k] = (g, p)
    P[c] = d
common = sorted(set.intersection(*(set(d) for d in P.values())))
print('common pairs', len(common), '/', len(exs))
def counts(pairs):
    tp = fp = fn = 0
    for g, p in pairs:
        if p == g and g != 'no_relation': tp += 1
        else:
            fp += p != 'no_relation'; fn += g != 'no_relation'
    return tp, fp, fn
def f1(t, f, n): return 200 * t / max(1, 2 * t + f + n)
by = {c: defaultdict(lambda: [0, 0, 0]) for c in P}
for k in common:
    for c in P:
        t, f, n = counts([P[c][k]]); a = by[c][sid[k]]; a[0] += t; a[1] += f; a[2] += n
sents = sorted({sid[k] for k in common})
res = {c: round(f1(*[sum(by[c][s][i] for s in sents) for i in range(3)]), 2) for c in P}
print('F1', res)
rng = random.Random(0)
for a, b in (('identity', 'none'), ('relation', 'none'), ('relation', 'identity')):
    le = 0
    for _ in range(1000):
        smp = [rng.choice(sents) for _ in sents]
        fa = f1(*[sum(by[a][s][i] for s in smp) for i in range(3)]); fb = f1(*[sum(by[b][s][i] for s in smp) for i in range(3)])
        le += fa - fb <= 0
    print(f'{a} - {b}: {res[a] - res[b]:+.2f}  p={le / 1000:.3f}')
for t in ('nokg_mean',):
    fs = []
    for sd in (42, 7, 123):
        pr = [json.loads(l) for l in open(H.parent / 'checkpoints_vi' / f'phobert_{t}_s{sd}_test_preds.jsonl')]
        k0 = pr[0].keys();
        lab = lambda x: x.get('pred') if isinstance(x.get('pred'), str) else M.IDX2REL[x['pred']]
        gl = lambda x: x.get('gold') if isinstance(x.get('gold'), str) else M.IDX2REL[x.get('gold', x.get('label'))]
        fs.append(f1(*counts([(gl(pr[k]), lab(pr[k])) for k in common])))
    print(t, 'on the same set:', [round(x, 2) for x in fs], round(sum(fs) / 3, 2))
